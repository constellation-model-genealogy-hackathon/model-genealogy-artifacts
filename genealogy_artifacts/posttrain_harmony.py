"""Render GPT-OSS tool conversations while retaining the original sampled IDs."""

import json
from math import isfinite
from time import perf_counter

from jsonschema import ValidationError, validate
from openai_harmony import (
    Author,
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    Role,
    SystemContent,
    ToolDescription,
    load_harmony_encoding,
)

from .posttrain_data import chat_ids
from .posttrain_rollouts import Trajectory, request_worker


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate action argument")
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def finite_float(value):
    number = float(value)
    if not isfinite(number):
        reject_constant(value)
    return number


class HarmonyRollout:
    def __init__(self, template_date=None):
        self.template_date = template_date
        self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.stops = self.encoding.stop_tokens_for_assistant_actions()
        (self.call,) = self.encoding.encode("<|call|>", allowed_special={"<|call|>"})
        (self.end,) = self.encoding.encode("<|return|>", allowed_special={"<|return|>"})
        self.prefix = self.render([])
        self.tool_seconds = 0.0

    def worker(self, client, agent, method, **kwargs):
        start = perf_counter()
        try:
            return request_worker(client, agent, method, **kwargs)
        finally:
            self.tool_seconds += perf_counter() - start

    def render(self, messages):
        return self.encoding.render_conversation_for_completion(
            Conversation.from_messages(messages), Role.ASSISTANT
        )

    def initial(self, task, tokenizer, client, stack, seed):
        if not task.agent:
            tokens = chat_ids(
                tokenizer,
                task.messages,
                generate=True,
                template_date=self.template_date,
            )
            return Trajectory(task, tokens, [False] * len(tokens))
        reset = self.worker(client, task.agent, "reset", task_id=task.key, seed=seed)
        session = reset["session"]
        stack.callback(self.worker, client, task.agent, "close", session=session)
        tools = {}
        for tool in reset["tools"]:
            function = tool.get("function", tool)
            name = function["name"]
            if name == "chat_with_user" or name.startswith("_"):
                continue
            if name in tools:
                raise ValueError(f"Duplicate EnvScaler function {name}")
            tools[name] = ToolDescription.new(
                name, function.get("description", ""), function.get("parameters")
            )
        developer = DeveloperContent.new().with_function_tools(list(tools.values()))
        developer.with_instructions(
            "Use the declared functions to complete the task, then give a final answer."
        )
        prompt = self.render(
            [
                Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
                Message.from_role_and_content(Role.DEVELOPER, developer),
                Message.from_role_and_content(
                    Role.USER, reset["introduction"] + "\n\n" + reset["task"]
                ),
            ]
        )
        return Trajectory(
            task, prompt, [False] * len(prompt), session=session, tools=tools
        )

    def action(self, generated, tools):
        messages = self.encoding.parse_messages_from_completion_tokens(
            generated, Role.ASSISTANT
        )
        if not messages or any(
            message.author.role != Role.ASSISTANT or message.author.name is not None
            for message in messages
        ):
            raise ValueError("Expected messages from the policy assistant")
        if any(
            message.channel not in ("analysis", "commentary") or message.recipient
            for message in messages[:-1]
        ):
            raise ValueError("Unexpected Harmony messages before the terminal action")
        last = messages[-1]
        content = "".join(part.text for part in last.content)
        if last.channel == "final" and not last.recipient and generated[-1] == self.end:
            return "chat_with_user", {"content": content}
        if (
            last.channel != "commentary"
            or not last.recipient
            or not last.recipient.startswith("functions.")
            or generated[-1] != self.call
        ):
            raise ValueError("Expected a final answer or a commentary function call")
        name = last.recipient.removeprefix("functions.")
        if name not in tools:
            raise KeyError(name)
        arguments = json.loads(
            content,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
        if not isinstance(arguments, dict):
            raise ValueError("Function arguments must be a JSON object")
        if tools[name].parameters is not None:
            validate(arguments, tools[name].parameters)
        return name, arguments

    def advance(
        self, item, tokenizer, client, generated, truncated, turn, context, stops
    ):
        item.tokens.extend(generated)
        item.mask.extend([True] * len(generated))
        item.truncated = truncated
        if truncated:
            item.stop_reason = "generation_cap"
            return True
        try:
            name, arguments = self.action(generated, item.tools)
        except KeyError:
            item.stop_reason = "unknown_action"
            return True
        except (ValueError, RuntimeError, ValidationError):
            item.stop_reason = "malformed_completion"
            return True
        if not item.task.agent:
            item.reward = item.task.score(arguments["content"])
            return True

        agent = item.task.agent
        result = self.worker(
            client,
            agent,
            "step",
            session=item.session,
            action={"name": name, "arguments": arguments},
        )
        if result.get("invalid_action"):
            item.stop_reason = "malformed_action"
            return True
        if result["done"]:
            item.reward = result["reward"]
            return True
        if name == "chat_with_user":
            raise ValueError("EnvScaler did not terminate after a final answer")
        if turn >= agent["max_turns"]:
            item.truncated = True
            item.stop_reason = "turn_cap"
            return True
        text = str(result["observation"])
        content = self.encoding.encode(
            text, allowed_special=set(), disallowed_special=()
        )
        content = content[: agent["max_observation_tokens"]]
        observation = (
            Message.from_author_and_content(
                Author.new(Role.TOOL, f"functions.{name}"), ""
            )
            .with_channel("commentary")
            .with_recipient("assistant")
        )
        envelope = self.encoding.render(observation)
        continuation = envelope[:-1] + content + envelope[-1:] + self.prefix
        if len(item.tokens) + len(continuation) >= context:
            item.truncated = True
            item.stop_reason = "context_cap"
            return True
        item.tokens.extend(continuation)
        item.mask.extend([False] * len(continuation))
        return False
