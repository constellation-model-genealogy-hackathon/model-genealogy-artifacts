"""Native ToolSandbox sessions for scenarios with a single simulated user turn."""

from copy import deepcopy
from random import seed

from .environments import observation


class ToolSandbox:
    def __init__(self, start):
        self.start = start
        self.clock = None
        self.terminal = False
        self.capped = False

    def reset(self):
        from freezegun import freeze_time
        from tool_sandbox.common.execution_context import (
            DatabaseNamespace,
            RoleType,
            ScenarioCategories,
            set_current_context,
        )
        from tool_sandbox.common.tool_conversion import convert_to_openai_tools
        from tool_sandbox.common.tool_discovery import ToolBackend
        from tool_sandbox.roles.execution_environment import ExecutionEnvironment
        from tool_sandbox.scenarios import named_scenarios

        self.clock = freeze_time(self.start["clock"], ignore=["transformers"])
        self.clock.start()
        seed(self.start["seed"])
        self.scenario = named_scenarios(ToolBackend.DEFAULT)[self.start["scenario"]]
        if ScenarioCategories.SINGLE_USER_TURN not in self.scenario.categories:
            raise ValueError(
                "ToolSandbox scenario needs an independently qualified user simulator"
            )
        self.db, self.roles = DatabaseNamespace.SANDBOX, RoleType
        context = deepcopy(self.scenario.starting_context)
        set_current_context(context)
        self.execution = ExecutionEnvironment()
        messages = self.execution.get_messages()
        self.initial_index = context.max_sandbox_message_index
        for index, message in enumerate(messages):
            if (
                message.sender == RoleType.SYSTEM
                and message.recipient == RoleType.EXECUTION_ENVIRONMENT
            ):
                self.execution.respond(ending_index=index)
        self.tools = {
            name: tool.__name__
            for name, tool in context.get_available_tools(
                scrambling_allowed=True
            ).items()
            if RoleType.AGENT in tool.visible_to
        }
        tools = convert_to_openai_tools(
            {
                name: context.name_to_tool[original]
                for name, original in self.tools.items()
            }
        )
        visible = [
            {"role": message.sender.value.lower(), "content": message.content}
            for message in messages
            if RoleType.AGENT in message.visible_to
            and message.sender in {RoleType.SYSTEM, RoleType.USER}
        ]
        if not visible or visible[-1]["role"] != "user":
            raise ValueError("ToolSandbox reset did not end in a visible user turn")
        return {"messages": visible, "tools": tools}

    def step(self, actions, content):
        from tool_sandbox.common.execution_context import get_current_context
        from tool_sandbox.common.message_conversion import Message

        roles, observations = self.roles, []
        for action in actions:
            name = self.tools[action["name"]]
            if self.terminal:
                observations.append(observation(action, "Episode already terminated."))
                continue
            if not name.isidentifier():
                raise ValueError("Invalid native ToolSandbox function name")
            arguments = action["arguments"]
            self.execution.add_messages(
                [
                    Message(
                        sender=roles.AGENT,
                        recipient=roles.EXECUTION_ENVIRONMENT,
                        content=f"print(repr({name}(**{arguments!r})))",
                        openai_tool_call_id=action["id"],
                        openai_function_name=action["name"],
                    )
                ]
            )
            self.execution.respond()
            result = self.execution.get_messages()[-1]
            if result.openai_tool_call_id != action["id"]:
                raise ValueError("ToolSandbox response lacks its native call linkage")
            observations.append(observation(action, result.content))
            self.capped = (
                get_current_context().max_sandbox_message_index - self.initial_index
                >= self.scenario.max_messages
            )
            self.terminal = self.capped
        if not actions and not self.terminal:
            self.execution.add_messages(
                [
                    Message(sender=roles.AGENT, recipient=roles.USER, content=content),
                    Message(
                        sender=roles.USER,
                        recipient=roles.EXECUTION_ENVIRONMENT,
                        content="end_conversation()",
                    ),
                ]
            )
            self.execution.respond()
            native = get_current_context().get_database(self.db)
            self.terminal = not native["conversation_active"][-1]
        return {"terminal": self.terminal, "messages": observations}

    def grade(self):
        from tool_sandbox.common.execution_context import get_current_context

        result = self.scenario.evaluation.evaluate(
            get_current_context(),
            self.scenario.max_messages,
        )
        return {
            "success": bool(
                self.terminal and not self.capped and result.similarity == 1.0
            ),
            "criteria": {
                "milestone_similarity": result.milestone_similarity,
                "minefield_similarity": result.minefield_similarity,
                "native_similarity": result.similarity,
                "message_limit": self.capped,
            },
        }

    def close(self):
        if self.clock is not None:
            self.clock.stop()
