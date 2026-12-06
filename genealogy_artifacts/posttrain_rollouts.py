"""Policy sampling with exact token IDs and masks for policy updates."""

import json
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial

import requests
import torch

from . import apertus_rl_dialogue
from .apertus_rl_action import ApertusAction
from .posttrain_data import chat_ids
from .recipe import identity

AGENT_INSTRUCTION = (
    "Use the listed tools to complete the user's task. For each turn, output exactly "
    'one JSON object such as {"name":"tool_name","arguments":{"key":"value"}}. '
    "When done, call "
    '{"name":"chat_with_user","arguments":{"content":"Task Completed"}}.'
)


@dataclass
class Trajectory:
    task: object
    tokens: list
    mask: list
    reward: float = 0
    truncated: bool = False
    session: str | None = None
    recent: list = field(default_factory=list)
    stop_reason: str | None = None
    tools: dict = field(default_factory=dict)


def padded(rows, pad_id, device, *, left=False):
    rows = [list(row) for row in rows]
    width = max(map(len, rows))

    def pad(size):
        return [pad_id] * size

    values = [
        (pad(width - len(row)) + row if left else row + pad(width - len(row)))
        for row in rows
    ]
    attention = [
        (
            [0] * (width - len(row)) + [1] * len(row)
            if left
            else [1] * len(row) + [0] * (width - len(row))
        )
        for row in rows
    ]
    return (
        torch.tensor(values, dtype=torch.int64, device=device),
        torch.tensor(attention, dtype=torch.int64, device=device),
    )


def eos_ids(model, tokenizer):
    default = model.generation_config.eos_token_id
    if default is None:
        default = tokenizer.eos_token_id
    if default is None:
        raise ValueError("The policy must define an end-of-sequence token")
    return [default] if isinstance(default, int) else list(default)


@torch.no_grad()
def sample(
    model,
    tokenizer,
    prompts,
    max_new_tokens,
    temperature,
    *,
    synced_gpus=None,
    stops=None,
):
    ids, attention = padded(prompts, tokenizer.pad_token_id, model.device, left=True)
    stops = stops if stops is not None else eos_ids(model, tokenizer)
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
        if temperature
        else {"do_sample": False}
    )
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"
    ):
        output = model.generate(
            ids,
            attention_mask=attention,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            synced_gpus=synced_gpus,
            eos_token_id=stops,
            pad_token_id=tokenizer.pad_token_id,
            repetition_penalty=1.0,
            num_beams=1,
            return_dict_in_generate=False,
            **sampling,
        )[:, ids.shape[1] :].tolist()
    return trim_responses(output, stops)


def trim_responses(output, stops):
    samples = []
    for generated in output:
        end = next((i + 1 for i, token in enumerate(generated) if token in stops), None)
        samples.append((generated[:end], end is None))
    return samples


@torch.no_grad()
def sample_cached(model, tokenizer, prompts, max_new_tokens, temperature):
    """Prefill each unique prompt once, then sample independent continuations."""
    unique = {}
    indices = [unique.setdefault(tuple(row), len(unique)) for row in prompts]
    pad_id = tokenizer.pad_token_id
    stops = eos_ids(model, tokenizer)
    device = model.device
    ids, attention = padded(list(unique), pad_id, device, left=True)
    positions = (attention.cumsum(dim=-1) - 1).masked_fill(attention == 0, 1)
    expand = torch.tensor(indices, device=device)
    stopping = torch.tensor(stops, device=device)
    alive = torch.ones(len(prompts), device=device, dtype=torch.bool)
    tokens = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(
            input_ids=ids,
            attention_mask=attention,
            position_ids=positions,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        cache.batch_select_indices(expand)
        attention = attention.index_select(0, expand)
        positions = positions[:, -1:].index_select(0, expand)
        logits = output.logits[:, -1].index_select(0, expand)
        extension = torch.ones_like(attention[:, :1])
        for step in range(max_new_tokens):
            if temperature:
                probabilities = (logits.float() / temperature).softmax(dim=-1)
                next_token = torch.multinomial(probabilities, 1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            next_token = torch.where(alive[:, None], next_token, pad_id)
            tokens.append(next_token)
            alive = alive & (~(next_token == stopping).any(dim=-1))
            if step + 1 == max_new_tokens or not alive.any():
                break
            attention = torch.cat((attention, extension), dim=1)
            positions = positions + 1
            output = model(
                input_ids=next_token,
                attention_mask=attention,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = output.logits[:, -1]
    return trim_responses(torch.cat(tokens, dim=1).tolist(), stops)


def request_worker(client, agent, method, **kwargs):
    response = client.post(
        agent["url"].rstrip("/") + "/" + method, json=kwargs, timeout=agent["timeout"]
    )
    response.raise_for_status()
    return response.json()


def environment_contracts(datasets, recorded=None):
    workers = {} if recorded is None else dict(recorded)
    with requests.Session() as client:
        client.trust_env = False
        for source in datasets.values():
            if source["kind"] != "envscaler":
                continue
            url = source["url"]
            if url not in workers:
                workers[url] = request_worker(client, {"timeout": 15, **source}, "info")
            if (
                "worker_sha256" in source
                and identity(workers[url]) != source["worker_sha256"]
            ):
                raise ValueError(f"EnvScaler worker fingerprint mismatch for {url}")
    return workers


def initial_trajectory(task, tokenizer, client, stack, seed, *, apertus_native=False):
    if not task.agent:
        tokens = chat_ids(tokenizer, task.messages, generate=True)
        return Trajectory(task, tokens, [False] * len(tokens))
    initial = request_worker(client, task.agent, "reset", task_id=task.key, seed=seed)
    session = initial["session"]
    stack.callback(request_worker, client, task.agent, "close", session=session)
    if apertus_native:
        tokens = apertus_rl_dialogue.prompt_tokens(tokenizer, initial)
        return Trajectory(task, tokens, [False] * len(tokens), session=session)
    prompt = (
        AGENT_INSTRUCTION
        + "\n\nEnvironment:\n"
        + initial["introduction"]
        + "\n\nTools:\n"
        + json.dumps(initial["tools"], ensure_ascii=False)
        + "\n\nTask:\n"
        + initial["task"]
    )
    tokens = chat_ids(tokenizer, [{"role": "user", "content": prompt}], generate=True)
    return Trajectory(task, tokens, [False] * len(tokens), session=session)


def observation_tokens(tokenizer, text, max_tokens, stops, previous):
    content = tokenizer.encode(text, add_special_tokens=False)
    content = tokenizer.decode(content[:max_tokens], skip_special_tokens=True)
    sample = [{"role": "user", "content": "."}, {"role": "assistant", "content": "."}]
    completed = chat_ids(tokenizer, sample)
    marker = max((i for i, token in enumerate(completed) if token in stops), default=-1)
    if marker < 0:
        raise ValueError(
            "The chat template does not close assistant turns with a stop token"
        )
    prefix = completed[: marker + 1]
    through = chat_ids(
        tokenizer,
        [*sample, {"role": "user", "content": f"Tool observation:\n{content}"}],
        generate=True,
    )
    if through[: len(prefix)] != prefix:
        raise ValueError("The chat template changed completed assistant tokens")
    closing = [] if previous == prefix[-1] else [prefix[-1]]
    return closing + through[len(prefix) :]


def stop_or_advance(
    trajectory,
    tokenizer,
    client,
    generated,
    truncated,
    turn,
    context,
    stops,
    *,
    apertus_parser=None,
):
    trajectory.tokens.extend(generated)
    trajectory.mask.extend([True] * len(generated))
    text = tokenizer.decode(generated, skip_special_tokens=True)
    trajectory.recent = generated
    trajectory.truncated = truncated
    if not trajectory.task.agent:
        trajectory.reward = trajectory.task.score(text)
        return True
    agent = trajectory.task.agent
    action = None
    try:
        if apertus_parser is not None:
            action = apertus_parser(generated, stops)
        else:
            fenced = re.fullmatch(
                r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.DOTALL | re.I
            )
            action = json.loads(fenced[1] if fenced else text)
            if (
                not isinstance(action, dict)
                or not isinstance(action.get("name"), str)
                or not isinstance(action.get("arguments"), dict)
            ):
                raise ValueError("Expected an action object")
    except ValueError:
        result = {
            "done": False,
            "observation": (
                "Invalid action. Make a single call to a declared tool."
                if apertus_parser is not None
                else "Invalid action. Emit a single JSON object."
            ),
        }
    else:
        result = request_worker(
            client, agent, "step", session=trajectory.session, action=action
        )
    if result["done"]:
        trajectory.reward = result["reward"]
        return True
    if turn >= agent["max_turns"]:
        trajectory.truncated = True
        return True
    text = str(result["observation"])
    limit = agent["max_observation_tokens"]
    if apertus_parser is not None:
        continuation = apertus_rl_dialogue.feedback_tokens(tokenizer, text, limit)
    else:
        continuation = observation_tokens(tokenizer, text, limit, stops, generated[-1])
    if len(trajectory.tokens) + len(continuation) >= context:
        trajectory.truncated = True
        return True
    trajectory.tokens.extend(continuation)
    trajectory.mask.extend([False] * len(continuation))
    if apertus_parser is not None:
        apertus_rl_dialogue.record_turn(
            trajectory, tokenizer, generated, continuation, action, result, turn
        )
    return False


def rollout_batches(tasks, spec):
    for agentic in (False, True):
        indices = [i for i, task in enumerate(tasks) if bool(task.agent) == agentic]
        width = spec["rollout_batch_size"]
        if agentic:
            width = min(width, spec.get("agent_rollout_batch_size", 4))
        for start in range(0, len(indices), width):
            yield indices[start : start + width]


def rollout(
    model,
    tokenizer,
    tasks,
    spec,
    *,
    temperature,
    seed,
    group_size=1,
    sampler=None,
    adapter=None,
):
    if sampler is None:
        sampler = sample_cached if spec.get("rollout_backend") == "cached" else sample
    model.eval()
    max_new_tokens = spec["max_new_tokens"]
    stops = adapter.stops if adapter else eos_ids(model, tokenizer)
    initialize = adapter.initial if adapter else initial_trajectory
    advance = adapter.advance if adapter else stop_or_advance
    if (
        adapter is None
        and getattr(getattr(model, "config", None), "model_type", None)
        == "apertus1p5_text"
    ):
        initialize = partial(initial_trajectory, apertus_native=True)
        advance = partial(stop_or_advance, apertus_parser=ApertusAction(tokenizer))
    context = spec["context"]
    result = [None] * len(tasks)
    with requests.Session() as client:
        client.trust_env = False
        for indices in rollout_batches(tasks, spec):
            with ExitStack() as stack:
                batch = [
                    initialize(
                        tasks[i], tokenizer, client, stack, seed + i // group_size
                    )
                    for i in indices
                ]
                if any(not 0 < len(item.tokens) < context for item in batch):
                    raise ValueError(
                        "A rollout prompt leaves no room within the configured context"
                    )
                for i, trajectory in zip(indices, batch, strict=True):
                    result[i] = trajectory
                active = batch
                turn = 0
                while active:
                    turn += 1
                    groups = {}
                    for item in active:
                        cap = min(max_new_tokens, context - len(item.tokens))
                        groups.setdefault(cap, []).append(item)
                    active = []
                    for cap, group in groups.items():
                        samples = sampler(
                            model,
                            tokenizer,
                            [item.tokens for item in group],
                            cap,
                            temperature,
                        )
                        active.extend(
                            item
                            for item, (tokens, truncated) in zip(
                                group, samples, strict=True
                            )
                            if not advance(
                                item,
                                tokenizer,
                                client,
                                tokens,
                                truncated,
                                turn,
                                context,
                                stops,
                            )
                        )
    if any(not 0 <= item.reward <= 1 for item in result):
        raise ValueError("Verifier rewards must be finite numbers in [0, 1]")
    return result
