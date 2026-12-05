"""Policy sampling with exact token IDs and masks for policy updates."""

import hashlib
import json
import re
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from threading import Lock, local
from time import perf_counter

import requests
import torch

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
    invalid_actions: int = 0
    native_envelope_actions: int = 0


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


def eos_ids(model, tokenizer, action_format=None):
    default = model.generation_config.eos_token_id
    if default is None:
        default = tokenizer.eos_token_id
    if default is None:
        raise ValueError("The policy must define an end-of-sequence token")
    stops = [default] if isinstance(default, int) else list(default)
    if action_format in ("gemma_native_tool_turn", "gemma_native_tool_turn_json"):
        from .posttrain_weights import GEMMA_TEXT

        if model.config.model_type not in GEMMA_TEXT:
            raise ValueError("Native Gemma tool-turn stops require a Gemma text policy")
        close = tokenizer.convert_tokens_to_ids("<tool_call|>")
        if tokenizer.convert_ids_to_tokens(close) != "<tool_call|>":
            raise ValueError("Tokenizer lacks the Gemma tool-call closing delimiter")
        stops = list(dict.fromkeys([*stops, close]))
    return stops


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
    share_prefill=False,
    custom_generate=None,
    prefill_chunk_size=None,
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
        kwargs = {}
        if prefill_chunk_size is not None and ids.size(1) > prefill_chunk_size:
            if share_prefill or custom_generate is not None:
                raise ValueError("Chunked HF prefill requires a fresh HF cache")
            kwargs["prefill_chunk_size"] = prefill_chunk_size
        if share_prefill and min(map(len, prompts)) > 1:
            unique = {}
            indices = [unique.setdefault(tuple(row), len(unique)) for row in prompts]
            if len(unique) < len(prompts):
                prefix, mask = padded(
                    unique, tokenizer.pad_token_id, model.device, left=True
                )
                mask = mask[:, :-1]
                positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
                cache = model(
                    input_ids=prefix[:, :-1],
                    attention_mask=mask,
                    position_ids=positions,
                    logits_to_keep=1,
                    use_cache=True,
                ).past_key_values
                cache.batch_select_indices(torch.tensor(indices, device=model.device))
                kwargs["past_key_values"] = cache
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
            custom_generate=custom_generate,
            **sampling,
            **kwargs,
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
            for url in (source["url"], *source.get("replica_urls", ())):
                if url not in workers:
                    workers[url] = request_worker(
                        client, {"timeout": 15, **source, "url": url}, "info"
                    )
                if (
                    "worker_sha256" in source
                    and identity(workers[url]) != source["worker_sha256"]
                ):
                    raise ValueError(f"EnvScaler worker fingerprint mismatch for {url}")
    return workers


def initial_trajectory(task, tokenizer, client, stack, seed):
    if not task.agent:
        tokens = chat_ids(tokenizer, task.messages, generate=True)
        return Trajectory(task, tokens, [False] * len(tokens))
    initial = request_worker(client, task.agent, "reset", task_id=task.key, seed=seed)
    session = initial["session"]
    stack.callback(request_worker, client, task.agent, "close", session=session)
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


def observation_text(tokenizer, text, max_tokens):
    content = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(content[:max_tokens], skip_special_tokens=True)


def observation_tokens(tokenizer, text, max_tokens, stops, previous):
    content = observation_text(tokenizer, text, max_tokens)
    sample = [{"role": "user", "content": "."}, {"role": "assistant", "content": "."}]
    completed = chat_ids(tokenizer, sample)
    marker = max((i for i, token in enumerate(completed) if token in stops), default=-1)
    if marker < 0:
        # Gemma's exported policy can stop on EOS while its chat template
        # closes an assistant message with the separate <turn|> token.
        turn_end = tokenizer.convert_tokens_to_ids("<turn|>")
        if (
            turn_end is not None
            and tokenizer.convert_ids_to_tokens(turn_end) == "<turn|>"
            and turn_end in completed
        ):
            marker = len(completed) - completed[::-1].index(turn_end) - 1
    if marker < 0:
        raise ValueError(
            "The chat template does not close assistant turns with a recognized delimiter"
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


class GemmaToolAction:
    """Decode one complete released Gemma tool-call envelope."""

    def __init__(self, tokenizer, *, native_feedback=False, wrapped_json=False):
        self.tokenizer = tokenizer
        self.native_feedback = native_feedback
        self.wrapped_json = wrapped_json
        self.open, self.close = tokenizer.convert_tokens_to_ids(
            ["<|tool_call>", "<tool_call|>"]
        )
        if not tokenizer.response_template or self.open == self.close:
            raise ValueError(
                "Gemma native actions require the released response template"
            )

    def __call__(self, generated, stops):
        ids = (
            generated[:-1]
            if generated[-1] in stops and generated[-1] != self.close
            else generated
        )
        if ids.count(self.open) != 1 or ids.count(self.close) != 1:
            raise ValueError("Expected one complete Gemma tool-call envelope")
        raw = self.tokenizer.decode(ids, skip_special_tokens=False).strip()
        if not (raw.startswith("<|tool_call>") and raw.endswith("<tool_call|>")):
            raise ValueError("Expected an isolated Gemma tool call")
        if self.wrapped_json and raw.startswith("<|tool_call>call:{"):
            body = raw.removeprefix("<|tool_call>call:").removesuffix("<tool_call|>")
            action = json.loads(body, object_pairs_hook=unique_json_fields, parse_constant=invalid_json_constant)
            if (
                not isinstance(action, dict)
                or set(action) != {"name", "arguments"}
                or not isinstance(action["name"], str)
                or not action["name"]
                or not isinstance(action["arguments"], dict)
            ):
                raise ValueError("Expected one named tool with an argument object")
            return action
        parsed = self.tokenizer.parse_response(raw, prefix="")
        if not isinstance(parsed, dict):
            raise ValueError("Malformed Gemma response")
        calls = parsed.get("tool_calls", [])
        if (
            not isinstance(calls, list)
            or len(calls) != 1
            or not isinstance(calls[0], dict)
            or parsed.get("content")
            or calls[0].get("type") != "function"
        ):
            raise ValueError("Expected a single Gemma function call")
        action = calls[0].get("function", {})
        if (
            not isinstance(action, dict)
            or not isinstance(action.get("name"), str)
            or not isinstance(action.get("arguments"), dict)
        ):
            raise ValueError("Invalid Gemma function arguments")
        return {"name": action["name"], "arguments": action["arguments"]}

    def observation(self, name, text, max_tokens, previous):
        content = observation_text(self.tokenizer, text, max_tokens)
        call = {"type": "function", "function": {"name": name, "arguments": {}}}
        messages = [
            {"role": "user", "content": "."},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "name": name, "content": content},
        ]
        rendered = chat_ids(self.tokenizer, messages, generate=True)
        suffix = rendered[rendered.index(self.close) + 1 :]
        opening = self.tokenizer.convert_tokens_to_ids("<|tool_response>")
        if not suffix or suffix[0] != opening:
            raise ValueError("Gemma's template did not open a native tool response")
        return suffix[1:] if previous == opening else suffix


def unique_json_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated JSON field in a Gemma tool call")
    return fields


def invalid_json_constant(_value):
    raise ValueError("Nonfinite JSON number in a Gemma tool call")


def json_action(text):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.DOTALL | re.I)
    action = json.loads(fenced[1] if fenced else text)
    if (
        not isinstance(action, dict)
        or not isinstance(action.get("name"), str)
        or not isinstance(action.get("arguments"), dict)
    ):
        raise ValueError("Expected an action object")
    return action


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
    native_parser=None,
    apertus_delimiters=None,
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
    native = False
    try:
        if apertus_delimiters and generated and generated[0] == apertus_delimiters[0]:
            boundary = generated.index(apertus_delimiters[1])
            tail = generated[boundary + 1 :]
            if tail and tail[-1] in stops:
                tail = tail[:-1]
            if any(token in apertus_delimiters for token in tail):
                raise ValueError(
                    "Expected one closed Apertus thought before the action"
                )
            action = json_action(tokenizer.decode(tail, skip_special_tokens=False))
            trajectory.native_envelope_actions += 1
        else:
            action = json_action(text)
    except ValueError:
        action = None
        if native_parser is not None:
            try:
                action = native_parser(generated, stops)
            except (ValueError, KeyError, TypeError):
                pass
            else:
                native = True
                trajectory.native_envelope_actions += 1
    if action is None:
        trajectory.invalid_actions += 1
        result = {
            "done": False,
            "observation": "Invalid action. Emit a single JSON object.",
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
    continuation = (
        native_parser.observation(action["name"], text, limit, generated[-1])
        if native and native_parser.native_feedback
        else observation_tokens(tokenizer, text, limit, stops, generated[-1])
    )
    if len(trajectory.tokens) + len(continuation) >= context:
        trajectory.truncated = True
        return True
    trajectory.tokens.extend(continuation)
    trajectory.mask.extend([False] * len(continuation))
    return False


def rollout_batches(tasks, spec):
    for agentic in (False, True):
        indices = [i for i, task in enumerate(tasks) if bool(task.agent) == agentic]
        width = spec["rollout_batch_size"]
        if agentic:
            width = min(width, spec.get("agent_rollout_batch_size", 4))
            width = spec.get("rollout_session_batch_size", width)
            if indices and spec.get("rollout_refill_sessions"):
                yield indices
                continue
        for start in range(0, len(indices), width):
            yield indices[start : start + width]


def generation_groups(active, context, max_tokens, width):
    groups = {}
    for item in active:
        cap = min(max_tokens, context - len(item.tokens))
        groups.setdefault(cap, []).append(item)
    for cap, items in groups.items():
        for start in range(0, len(items), width):
            yield cap, items[start : start + width]


class WorkerConnections:
    """Reuse a native HTTP connection per executor thread across episodes and turns."""

    def __init__(self, lifetime):
        self.lifetime = lifetime
        self.threads = local()
        self.lock = Lock()

    def post(self, *args, **kwargs):
        if not hasattr(self.threads, "client"):
            client = requests.Session()
            client.trust_env = False
            with self.lock:
                self.lifetime.callback(client.close)
            self.threads.client = client
        return self.threads.client.post(*args, **kwargs)


def dispatch_responses(sampler, generate, group, accept, timings):
    """Dispatch each row once, including EOS rows emitted during graph replay."""
    sent = set()

    def dispatch(index, response):
        if index in sent:
            raise RuntimeError("A generated row was dispatched twice")
        sent.add(index)
        accept(index, response)

    sampler.on_response = dispatch
    try:
        samples = generate()
        if len(samples) != len(group):
            raise ValueError("Expected one response per active episode")
        if timings is not None:
            timings["early_tool_dispatches"] = timings.get(
                "early_tool_dispatches", 0
            ) + len(sent)
        for index, response in enumerate(samples):
            if index not in sent:
                dispatch(index, response)
    finally:
        sampler.on_response = None


def pipelined_turn(sampler, generate, group, advance, pool, timings):
    """Start independent native turns as their EOS rows finish decoding."""
    pending = {}

    def accept(index, response):
        pending[index] = pool.submit(advance, (group[index], response))

    try:
        dispatch_responses(sampler, generate, group, accept, timings)
    finally:
        start = perf_counter()
        wait(pending.values())
        if timings is not None:
            timings["environment_phase_seconds"] += perf_counter() - start
    return [pending[index].result() for index in range(len(group))]


@dataclass
class PendingResponse:
    trajectory: Trajectory
    turn: int = 1
    tokens: list = field(default_factory=list)

    def remaining(self, context, max_tokens):
        return min(max_tokens, context - len(self.trajectory.tokens)) - len(self.tokens)


def interleave_responses(
    batch,
    sampler,
    generate,
    advance,
    pool,
    timings,
    *,
    quantum,
    width,
    context,
    max_tokens,
    refill=None,
    slice_to_shortest=False,
):
    """Share decode slots between long actions and other native episodes."""
    ready = [PendingResponse(item) for item in batch]
    pending = {}

    try:
        while ready or pending:
            if not ready:
                start = perf_counter()
                wait(pending, return_when=FIRST_COMPLETED)
                if timings is not None:
                    timings["environment_phase_seconds"] += perf_counter() - start
            for future, state in tuple(pending.items()):
                if future.done():
                    del pending[future]
                    outcome = future.result()
                    if state is None:
                        ready.append(PendingResponse(outcome))
                    elif not outcome:
                        ready.append(state)
                    elif refill is not None:
                        new = refill()
                        if new is not None:
                            pending[new] = None
            if not ready:
                continue

            limit = quantum if len(ready) + len(pending) > 1 else max_tokens
            if slice_to_shortest:
                group, ready = ready[:width], ready[width:]
                cap = min(limit, *(s.remaining(context, max_tokens) for s in group))
            else:
                cap = min(limit, ready[0].remaining(context, max_tokens))
                group, waiting = [], []
                for state in ready:
                    if (
                        len(group) < width
                        and min(limit, state.remaining(context, max_tokens)) == cap
                    ):
                        group.append(state)
                    else:
                        waiting.append(state)
                ready = waiting

            def sample_group():
                prompts = [state.trajectory.tokens + state.tokens for state in group]
                if getattr(sampler, "lookup_backend", None) != "batched":
                    return generate(prompts, cap)
                # A resumed slice already contains policy-generated history.
                # A fresh tool observation starts the repetition check over.
                sampler.resuming_lookup = all(
                    len(state.tokens) >= 128 for state in group
                )
                try:
                    return generate(prompts, cap)
                finally:
                    sampler.resuming_lookup = False

            def accept(index, response):
                state = group[index]
                tokens, capped = response
                allowance = state.remaining(context, max_tokens)
                if not tokens or len(tokens) > cap or (capped and len(tokens) != cap):
                    raise ValueError("Decoder returned an invalid response slice")
                state.tokens.extend(tokens)
                if capped and len(tokens) < allowance:
                    ready.append(state)
                    return
                # The worker owns this action and session until its reply arrives.
                future = pool.submit(
                    advance, state.trajectory, state.tokens, capped, state.turn
                )
                pending[future] = state
                state.turn += 1
                state.tokens = []

            dispatch_responses(sampler, sample_group, group, accept, timings)
    finally:
        # The caller closes every native session on exit, including on exceptions.
        wait(pending)


def check_response_quantum(model):
    # Restarting generate mid-response changes processors conditioned on the
    # initial prompt length (e.g. min_new_tokens or a forced last token).
    # Accept only model generation settings whose semantics survive a split.
    from transformers import GenerationConfig

    allowed = {
        "bos_token_id",
        "pad_token_id",
        "eos_token_id",
        "do_sample",
        "temperature",
        "top_k",
        "top_p",
        "suppress_tokens",
        "transformers_version",
        "_from_model_config",
    }
    defaults = GenerationConfig().to_dict()
    unsupported = sorted(
        k
        for k, v in model.generation_config.to_dict().items()
        if k not in allowed and v != defaults.get(k)
    )
    if unsupported:
        raise ValueError(
            f"Response slicing is unqualified for generation settings {unsupported}"
        )


def rollout(
    model,
    tokenizer,
    tasks,
    spec,
    *,
    temperature,
    seed,
    group_size=1,
    episode_offset=0,
    episode_indices=None,
    timings=None,
    check_cancelled=None,
    sampler=None,
    adapter=None,
):
    if sampler is None:
        sampler = sample_cached if spec.get("rollout_backend") == "cached" else sample
    model.eval()
    max_new_tokens = spec["max_new_tokens"]
    stops = adapter.stops if adapter else eos_ids(model, tokenizer, spec.get("rollout_action_format"))
    initialize = adapter.initial if adapter else initial_trajectory
    advance = adapter.advance if adapter else stop_or_advance
    action_format = spec.get("rollout_action_format", "json")
    if action_format == "apertus_closed_thought_json":
        if model.config.model_type != "apertus1p5_text" or adapter is not None:
            raise ValueError("Closed-thought actions require an Apertus text policy")
        delimiters = tuple(
            tokenizer.convert_tokens_to_ids(token)
            for token in ("<|inner_prefix|>", "<|inner_suffix|>")
        )
        advance = partial(stop_or_advance, apertus_delimiters=delimiters)
    if action_format in ("gemma_native_or_json", "gemma_native_dialogue", "gemma_native_tool_turn", "gemma_native_tool_turn_json"):
        from .posttrain_weights import GEMMA_TEXT

        if model.config.model_type not in GEMMA_TEXT or adapter is not None:
            raise ValueError("Gemma native actions require a Gemma text policy")
        parser = GemmaToolAction(
            tokenizer,
            native_feedback=action_format in ("gemma_native_dialogue", "gemma_native_tool_turn", "gemma_native_tool_turn_json"),
            wrapped_json=action_format == "gemma_native_tool_turn_json",
        )
        advance = partial(stop_or_advance, native_parser=parser)
    context = spec["context"]
    quantum = spec.get("rollout_response_quantum")
    if quantum is not None:
        check_response_quantum(model)

    def generate_rows(prompts, cap):
        if check_cancelled is not None:
            check_cancelled()
        return sampler(model, tokenizer, prompts, cap, temperature)

    result = [None] * len(tasks)
    if episode_indices is None:
        episode_indices = range(episode_offset, episode_offset + len(tasks))
    if len(episode_indices) != len(tasks):
        raise ValueError("Expected one global rollout index per task")
    parallel = spec.get("rollout_backend") in {
        "replicated_envscaler",
        "expert_parallel_envscaler",
        "tensor_parallel_envscaler",
    }
    pipelined = (
        parallel and getattr(sampler, "pipeline_tools", False) and len(tasks) > 1
    )
    with ExitStack() as lifetime:
        client = lifetime.enter_context(requests.Session())
        client.trust_env = False
        shared_pool = None
        if pipelined:
            client = WorkerConnections(lifetime.enter_context(ExitStack()))
            shared_pool = lifetime.enter_context(ThreadPoolExecutor(min(len(tasks), 8)))
        for indices in rollout_batches(tasks, spec):
            with ExitStack() as stack:
                pool = shared_pool
                if pool is None and parallel and len(indices) > 1:
                    pool = stack.enter_context(ThreadPoolExecutor(min(len(indices), 8)))

                def ordered(function, values):
                    start = perf_counter()
                    try:
                        if pool is None:
                            return [function(value) for value in values]
                        futures = [pool.submit(function, value) for value in values]
                        wait(futures)
                        return [future.result() for future in futures]
                    finally:
                        if timings is not None:
                            timings["environment_phase_seconds"] += (
                                perf_counter() - start
                            )

                # Each remote session may advance on a different thread from the
                # preceding turn. Only one operation per episode is ever in flight.
                episode_stacks = {i: ExitStack() for i in indices}
                stack.callback(
                    ordered, lambda item: item.close(), episode_stacks.values()
                )
                refilling = bool(
                    tasks[indices[0]].agent and spec.get("rollout_refill_sessions")
                )
                frontier = (
                    spec["rollout_session_batch_size"] if refilling else len(indices)
                )
                remaining = iter(indices[frontier:])
                clients = {}

                def begin(i):
                    local = client
                    if pool and not pipelined:
                        local = episode_stacks[i].enter_context(requests.Session())
                        local.trust_env = False
                    item = initialize(
                        tasks[i],
                        tokenizer,
                        local,
                        episode_stacks[i],
                        seed + episode_indices[i] // group_size,
                    )
                    if not 0 < len(item.tokens) < context:
                        raise ValueError(
                            "A rollout prompt leaves no room within "
                            "the configured context"
                        )
                    clients[id(item)] = local, episode_stacks[i]
                    result[i] = item
                    return item

                batch = ordered(begin, indices[:frontier])

                def refill():
                    index = next(remaining, None)
                    return pool.submit(begin, index) if index is not None else None

                def advance_episode(item, tokens, capped, turn):
                    try:
                        local, session_stack = clients[id(item)]
                        ended = advance(
                            item,
                            tokenizer,
                            local,
                            tokens,
                            capped,
                            turn,
                            context,
                            stops,
                        )
                        if ended and refilling:
                            session_stack.close()
                        return ended
                    except requests.HTTPError as error:
                        fingerprint = hashlib.sha256(item.task.key.encode()).hexdigest()
                        status = error.response.status_code
                        raise RuntimeError(
                            f"Native turn {turn} returned HTTP {status} "
                            f"for task SHA-256 {fingerprint}"
                        ) from error

                active = batch
                decode_width = spec["rollout_batch_size"]
                if tasks[indices[0]].agent:
                    decode_width = min(
                        decode_width, spec.get("agent_rollout_batch_size", 4)
                    )
                if (
                    quantum is not None
                    and tasks[indices[0]].agent
                    and (len(batch) > 1 or refilling)
                ):
                    if pool is None or not getattr(sampler, "pipeline_tools", False):
                        raise ValueError(
                            "Response slicing requires a pipelined native sampler"
                        )
                    interleave_responses(
                        batch,
                        sampler,
                        generate_rows,
                        advance_episode,
                        pool,
                        timings,
                        quantum=quantum,
                        width=decode_width,
                        context=context,
                        max_tokens=max_new_tokens,
                        refill=refill if refilling else None,
                        slice_to_shortest=spec.get("rollout_slice_to_shortest", False),
                    )
                    continue
                turn = 0
                while active:
                    turn += 1
                    groups = generation_groups(
                        active, context, max_new_tokens, decode_width
                    )
                    active = []
                    for cap, group in groups:

                        def generate():
                            return generate_rows([item.tokens for item in group], cap)

                        def advance_one(pair):
                            item, (tokens, truncated) = pair
                            return advance_episode(item, tokens, truncated, turn)

                        if pool is not None and getattr(
                            sampler, "pipeline_tools", False
                        ):
                            done = pipelined_turn(
                                sampler, generate, group, advance_one, pool, timings
                            )
                        else:
                            done = ordered(
                                advance_one, zip(group, generate(), strict=True)
                            )
                        active.extend(
                            item
                            for item, ended in zip(group, done, strict=True)
                            if not ended
                        )
    if any(not 0 <= item.reward <= 1 for item in result):
        raise ValueError("Verifier rewards must be finite numbers in [0, 1]")
    return result
