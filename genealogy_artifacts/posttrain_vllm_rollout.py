"""Colocated vLLM BF16 rollouts with live ZeRO-3 weight synchronization."""

import base64
import pickle
from collections.abc import Sized
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from threading import BoundedSemaphore, Event, Lock
from time import perf_counter
from urllib.parse import urlsplit

import requests
import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor

from .posttrain_rollouts import (
    GemmaToolAction,
    check_response_quantum,
    eos_ids,
    initial_trajectory,
    stop_or_advance,
)
from .posttrain_weights import GEMMA_TEXT, checkpoint_tensors


def request(session, url, route, **kwargs):
    # A queued long tool turn can outlive a control RPC on a busy replica.
    read_timeout = 900 if route == "/v1/completions" else 240
    response = session.post(
        url + route, timeout=(10, read_timeout), allow_redirects=False, **kwargs
    )
    response.raise_for_status()
    return response.json()


def live_weight_chunks(model, limit):
    chunk = []
    used = 0
    for tensor, aliases in checkpoint_tensors(model):
        shape = tuple(getattr(tensor, "ds_shape", tensor.shape))
        size = getattr(tensor, "ds_numel", tensor.numel()) * tensor.element_size()
        if chunk and used + size > limit:
            yield chunk
            chunk, used = [], 0
        name = next((a for a in aliases if a.startswith("model.")), aliases[0])
        chunk.append((name, tensor, shape, size))
        used += size
    if chunk:
        yield chunk


@torch.no_grad()
def push_live_weights(mesh, model, client, url, version, *, pipeline=False):
    """Keep IPC storage live through finish and reuse each buffer only after its ACK."""
    from deepspeed import zero

    chunks = list(live_weight_chunks(model, 256 << 20))
    count = min(2 if pipeline else 1, len(chunks))
    device = torch.device("cuda", torch.cuda.current_device())
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    buffers = []
    for slot in range(count):
        capacity = max(sum(row[3] for row in chunk) for chunk in chunks[slot::count])
        buffers.append(
            mesh.all(lambda: torch.empty(capacity, dtype=torch.uint8, device=device))
        )
    mesh.on_hosts(
        request,
        client,
        url,
        "/init_weight_transfer_engine",
        json={"init_info": {"packed": True}},
    )
    mesh.on_hosts(request, client, url, "/start_weight_update")
    # Only the HTTP receiver runs on the worker thread. ZeRO and control
    # collectives always run on the trainer thread in identical rank order.
    pool = (
        ThreadPoolExecutor(max_workers=1)
        if count == 2 and mesh.local_rank == 0
        else None
    )
    with pool if pool is not None else nullcontext():
        pending = None
        for i, chunk in enumerate(chunks):
            slot = i % count
            buf = buffers[slot]
            params = [tensor for _, tensor, _, _ in chunk if hasattr(tensor, "ds_id")]

            def stage():
                with zero.GatheredParameters(params) if params else nullcontext():
                    offset = 0
                    for _, tensor, shape, size in chunk:
                        if tuple(tensor.shape) != shape:
                            raise ValueError(
                                "Incomplete live parameter during IPC transfer"
                            )
                        buf[offset : offset + size].copy_(
                            tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                        )
                        offset += size
                    torch.cuda.current_stream(device).synchronize()

            mesh.all(stage)
            # vLLM caches one imported allocation. Switching slots drops its
            # previous mapping, so each switch needs a fresh CUDA IPC refcount.
            if i == 0 or count == 2:
                handles = mesh.host_gather((uuid, reduce_tensor(buf)[1]))
                encoded = (
                    base64.b64encode(pickle.dumps(dict(handles))).decode("ascii")
                    if mesh.local_rank == 0
                    else None
                )
            info = {
                "names": [row[0] for row in chunk],
                "dtype_names": [
                    str(row[1].dtype).removeprefix("torch.") for row in chunk
                ],
                "shapes": [row[2] for row in chunk],
                "tensor_sizes": [row[3] for row in chunk],
                "ipc_handles_pickled": encoded,
            }
            if count == 1:
                mesh.on_hosts(
                    request, client, url, "/update_weights", json={"update_info": info}
                )
            else:

                def submit():
                    if pending is not None:
                        pending.result()
                    return pool.submit(
                        request,
                        client,
                        url,
                        "/update_weights",
                        json={"update_info": info},
                    )

                pending = mesh.on_hosts(submit)
        if count == 2:
            mesh.on_hosts(lambda: pending.result())
    mesh.on_hosts(
        request,
        client,
        url,
        "/finish_weight_update",
        json={"weight_version": str(version)},
    )
    mesh.on_hosts(request, client, url, "/shutdown_weight_transfer_engine")


def complete(client, url, tokens, cap, stops, temperature, seed):
    result = request(
        client,
        url,
        "/v1/completions",
        json={
            "model": "live-policy",
            "prompt": tokens,
            "max_tokens": cap,
            "temperature": temperature,
            "top_k": -1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "seed": seed,
            "stop_token_ids": stops,
            "return_token_ids": True,
            "add_special_tokens": False,
        },
    )
    (choice,) = result["choices"]
    if choice.get("prompt_token_ids") != tokens:
        raise ValueError("The inference engine changed the native transcript")
    generated = choice["token_ids"]
    # The transcript includes the sampled stop token. Some serving adapters
    # expose it only as stop_reason when returning the completed token list.
    reason = choice.get("stop_reason")
    if choice["finish_reason"] == "stop" and (
        not generated or generated[-1] not in stops
    ):
        if type(reason) is not int or reason not in stops:
            raise ValueError("The inference engine omitted the sampled stop token")
        generated = [*generated, reason]
    capped = not generated or generated[-1] not in stops
    if (
        choice["finish_reason"] not in {"length", "stop"}
        or not 0 < len(generated) <= cap
        or (capped and len(generated) != cap)
        or any(tok in stops for tok in generated[:-1])
    ):
        raise ValueError("Inference response does not match its EOS or length boundary")
    details = result["usage"].get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is not None and (
        type(cached) is not int or not 0 <= cached <= len(tokens)
    ):
        raise ValueError("Inference returned an invalid cached prompt token count")
    fresh = None if cached is None else len(tokens) - cached
    return generated, capped, fresh


class NativeConnection:
    def __init__(self, session, slots):
        self.session = session
        self.slots = slots
        self.intervals = []

    def post(self, *args, **kwargs):
        start = perf_counter()
        try:
            with self.slots:
                return self.session.post(*args, **kwargs)
        finally:
            self.intervals.append((start, perf_counter()))


def active_seconds(intervals):
    """Wall time covered by concurrent requests, counted once."""
    seconds, end = 0.0, 0.0
    for start, stop in sorted(intervals):
        seconds += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return seconds


def claim_prompt_groups(store, key, prompts, group, assigned, *, shard_size=None):
    """Claim contiguous siblings on demand with stable global episode and draw IDs."""
    width = group if shard_size is None else shard_size
    if width < 1 or group % width:
        raise ValueError("Serving claim width must divide the prompt group")
    total = prompts * group
    while (start := store.add(key, width) - width) < total:
        for index in range(start, start + width):
            assigned.append(index)
            yield index


def concurrent_episodes(
    controller,
    batch,
    spec,
    seed,
    url,
    *,
    first_group=0,
    episode_indices=None,
    check_cancelled=None,
):
    from .posttrain_zero3 import task_on_replica

    model, tokenizer = controller.model, controller.tokenizer
    stops = eos_ids(model, tokenizer)
    parser = GemmaToolAction(tokenizer, native_feedback=True)
    group = spec["samples_per_prompt"]
    if episode_indices is None:
        episode_indices = range(first_group * group, (first_group + len(batch)) * group)
    tasks = [
        task_on_replica(task, first_group + i) for i, (_, task) in enumerate(batch)
    ]
    cancelled = Event()
    failure_lock = Lock()
    first_failure = None
    native_slots = {
        endpoint: BoundedSemaphore(8)
        for endpoint in {task.agent["url"] for task in tasks}
    }

    def episode(index):
        nonlocal first_failure
        task = tasks[index // group - first_group]
        try:
            if cancelled.is_set():
                raise RuntimeError("Another native episode failed")
            with ExitStack() as stack:
                client = stack.enter_context(requests.Session())
                client.trust_env = False
                native = NativeConnection(client, native_slots[task.agent["url"]])
                trajectory = initial_trajectory(
                    task, tokenizer, native, stack, seed + index // group
                )
                fresh, known = 0, True
                decode_intervals = []
                for turn in range(1, task.agent["max_turns"] + 1):
                    if check_cancelled is not None:
                        check_cancelled()
                    if cancelled.is_set():
                        raise RuntimeError("Another native episode failed")
                    cap = min(
                        spec["max_new_tokens"], spec["context"] - len(trajectory.tokens)
                    )
                    if cap < 1:
                        raise ValueError(
                            "Native prompt exhausted the configured context"
                        )
                    # One independent draw stream per action. Worker reset seeds
                    # remain shared within the approved prompt group.
                    draw_seed = (
                        seed + index * (task.agent["max_turns"] + 1) + turn
                    ) % (2**63 - 1)
                    decode_started = perf_counter()
                    tokens, capped, computed = complete(
                        client,
                        url,
                        trajectory.tokens,
                        cap,
                        stops,
                        spec["temperature"],
                        draw_seed,
                    )
                    decode_intervals.append((decode_started, perf_counter()))
                    known &= computed is not None
                    fresh += computed or 0
                    if stop_or_advance(
                        trajectory,
                        tokenizer,
                        native,
                        tokens,
                        capped,
                        turn,
                        spec["context"],
                        stops,
                        native_parser=parser,
                    ):
                        if not 0 <= trajectory.reward <= 1:
                            raise ValueError("Invalid native reward")
                        return (
                            trajectory,
                            fresh if known else None,
                            native.intervals,
                            decode_intervals,
                        )
                raise RuntimeError(
                    "Native trajectory failed to terminate at its turn cap"
                )
        except Exception as error:
            # map() raises in submission order. Keep the originating error when
            # an earlier submitted sibling notices cancellation first.
            with failure_lock:
                if first_failure is None:
                    first_failure = error
                cancelled.set()
            raise

    started = perf_counter()
    jobs = enumerate(episode_indices)
    take_job = Lock()
    sessions = min(
        len(tasks) * group, spec["agent_rollout_batch_size"], spec["rollout_batch_size"]
    )
    if isinstance(episode_indices, Sized):
        sessions = min(sessions, len(episode_indices))

    def drain(_):
        rows = []
        while not cancelled.is_set():
            with take_job:
                job = next(jobs, None)
            if job is None:
                break
            position, index = job
            rows.append((position, episode(index)))
        return rows

    rows = []
    if sessions:
        with ThreadPoolExecutor(max_workers=sessions) as pool:
            try:
                for completed in pool.map(drain, range(sessions)):
                    rows.extend(completed)
            except Exception:
                if first_failure is not None:
                    raise first_failure
                raise
    rows.sort(key=lambda row: row[0])
    results = [result for _, result in rows]
    metrics = dict(
        episodes=len(rows),
        local_rollout_seconds=perf_counter() - started,
        concurrent_sessions=min(len(rows), sessions),
        rollout_engine="vllm",
    )
    workers = [span for _, _, intervals, _ in results for span in intervals]
    decoding = [span for _, _, _, intervals in results for span in intervals]
    metrics["environment_phase_seconds"] = active_seconds(workers)
    metrics["decode_wall_seconds"] = active_seconds(decoding)
    metrics["overlapping_decode_environment_seconds"] = max(
        0.0,
        metrics["environment_phase_seconds"]
        + metrics["decode_wall_seconds"]
        - active_seconds(workers + decoding),
    )
    if all(fresh is not None for _, fresh, _, _ in results):
        metrics["prefill_tokens_computed"] = sum(fresh for _, fresh, _, _ in results)
    controller.replica_metrics = [metrics]
    return [trajectory for trajectory, _, _, _ in results]


def ordered_episodes(results, total):
    ordered = [None] * total
    for assigned, items, _ in results:
        for index, item in zip(assigned, items, strict=True):
            if not 0 <= index < total or ordered[index] is not None:
                raise ValueError("Invalid or duplicate global rollout sample")
            ordered[index] = item
    if any(item is None for item in ordered):
        raise ValueError("Missing global rollout sample")
    return ordered


def paged_rollout(controller, batch, spec, seed):
    from .posttrain_zero3 import episode_shards

    mesh, model = controller.mesh, controller.model
    url = spec["rollout_vllm_url"].rstrip("/")
    if (
        model.config.model_type not in GEMMA_TEXT
        or spec.get("rollout_action_format") != "gemma_native_dialogue"
    ):
        raise ValueError(
            "The colocated inference qualification requires native Gemma dialogue"
        )
    check_response_quantum(model)
    if getattr(model.generation_config, "suppress_tokens", None):
        raise ValueError(
            "Colocated inference cannot apply this policy's suppression list"
        )
    width = spec.get("rollout_vllm_tensor_parallel_size", mesh.local_world)
    replicas = mesh.rollout_replicas(width)
    port = urlsplit(url).port + mesh.local_rank // width
    if urlsplit(url).port + mesh.local_world // width - 1 > 65535:
        raise ValueError("Serving replica ports exceed 65535")
    url = f"http://127.0.0.1:{port}"
    shards = None
    dynamic = spec.get("rollout_dynamic_groups", False)
    group = spec["samples_per_prompt"]
    if dynamic:
        store = dist.distributed_c10d._get_process_group_store(mesh.control)
        counter = f"envscaler-prompt-claim/{seed}/{mesh.rollout_sequence + 1}"
        if mesh.rank == 0:
            shards = [(0, batch, None)] * replicas.host_count
    elif mesh.rank == 0:
        shard_size = spec.get("rollout_group_shard_size")
        if shard_size is None:
            bounds = [
                len(batch) * i // replicas.host_count
                for i in range(replicas.host_count + 1)
            ]
            indices = [
                range(start * group, end * group)
                for start, end in zip(bounds, bounds[1:])
            ]
        else:
            indices = episode_shards(
                len(batch) * group, replicas.host_count, shard_size
            )
        shards = []
        for assigned in indices:
            start = assigned[0] // group if assigned else 0
            end = assigned[-1] // group + 1 if assigned else start
            shards.append((start, batch[start:end], assigned))
    local = replicas.scatter_hosts(shards)
    with requests.Session() as client:
        client.trust_env = False
        mesh.all(torch.cuda.empty_cache)
        try:
            replicas.on_hosts(
                request, client, url, "/wake_up", params={"tags": "weights"}
            )
            started = perf_counter()
            options = (
                {"pipeline": True} if spec.get("rollout_pipeline_weight_sync") else {}
            )
            push_live_weights(replicas, model, client, url, seed, **options)
            sync_seconds = perf_counter() - started
            mesh.all(torch.cuda.empty_cache)
            replicas.on_hosts(
                request, client, url, "/wake_up", params={"tags": "kv_cache"}
            )

            def generate(check_cancelled):
                if local is None:
                    return None
                start, prompts, assigned = local
                local_indices = assigned
                if dynamic:
                    local_indices = []
                    assigned = claim_prompt_groups(
                        store,
                        counter,
                        len(prompts),
                        group,
                        local_indices,
                        shard_size=spec.get("rollout_group_shard_size"),
                    )
                items = concurrent_episodes(
                    controller,
                    prompts,
                    spec,
                    seed,
                    url,
                    first_group=start,
                    episode_indices=assigned,
                    check_cancelled=check_cancelled,
                )
                metrics = controller.replica_metrics[0]
                metrics.update(
                    weight_sync_seconds=sync_seconds,
                    first_group=local_indices[0] // group if local_indices else None,
                    node_rank=mesh.host_index,
                    replica_index=replicas.host_index,
                    tensor_parallel_size=width,
                )
                for item in items:
                    item.session = None
                    item.tools = {}
                    item.recent = []
                return local_indices, items, metrics

            result = replicas.gather_hosts(mesh.live_rollouts(generate))

            def assemble():
                if mesh.rank == 0:
                    controller.replica_metrics = [metrics for _, _, metrics in result]
                    return ordered_episodes(result, len(batch) * group)

            return mesh.all(assemble)
        finally:
            replicas.on_hosts(request, client, url, "/sleep", params={"level": 2})
            if dynamic and mesh.rank == 0:
                store.delete_key(counter)
