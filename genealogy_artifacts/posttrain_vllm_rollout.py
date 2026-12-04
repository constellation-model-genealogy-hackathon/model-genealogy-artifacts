"""Colocated vLLM BF16 rollouts with live ZeRO-3 weight synchronization."""

import base64
import pickle
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from threading import BoundedSemaphore, Event
from time import perf_counter

import requests
import torch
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
    response = session.post(
        url + route, timeout=(10, 240), allow_redirects=False, **kwargs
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
def push_live_weights(mesh, model, client, url, version):
    """Keep the IPC allocation live through finish, recycling it after each ACK."""
    from deepspeed import zero

    chunks = list(live_weight_chunks(model, 256 << 20))
    capacity = max(sum(row[3] for row in chunk) for chunk in chunks)
    device = torch.device("cuda", torch.cuda.current_device())
    buf = mesh.all(lambda: torch.empty(capacity, dtype=torch.uint8, device=device))
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    handles = mesh.gather((uuid, reduce_tensor(buf)[1]))
    encoded = None
    if mesh.rank == 0:
        encoded = base64.b64encode(pickle.dumps(dict(handles))).decode("ascii")
    mesh.root(
        request,
        client,
        url,
        "/init_weight_transfer_engine",
        json={"init_info": {"packed": True}},
    )
    mesh.root(request, client, url, "/start_weight_update")
    for chunk in chunks:
        params = [tensor for _, tensor, _, _ in chunk if hasattr(tensor, "ds_id")]

        def stage(chunk=chunk, buf=buf):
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
                torch.cuda.synchronize(device)

        mesh.all(stage)
        info = {
            "names": [row[0] for row in chunk],
            "dtype_names": [str(row[1].dtype).removeprefix("torch.") for row in chunk],
            "shapes": [row[2] for row in chunk],
            "tensor_sizes": [row[3] for row in chunk],
            "ipc_handles_pickled": encoded,
        }
        mesh.root(request, client, url, "/update_weights", json={"update_info": info})
    mesh.root(
        request,
        client,
        url,
        "/finish_weight_update",
        json={"weight_version": str(version)},
    )
    mesh.root(request, client, url, "/shutdown_weight_transfer_engine")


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

    def post(self, *args, **kwargs):
        with self.slots:
            return self.session.post(*args, **kwargs)


def concurrent_episodes(controller, batch, spec, seed, url):
    from .posttrain_zero3 import task_on_replica

    model, tokenizer = controller.model, controller.tokenizer
    stops = eos_ids(model, tokenizer)
    parser = GemmaToolAction(tokenizer, native_feedback=True)
    group = spec["samples_per_prompt"]
    tasks = [
        task_on_replica(task, i)
        for i, (_, task) in enumerate(batch)
        for _ in range(group)
    ]
    cancelled = Event()
    native_slots = {
        endpoint: BoundedSemaphore(8)
        for endpoint in {task.agent["url"] for task in tasks}
    }

    def episode(pair):
        index, task = pair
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
                for turn in range(1, task.agent["max_turns"] + 1):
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
                    tokens, capped, computed = complete(
                        client,
                        url,
                        trajectory.tokens,
                        cap,
                        stops,
                        spec["temperature"],
                        draw_seed,
                    )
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
                        return trajectory, fresh if known else None
                raise RuntimeError(
                    "Native trajectory failed to terminate at its turn cap"
                )
        except BaseException:
            cancelled.set()
            raise

    started = perf_counter()
    sessions = min(
        len(tasks), spec["agent_rollout_batch_size"], spec["rollout_batch_size"]
    )
    with ThreadPoolExecutor(max_workers=sessions) as pool:
        results = list(pool.map(episode, enumerate(tasks)))
    metrics = dict(
        episodes=len(tasks),
        local_rollout_seconds=perf_counter() - started,
        concurrent_sessions=sessions,
        rollout_engine="vllm",
    )
    if all(fresh is not None for _, fresh in results):
        metrics["prefill_tokens_computed"] = sum(fresh for _, fresh in results)
    controller.replica_metrics = [metrics]
    return [trajectory for trajectory, _ in results]


def paged_rollout(controller, batch, spec, seed):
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
    with requests.Session() as client:
        client.trust_env = False
        # The separate inference process cannot reuse idle blocks owned by the
        # trainer's CUDA allocator after scoring the preceding update.
        mesh.all(torch.cuda.empty_cache)
        mesh.root(request, client, url, "/wake_up", params={"tags": "weights"})
        try:
            started = perf_counter()
            push_live_weights(mesh, model, client, url, seed)
            sync_seconds = perf_counter() - started
            mesh.all(torch.cuda.empty_cache)
            mesh.root(request, client, url, "/wake_up", params={"tags": "kv_cache"})
            # Only rank zero owns native sessions. Trajectories retain task
            # objects on that rank until the normal GRPO planner distributes them.
            items = mesh.all(
                lambda: concurrent_episodes(controller, batch, spec, seed, url)
                if mesh.rank == 0
                else None
            )
            if mesh.rank == 0:
                controller.replica_metrics[0]["weight_sync_seconds"] = sync_seconds
            return items
        finally:
            mesh.root(request, client, url, "/sleep", params={"level": 2})
