"""Compare a loopback inference server with the live BF16 Gemma text policy."""

import argparse
import json
import math
import random
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import requests
import torch

with redirect_stdout(sys.stderr):
    from genealogy_artifacts import posttrain_vllm_rollout as rollout
    from genealogy_artifacts.posttrain_weights import (
        TensorFiles,
        construct_sharded_model,
        layout,
        read_config,
        read_parameter,
    )


@torch.no_grad()
def reference(model, prefixes=None):
    training = model.training
    rows = []
    try:
        model.eval()
        if prefixes is None:
            prefixes = [
                [
                    (32 + 13 * i + 73 * index) % (model.config.vocab_size - 1)
                    for i in range(length)
                ]
                for index, length in enumerate((17, 89, 1027, 1283))
            ]
        for prompt in prefixes:
            inputs = torch.tensor([prompt], device=model.device)
            logits = model(inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
            rows.append((prompt, logits.float().log_softmax(-1).cpu()))
    finally:
        model.train(training)
    return rows


@torch.no_grad()
def batched_reference(model, prefixes):
    """Score one final position per prefix with one ZeRO parameter traversal."""
    from genealogy_artifacts.posttrain_rollouts import padded

    training = model.training
    try:
        model.eval()
        inputs, mask = padded(
            prefixes, model.config.pad_token_id or 0, model.device, left=True
        )
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        scores = (
            model(
                input_ids=inputs,
                attention_mask=mask,
                position_ids=positions,
                logits_to_keep=1,
                use_cache=False,
            )
            .logits[:, -1]
            .float()
            .log_softmax(-1)
            .cpu()
        )
        return list(zip(prefixes, scores.unbind(0), strict=True))
    finally:
        model.train(training)


def compare(
    client, url, rows, *, full_vocab=False, distributions=False, temperature=0.8
):
    checks = []
    for index, (prompt, reference_scores) in enumerate(rows):
        ids = reference_scores.topk(8).indices
        full = distributions or (full_vocab and index in (0, 2))
        options = (
            {"logprobs": -1}
            if full
            else {
                "logprobs": len(ids),
                "logprob_token_ids": ids.tolist(),
            }
        )
        reply = rollout.request(
            client,
            url,
            "/v1/completions",
            json=dict(
                model="live-policy",
                prompt=prompt,
                max_tokens=1,
                temperature=0,
                top_p=1.0,
                top_k=-1,
                add_special_tokens=False,
                return_token_ids=True,
                return_tokens_as_token_ids=True,
                **options,
            ),
        )
        (choice,) = reply["choices"]
        if choice["prompt_token_ids"] != prompt:
            raise ValueError("The serving engine changed the reference prompt")
        scores = choice["logprobs"]["top_logprobs"][0]
        actual = torch.tensor([scores[f"token_id:{i}"] for i in ids.tolist()])
        difference = actual - reference_scores[ids]
        row = dict(
            prefix=len(prompt),
            reference_argmax=ids[0].item(),
            actual_argmax=choice["token_ids"][0],
            max_logprob_error=difference.abs().max().item(),
        )
        if full:
            observed = torch.tensor(
                [scores[f"token_id:{i}"] for i in range(reference_scores.numel())]
            )
            if not torch.isfinite(observed).all():
                raise ValueError("Non-finite serving log probability")
            if distributions:
                if not torch.allclose(
                    observed.double().logsumexp(0),
                    torch.zeros((), dtype=torch.float64),
                    atol=1e-4,
                ):
                    raise ValueError("Serving log probabilities do not sum to one")
                row.update(probability_delta(reference_scores, observed, temperature))
            probabilities = reference_scores.exp()
            row.update(
                full_vocab=observed.numel(),
                kl_reference_to_served=(probabilities * (reference_scores - observed))
                .sum()
                .item(),
                total_variation=(
                    (probabilities - observed.exp()).abs().sum() / 2
                ).item(),
            )
        checks.append(row)
    matches = sum(r["actual_argmax"] == r["reference_argmax"] for r in checks)
    maximum = max(r["max_logprob_error"] for r in checks)
    result = dict(
        checked_prefixes=len(rows),
        matching_argmax=matches,
        max_top8_logprob_error=maximum,
        checks=checks,
    )
    if distributions:
        result["sampling_temperature"] = temperature
        result["max_sampling_tv"] = max(r["sampling_tv"] for r in checks)
        result["max_sampling_kl"] = max(r["sampling_kl"] for r in checks)
        return result
    if (
        not all(math.isfinite(r["max_logprob_error"]) for r in checks)
        or maximum > 0.2
        or matches < len(rows) - 1
    ):
        raise ValueError(f"Live policy reference failed: {json.dumps(result)}")
    return result


@contextmanager
def checked_weight_updates(prefix_file=None, *, check_synthetic=True):
    """Measure the sender and receiver inside each timed trainer update."""
    original_push, original_run = rollout.push_live_weights, rollout.concurrent_episodes
    rows = native_rows = None
    timings = {}

    def push(mesh, model, client, url, version, **options):
        nonlocal rows, native_rows
        started = perf_counter()
        if check_synthetic:
            rows = mesh.all(lambda: reference(model))
        if prefix_file is not None:

            def load_prefixes():
                ids = json.loads(prefix_file.read_text())
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(
                        not isinstance(row, list)
                        or not row
                        or any(
                            type(i) is not int or not 0 <= i < model.config.vocab_size
                            for i in row
                        )
                        for row in ids
                    )
                ):
                    raise ValueError("Expected lists of bound native prefix token IDs")
                return ids

            prefixes = mesh.root(load_prefixes)
            native_rows = mesh.all(lambda: batched_reference(model, prefixes))
        transfer_start = perf_counter()
        timings["trainer_reference_seconds"] = transfer_start - started
        original_push(mesh, model, client, url, version, **options)
        timings["live_weight_transfer_seconds"] = perf_counter() - transfer_start

    def run(controller, batch, spec, seed, url, **kwargs):
        result = {}
        started = perf_counter()
        with requests.Session() as client:
            client.trust_env = False
            if native_rows is not None:
                result["native_sampling_distributions"] = compare(
                    client,
                    url,
                    native_rows,
                    distributions=True,
                    temperature=spec["temperature"],
                )
            if check_synthetic:
                result.update(compare(client, url, rows))
        result["weight_version"] = str(seed)
        result["qualification_phase_seconds"] = {
            **timings,
            "served_reference_seconds": perf_counter() - started,
        }
        print(json.dumps({"event": "colocated_policy_reference", **result}), flush=True)
        items = original_run(controller, batch, spec, seed, url, **kwargs)
        controller.replica_metrics[0]["policy_reference"] = result
        return items

    with (
        patch.object(rollout, "push_live_weights", push),
        patch.object(rollout, "concurrent_episodes", run),
    ):
        yield


@torch.no_grad()
def released_model(checkpoint):
    from transformers import GenerationConfig
    from transformers.initialization import no_init_weights

    config = read_config(checkpoint)
    files = TensorFiles(checkpoint, config)
    config.transformers_weights = None
    with no_init_weights(), torch.device("cuda"):
        model = construct_sharded_model(config)
    model.tie_weights()
    for tensor, names in layout(model, files):
        tensor.copy_(read_parameter(files, names, tensor.shape, tensor.dtype))
    if (Path(checkpoint) / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(
            checkpoint, local_files_only=True
        )
    return model.eval()


def probability_delta(expected, actual, temperature=0.8):
    top = expected.topk(8).indices
    ref, served = (
        torch.log_softmax(x.double() / temperature, dim=-1) for x in (expected, actual)
    )
    p, q = ref.exp(), served.exp()
    return dict(
        argmax_match=actual.argmax().item() == top[0].item(),
        max_top8=(actual - expected)[top].abs().max().item(),
        tv=(actual.exp() - expected.exp()).abs().sum().item() / 2,
        sampling_tv=(p - q).abs().sum().item() / 2,
        independent_reference_disagreement=1 - p.dot(p).item(),
        independent_cross_backend_disagreement=1 - p.dot(q).item(),
        sampling_kl=(p * (ref - served)).sum().item(),
    )


@torch.inference_mode()
def fp32_controls(checkpoint, references, served):
    """Compare BF16 paths to FP32 arithmetic on the same released tensor values."""
    if served is not None and len(references) != len(served):
        raise ValueError("Expected serving scores for every reference prompt")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    model = released_model(checkpoint).float()
    checks = []
    for index, (prompt, scores) in enumerate(references):
        tokens = torch.tensor([prompt], device=model.device)
        logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        expected = logits.float().log_softmax(-1).cpu()
        row = dict(prefix=len(prompt), trainer_bf16=probability_delta(expected, scores))
        if served is not None:
            row["paged_bf16"] = probability_delta(expected, served[index])
        checks.append(row)
    return checks


@torch.inference_mode()
def native_controls(model, references):
    """Measure the variation from batching and KV reuse in the pinned trainer itself."""
    checks = {}
    for batch_size in (1, 2):
        for cached in (False, True):
            key = (
                f"batch_{batch_size}_{'cached_last_token' if cached else 'full_prompt'}"
            )
            rows = []
            for prompt, expected in references:
                tokens = torch.tensor([prompt], device=model.device).repeat(
                    batch_size, 1
                )
                torch.cuda.synchronize(model.device)
                started = perf_counter()
                if cached:
                    past = model(
                        tokens[:, :-1], use_cache=True, logits_to_keep=1
                    ).past_key_values
                    result = model(
                        tokens[:, -1:],
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    del past
                else:
                    result = model(tokens, use_cache=False, logits_to_keep=1)
                actual = result.logits[0, -1].float().log_softmax(-1).cpu()
                del result
                rows.append(
                    dict(
                        prefix=len(prompt),
                        **probability_delta(expected, actual),
                        seconds=perf_counter() - started,
                    )
                )
            checks[key] = rows
    return checks


def bound_native_tasks(bundle, source, workers, count):
    """Select repeatable training tasks after checking each worker and roster."""
    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import request_worker
    from genealogy_artifacts.recipe import checksum, identity

    if source["kind"] != "envscaler" or source["partition"] != "rl":
        raise ValueError("Expected the bound EnvScaler training partition")
    path = bundle / "tasks.json"
    tasks = json.loads(path.read_text())
    digest = checksum(path)
    agents = [dict(source, url=url, timeout=30) for url in workers]
    with requests.Session() as client:
        client.trust_env = False
        for agent in agents:
            info = request_worker(client, agent, "info")
            if (
                identity(info) != source["worker_sha256"]
                or info["bundle"]["tasks.json"] != digest
                or len(tasks) != source["num_samples"]
            ):
                raise ValueError(
                    "The training roster and worker must match the bound template"
                )
    selected = random.Random(7101).sample(range(len(tasks)), count)
    return [
        (index, Task(tasks[index]["task_id"], [], agent=agents[row % len(agents)]))
        for row, index in enumerate(selected)
    ]


@torch.inference_mode()
def native_references(checkpoint, bundle, template, worker):
    """Score four native prompts and their eight-token policy continuations."""
    import yaml
    from transformers import AutoTokenizer

    from genealogy_artifacts.posttrain_rollouts import initial_trajectory

    source = yaml.safe_load(template.read_text())["datasets"]["rl"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    selected = bound_native_tasks(bundle, source, [worker], 4)
    prompts = []
    with requests.Session() as client:
        client.trust_env = False
        for index, task in selected:
            with ExitStack() as lifetime:
                trajectory = initial_trajectory(
                    task, tokenizer, client, lifetime, 8102 + index
                )
                prompts.append(trajectory.tokens)
    model = released_model(checkpoint)
    reference_rows = []
    for prompt in prompts:
        tokens = torch.tensor([prompt], device=model.device)
        original = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        reference_rows.append((prompt, original.float().log_softmax(-1).cpu()))
        cached = model(tokens, use_cache=True, logits_to_keep=1)
        continuation = list(prompt)
        for _ in range(8):
            next_id = cached.logits[0, -1].argmax().reshape(1, 1)
            continuation.append(next_id.item())
            cached = model(
                next_id,
                past_key_values=cached.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        del cached
        tokens = torch.tensor([continuation], device=model.device)
        extended = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        reference_rows.append((continuation, extended.float().log_softmax(-1).cpu()))
    return reference_rows


def native_rollout(checkpoint, bundle, recipe_path, workers, seconds):
    """Run two groups through the same pipelined generation and native tools as GRPO."""
    import yaml
    from transformers import AutoTokenizer

    from genealogy_artifacts import posttrain_rollouts as episodes
    from genealogy_artifacts.posttrain_graph_decode import (
        GraphSampler,
        gemma_rollout_pointwise,
    )

    if seconds <= 0:
        raise ValueError("The native benchmark time limit must be positive")
    recipe = yaml.safe_load(recipe_path.read_text())
    source = recipe["datasets"]["rl"]
    (stage,) = recipe["stages"]
    if (
        stage["rollout_decode"] != "cuda_graph_pipelined"
        or stage["rollout_backend"] != "replicated_envscaler"
    ):
        raise ValueError(
            "The single-GPU rollout benchmark requires pipelined replicated EnvScaler"
        )
    selected = bound_native_tasks(bundle, source, workers, 2)
    group_size = stage["samples_per_prompt"]
    tasks = [task for _, task in selected for _ in range(group_size)]
    model = released_model(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sampler = GraphSampler.from_stage(episodes.eos_ids(model, tokenizer), stage)
    counts = Counter()
    lock = Lock()
    request = episodes.request_worker

    def counted(client, agent, method, **kwargs):
        response = request(client, agent, method, **kwargs)
        with lock:
            counts[method] += 1
        return response

    torch.manual_seed(7101)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()

    def check_deadline():
        if perf_counter() - start > seconds:
            raise TimeoutError("Native rollout benchmark exceeded its time limit")

    timings = {"environment_phase_seconds": 0.0}
    with (
        patch.object(episodes, "request_worker", counted),
        (
            gemma_rollout_pointwise(model)
            if stage.get("rollout_fused_pointwise")
            else nullcontext()
        ),
    ):
        items = episodes.rollout(
            model,
            tokenizer,
            tasks,
            stage,
            temperature=stage["temperature"],
            seed=7101,
            group_size=group_size,
            timings=timings,
            sampler=sampler,
            check_cancelled=check_deadline,
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    rewards = [row.reward for row in items]
    if (
        len(rewards) != len(tasks)
        or counts["reset"] != len(tasks)
        or counts["close"] != len(tasks)
    ):
        raise ValueError("The native episode count is incomplete")
    if not counts["step"] or not all(0 <= reward <= 1 for reward in rewards):
        raise ValueError("Expected native tool activity and valid rewards")
    actions = sum(sum(row.mask) for row in items)
    return dict(
        episodes=len(tasks),
        optimizer_updates=0,
        counts=dict(counts),
        actions=actions,
        rollout_seconds=elapsed,
        action_tokens_per_second=actions / elapsed,
        positive_episodes=sum(reward > 0 for reward in rewards),
        mixed_reward_groups=sum(
            len(set(rewards[i : i + group_size])) > 1
            for i in range(0, len(tasks), group_size)
        ),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        decoder_metrics=sampler.metrics,
        **timings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("reference")
    capture.add_argument("checkpoint", type=Path)
    capture.add_argument("out", type=Path)
    native = commands.add_parser("native-reference")
    native.add_argument("checkpoint", type=Path)
    native.add_argument("bundle", type=Path)
    native.add_argument("template", type=Path)
    native.add_argument("out", type=Path)
    native.add_argument(
        "--prefix-ids",
        type=Path,
        help="Private token IDs for live multi-replica distribution checks",
    )
    native.add_argument("--worker", default="http://127.0.0.1:18869")
    episodes = commands.add_parser("native-rollout")
    episodes.add_argument("checkpoint", type=Path)
    episodes.add_argument("bundle", type=Path)
    episodes.add_argument("recipe", type=Path)
    episodes.add_argument("--workers", nargs="+", required=True)
    episodes.add_argument("--seconds", type=int, default=255)
    controls = commands.add_parser("native-controls")
    controls.add_argument("checkpoint", type=Path)
    controls.add_argument("reference", type=Path)
    oracle = commands.add_parser("fp32-controls")
    oracle.add_argument("checkpoint", type=Path)
    oracle.add_argument("reference", type=Path)
    oracle.add_argument("--served-scores", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("--port", type=int, default=19887)
    args = parser.parse_args()
    if args.command == "reference":
        torch.save(reference(released_model(args.checkpoint)), args.out)
    elif args.command == "native-reference":
        rows = native_references(
            args.checkpoint, args.bundle, args.template, args.worker
        )
        torch.save(rows, args.out)
        if args.prefix_ids:
            args.prefix_ids.write_text(json.dumps([ids for ids, _ in rows]))
    elif args.command == "native-rollout":
        print(
            json.dumps(
                native_rollout(
                    args.checkpoint,
                    args.bundle,
                    args.recipe,
                    args.workers,
                    args.seconds,
                ),
                indent=2,
            )
        )
    elif args.command == "native-controls":
        rows = torch.load(args.reference, weights_only=True)
        print(
            json.dumps(native_controls(released_model(args.checkpoint), rows), indent=2)
        )
    elif args.command == "fp32-controls":
        rows = torch.load(args.reference, weights_only=True)
        served = (
            torch.load(args.served_scores, weights_only=True)
            if args.served_scores
            else None
        )
        print(json.dumps(fp32_controls(args.checkpoint, rows, served), indent=2))
    else:
        with requests.Session() as client:
            client.trust_env = False
            rows = torch.load(args.reference, weights_only=True)
            print(
                json.dumps(
                    compare(
                        client, f"http://127.0.0.1:{args.port}", rows, full_vocab=True
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
