"""Measure BF16 one-token graph replay at fixed work on released text weights."""

import argparse
import gc
import json
import statistics
import sys
from contextlib import nullcontext, redirect_stdout
from time import perf_counter

# The pinned Transformers build can print documentation diagnostics during
# import. Keep the machine-readable timing receipt's stdout channel clean.
with redirect_stdout(sys.stderr):
    import torch

    from genealogy_artifacts.posttrain_graph_decode import (
        DecodeGraph,
        GraphSampler,
        gemma_rollout_pointwise,
    )
    from genealogy_artifacts.posttrain_prefill import PromptPrefill
    from genealogy_artifacts.posttrain_weights import GEMMA_TEXT, read_config
    from scripts.qualify_gemma_served_policy import released_model


@torch.no_grad()
def compare_response_limits(model, *, batch, prompt, repeats):
    """Measure the native scheduler with fixed tokens and one context-limited row."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory, interleave_responses

    context = 2 * prompt
    if batch < 2 or prompt < 16 or context > model.config.max_position_embeddings:
        raise ValueError("Invalid mixed response length fixture")
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    lengths = [context - 3, *([prompt] * (batch - 1))]
    parents = [
        [32 + (13 * i + 73 * row) % 10000 for i in range(n - 1)]
        for row, n in enumerate(lengths)
    ]
    expected = {
        "0": ([7] * 3, True, 1),
        **{str(i): ([7] * 16, True, 1) for i in range(1, batch)},
    }
    measurements = {False: [], True: []}
    work = {}
    for repeat in range(repeats + 1):
        for shared in (False, True) if repeat % 2 == 0 else (True, False):
            sampler = GraphSampler(
                [2],
                pipeline_tools=True,
                rollout_context=context,
                bucket_prefill=True,
                synchronize_draws=lambda tokens: tokens.fill_(7),
            )
            sampler(model, tokenizer, parents, 1, 0)
            items = [
                Trajectory(Task(str(i), []), row + [51], [False] * (len(row) + 1))
                for i, row in enumerate(parents)
            ]
            before = sampler.metrics.copy()
            actions, waves = {}, []

            def generate(prompts, cap, sampler=sampler):
                waves.append((len(prompts), cap))
                return sampler(model, tokenizer, prompts, cap, 0)

            def advance(item, tokens, capped, turn):
                actions[item.task.key] = (tokens, capped, turn)
                return True

            torch.cuda.synchronize()
            start = perf_counter()
            with ThreadPoolExecutor(batch) as pool:
                interleave_responses(
                    items,
                    sampler,
                    generate,
                    advance,
                    pool,
                    None,
                    quantum=16,
                    width=batch,
                    context=context,
                    max_tokens=16,
                    slice_to_shortest=shared,
                )
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if actions != expected:
                raise ValueError("Response limits or terminal actions changed")
            if repeat:
                measurements[shared].append(elapsed)
            work[shared] = dict(
                waves=waves,
                prefill_padded=sampler.metrics["prefill_padded_tokens"]
                - before["prefill_padded_tokens"],
            )
            del sampler
    return dict(
        gpu=torch.cuda.get_device_name(),
        batch=batch,
        context=context,
        forced_action_tokens=3 + (batch - 1) * 16,
        variants={
            label: dict(
                **work[key],
                seconds=measurements[key],
                median_seconds=statistics.median(measurements[key]),
            )
            for key, label in ((False, "equal_limits"), (True, "shortest_limit"))
        },
    )


@torch.no_grad()
def compare_terminal_refill(model, *, batch, prompt, repeats):
    from types import SimpleNamespace

    if model.config.model_type not in GEMMA_TEXT or batch < 2 or prompt < 5:
        raise ValueError(
            "Terminal refill needs a Gemma model, at least two rows and five tokens"
        )
    context = prompt * 2
    if context > model.config.max_position_embeddings:
        raise ValueError("Terminal refill fixture exceeds the model context")
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    vocab = model.config.vocab_size - 32
    parents = [
        [32 + (i + 37 * row) % vocab for i in range(prompt)] for row in range(batch)
    ]
    clipped = [
        ([[(32 + i + 73 * n) % vocab for i in range(context - n)]], n) for n in (2, 3)
    ]
    returning = [row + [32, 37, 41, 39] for row in parents]
    measurements = {}
    times = {False: [], True: []}
    return_times = {False: [], True: []}
    reference = None
    for repeat in range(repeats + 1):
        for keep in (False, True) if repeat % 2 == 0 else (True, False):
            sampler = GraphSampler([2], rollout_context=context if keep else None)
            sampler(model, tokenizer, parents, 2, 0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            result = [sampler(model, tokenizer, rows, cap, 0) for rows, cap in clipped]
            torch.cuda.synchronize()
            before = sampler.metrics.copy()
            resumed = perf_counter()
            result.append(sampler(model, tokenizer, returning, 2, 0))
            torch.cuda.synchronize()
            end = perf_counter()
            if reference is None:
                reference = result
            if result != reference:
                raise ValueError(
                    "Gemma greedy actions or termination changed in the refill trace"
                )
            if repeat:
                times[keep].append(end - start)
                return_times[keep].append(end - resumed)
            measurements[keep] = dict(
                retain_batch=keep,
                returning_prefix_tokens_reused=sampler.metrics["prefix_tokens_reused"]
                - before["prefix_tokens_reused"],
                returning_padded_prefill_tokens=sampler.metrics["prefill_padded_tokens"]
                - before["prefill_padded_tokens"],
                terminal_singleton_cache_bypasses=sampler.metrics[
                    "terminal_singleton_cache_bypasses"
                ],
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            del sampler
    for keep in measurements:
        measurements[keep].update(
            median_seconds=statistics.median(times[keep]),
            returning_median_seconds=statistics.median(return_times[keep]),
        )
    return dict(
        gpu=torch.cuda.get_device_name(),
        model_type=model.config.model_type,
        batch=batch,
        prompt=prompt,
        context=context,
        repeats=repeats,
        identical_greedy_actions=True,
        measurements=list(measurements.values()),
    )


def compare_prefill(model, args):
    if args.batch < 2:
        raise ValueError("The prefill comparison needs a cached row and a fresh row")
    vocab = model.config.vocab_size - 32
    parent = tuple(32 + i % vocab for i in range(args.prompt))
    prompts = [
        parent + tuple(32 + (row * 7 + i) % vocab for i in range(args.tokens))
        for row in range(args.batch - 1)
    ]
    prompts.insert(args.batch // 2, tuple(reversed(parent[: max(1, args.prompt // 2)])))
    times = {False: [], True: []}
    measurements = {}
    reference = None
    for repeat in range(args.repeats + 1):
        for bucket in (True, False) if repeat % 2 else (False, True):
            history = PromptPrefill(batches=2, bucket_prefill=bucket)
            history(model, [parent], 0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            cache, logits = history(model, prompts, 0)
            torch.cuda.synchronize()
            if repeat:
                times[bucket].append(perf_counter() - start)
            peak = torch.cuda.max_memory_allocated() / 2**30
            observed = logits.float().cpu()
            if reference is None:
                reference = observed
            diff = observed - reference
            measurements[bucket] = {
                "bucket_prefill": bucket,
                "split_wave": history.split_wave,
                "prefix_tokens_reused": history.reused_tokens,
                "padded_prefill_tokens": history.padded_tokens,
                "peak_allocated_gib": peak,
                "relative_logit_l2": diff.norm().item()
                / max(reference.norm().item(), 1e-30),
                "matching_argmax_rows": int(
                    (observed.argmax(-1) == reference.argmax(-1)).sum()
                ),
            }
            del history, logits, cache
    for bucket, row in measurements.items():
        row["median_seconds"] = statistics.median(times[bucket])
    return {
        "gpu": torch.cuda.get_device_name(),
        "text_model": model.config.model_type,
        "precision": str(model.dtype),
        "batch": args.batch,
        "cached_prompt_tokens": args.prompt,
        "cached_suffix_tokens_per_row": args.tokens,
        "fresh_prompt_tokens": max(1, args.prompt // 2),
        "timed_repeats": args.repeats,
        "measurements": list(measurements.values()),
    }


@torch.no_grad()
def compare_native_groups(model, reference, repeats):
    """Time the same four native reset prompts and 32 fixed draws as paged serving."""
    from types import SimpleNamespace

    rows = torch.load(reference, weights_only=True)
    if len(rows) != 8 or any(
        extended[:-8] != prompt
        for (prompt, _), (extended, _) in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError(
            "Expected four native prompts and their eight-token continuations"
        )
    tokenizer = SimpleNamespace(pad_token_id=model.generation_config.pad_token_id)
    prompts = [ids for ids, _ in rows[::2] for _ in range(8)]
    reference_actions, measurements = [], {}
    for variant in ("native", "fused"):
        sampler = GraphSampler([], bucket_prefill=True)
        seconds, matches = [], []
        with gemma_rollout_pointwise(model) if variant == "fused" else nullcontext():
            for repetition in range(repeats + 1):
                # Keep the captured graph across trials. Recompute the reset prompts.
                sampler.history = PromptPrefill(bucket_prefill=True)
                torch.manual_seed(8102 + repetition)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                generated = sampler(model, tokenizer, prompts, 64, 0.8)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                if (
                    any(len(tokens) != 64 or not capped for tokens, capped in generated)
                    or len(generated) != 32
                ):
                    raise ValueError("Incomplete fixed-work native generation")
                if repetition:
                    seconds.append(elapsed)
                if variant == "native":
                    reference_actions.append(generated)
                else:
                    matches.append(
                        sum(
                            a == b
                            for a, b in zip(
                                reference_actions[repetition], generated, strict=True
                            )
                        )
                    )
        measurements[variant] = dict(
            seconds=seconds,
            generated_tokens_per_second=2048 / statistics.median(seconds),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        if matches:
            measurements[variant]["identical_draws_per_trial"] = matches
        del sampler
    return dict(
        gpu=torch.cuda.get_device_name(),
        prompts=4,
        draws_per_prompt=8,
        generated_tokens=2048,
        includes_prefill=True,
        optimizer_updates=0,
        variants=measurements,
    )


@torch.no_grad()
def run(args):
    if min(args.batch, args.prompt, args.tokens, args.repeats) < 1:
        raise ValueError(
            "Batch, prompt length, replay length and repeats must be positive"
        )
    config = read_config(args.checkpoint)
    text = config.get_text_config()
    gemma = text.model_type in GEMMA_TEXT
    if args.compare_pointwise and not gemma:
        raise ValueError(
            "The fused pointwise comparison requires a Gemma text checkpoint"
        )
    if not gemma and text.model_type != "apertus1p5_text":
        raise ValueError("The fixed-work decoder comparison supports Gemma and Apertus")
    end = args.prompt + args.tokens
    if not end <= args.capacity <= text.max_position_embeddings:
        raise ValueError(
            "Cache capacity must cover the trace and fit the model context"
        )
    model = released_model(args.checkpoint)

    if args.native_reference:
        return compare_native_groups(model, args.native_reference, args.repeats)
    if args.compare_response_limits:
        return compare_response_limits(
            model, batch=args.batch, prompt=args.prompt, repeats=args.repeats
        )
    if args.compare_terminal_refill:
        return compare_terminal_refill(
            model, batch=args.batch, prompt=args.prompt, repeats=args.repeats
        )
    if args.compare_prefill:
        return compare_prefill(model, args)
    device = model.device
    prompt = (
        torch.arange(args.prompt, device=device)[None, :] % (text.vocab_size - 32) + 32
    )
    past = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
    rows = torch.zeros(args.batch, device=device, dtype=torch.long)
    trace = (
        torch.arange(args.tokens * args.batch, device=device).reshape(
            args.tokens, args.batch
        )
        + args.prompt
        + 32
    ) % text.vocab_size
    reference = None
    results = []
    variants = [("grouped", False)]
    if args.compare_pointwise:
        variants.append(("grouped", True))
    elif gemma:
        variants.append(("split", False))
    for backend, fused in variants:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with gemma_rollout_pointwise(model) if fused else nullcontext():
            graph = DecodeGraph(
                model, past, args.batch, args.capacity, split_sliding=backend == "split"
            )
            graph.starts.zero_()
            times = []
            for repeat in range(args.repeats + 1):
                graph.cache.fill(past, rows, args.prompt)
                torch.cuda.synchronize()
                start = perf_counter()
                for i, tokens in enumerate(trace):
                    logits = graph.replay(tokens, args.prompt + i)
                torch.cuda.synchronize()
                if repeat:
                    times.append(perf_counter() - start)
            observed = logits.float().cpu()
            if reference is None:
                reference = observed
            difference = observed - reference
            seconds = statistics.median(times)
            results.append(
                {
                    "sliding_decode_backend": backend if gemma else None,
                    "global_decode_backend": "split" if gemma else "grouped",
                    "fused_pointwise": fused,
                    "median_seconds": seconds,
                    "decoded_tokens_per_second": args.batch * args.tokens / seconds,
                    "relative_l2_final_logits": difference.norm().item()
                    / max(reference.norm().item(), 1.0e-30),
                    "max_abs_final_logits": difference.abs().max().item(),
                    "matching_final_argmax_rows": (
                        reference.argmax(-1) == observed.argmax(-1)
                    )
                    .sum()
                    .item(),
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            )
            del graph, logits
    return {
        "gpu": torch.cuda.get_device_name(),
        "text_model": text.model_type,
        "text_parameters": sum(p.numel() for p in model.parameters()),
        "precision": "BF16",
        "batch": args.batch,
        "prompt_tokens": args.prompt,
        "forced_decode_tokens_per_row": args.tokens,
        "capacity": args.capacity,
        "timed_repeats": args.repeats,
        "measurements": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-prefill", action="store_true")
    comparison.add_argument("--compare-terminal-refill", action="store_true")
    comparison.add_argument("--compare-response-limits", action="store_true")
    comparison.add_argument("--compare-pointwise", action="store_true")
    comparison.add_argument(
        "--native-reference",
        help="Compare native and fused draws on four bound task prompts",
    )
    with redirect_stdout(sys.stderr):
        receipt = run(parser.parse_args())
    print(json.dumps(receipt, indent=2))
