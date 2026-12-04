"""Reproduce reduced-model Gemma GRPO scoring and refill measurements."""

import argparse
import json
import os
import random
import statistics
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

with redirect_stdout(sys.stderr):
    import torch

    from genealogy_artifacts import posttrain_updates as updates
    from genealogy_artifacts import posttrain_zero3 as zero
    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory


def layout(seed):
    rng = random.Random(seed)
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(32)]
    mixed = set(rng.sample(range(32), 20))
    trajectories = []
    for i, task in enumerate(tasks):
        center = rng.randrange(2048, 14000)
        for j in range(8):
            length = min(16384, max(128, round(rng.gauss(center, 2500))))
            actions = length // 4
            trajectories.append(
                Trajectory(
                    task,
                    range(length),
                    bytes(length - actions) + bytes([1]) * actions,
                    reward=int(i in mixed and j % 2 == 1),
                )
            )
    spec = dict(
        samples_per_prompt=8,
        micro_batch_size=4,
        agent_micro_batch_size=4,
        logprob_backend="packed",
        context=16384,
        score_pack_tokens=32768,
    )
    result = {}
    previous = None
    for backend in (
        "gathered_transformers",
        "replicated_envscaler",
        "tensor_parallel_envscaler",
    ):
        metrics, shards = zero.rl_plan(
            [("rl", task) for task in tasks],
            trajectories,
            dict(spec, rollout_backend=backend),
            4,
        )
        if previous is not None and previous != metrics:
            raise ValueError(
                "The scoring layouts disagree on the objective's token counts"
            )
        previous = metrics
        lengths = [
            [sum(len(t.tokens) for t, _ in pack) for pack in rank] for rank in shards
        ]
        rounds = max(map(len, lengths))
        result[backend] = dict(
            rounds=rounds,
            dummy_packs=rounds * 4 - sum(map(len, lengths)),
            sum_round_max_positions=sum(
                max(row[i] if i < len(row) else 0 for row in lengths)
                for i in range(rounds)
            ),
        )
    return dict(seed=seed, scored_positions=previous[3], layouts=result)


def head_check():
    torch.manual_seed(8102)
    measurements = []
    for count in (512, 1024):
        logits = torch.randn(
            count, 262144, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        targets = torch.randint(logits.shape[1], (count,), device="cuda")
        advantages = torch.linspace(-2, 2, count, device="cuda")
        variants = {
            "eager": updates._token_nll,
            "compiled": updates._compiled_token_nll,
        }
        times = {key: [] for key in variants}
        peaks = {key: [] for key in variants}
        errors = {}
        for repeat in range(9):
            for key in variants if repeat % 2 == 0 else reversed(variants):
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                values = variants[key](logits, targets, 0.8)
                (gradient,) = torch.autograd.grad(values, logits, advantages)
                end.record()
                end.synchronize()
                if repeat:
                    times[key].append(start.elapsed_time(end))
                    peaks[key].append(torch.cuda.max_memory_allocated() - before)
                elif key == "eager":
                    reference, baseline = values.detach(), gradient.detach()
                else:
                    errors = dict(
                        loss_max=(values - reference).abs().max().item(),
                        gradient_max=(gradient - baseline).abs().max().item(),
                    )
                    del reference, baseline
                del gradient, values
        measurements.append(
            dict(
                action_positions=count,
                parity=errors,
                variants={
                    key: dict(
                        median_ms=statistics.median(times[key]),
                        incremental_peak_mib=max(peaks[key]) / 2**20,
                    )
                    for key in variants
                },
            )
        )
    return measurements


def reduced_model():
    from transformers import AutoModelForCausalLM, Gemma4TextConfig

    torch.manual_seed(8102)
    config = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=256,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        sliding_window=512,
        layer_types=["sliding_attention", "full_attention"] * 2,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        final_logit_softcapping=30.0,
        max_position_embeddings=16384,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return (
        AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )


def model_check():
    import deepspeed
    import torch.distributed as dist

    if int(os.environ["WORLD_SIZE"]) != 1:
        raise ValueError(
            "The reduced-model timing comparison needs one local CUDA rank"
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    model = reduced_model()
    tokenizer = SimpleNamespace(pad_token_id=0)
    task = Task("scoring-fixture", [])
    rows = [
        Trajectory(
            task,
            torch.randint(3, model.config.vocab_size, (1024,)).tolist(),
            [bool(i % 2) for i in range(1024)],
            reward=reward,
        )
        for reward in (0, 1)
    ]
    spec = dict(
        kind="rl",
        logprob_backend="selected",
        compile_policy_loss=True,
        temperature=0.8,
        clip_ratio=0.2,
        samples_per_prompt=2,
        micro_batch_size=2,
        lr=1e-5,
        weight_decay=0.0,
        max_grad_norm=1.0,
        update_epochs=1,
    )
    weighted = list(zip(rows, (-1.0, 1.0), strict=True))
    compiled = updates._compiled_token_nll

    def score():
        model.zero_grad(set_to_none=True)
        objective, _ = updates.rl_objective(model, tokenizer, spec, weighted, None)
        (objective / 1024).backward()

    try:
        variants = {"eager": updates._token_nll, "compiled": compiled}
        timings = {key: [] for key in variants}
        peaks = {key: [] for key in variants}
        for iteration in range(8):
            for key in variants if iteration % 2 == 0 else reversed(variants):
                updates._compiled_token_nll = variants[key]
                model.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                score()
                end.record()
                end.synchronize()
                if iteration >= 2:
                    timings[key].append(start.elapsed_time(end))
                    peaks[key].append(torch.cuda.max_memory_allocated() - before)
        print(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    parameters=sum(p.numel() for p in model.parameters()),
                    transcript_positions=2048,
                    action_positions=1024,
                    repetitions=len(timings["eager"]),
                    forward_backward={
                        key: dict(
                            median_ms=statistics.median(times),
                            incremental_peak_mib=max(peaks[key]) / 2**20,
                        )
                        for key, times in timings.items()
                    },
                )
            ),
            flush=True,
        )
        updates._compiled_token_nll = compiled
        model.zero_grad(set_to_none=True)
        mesh = zero.Mesh()
        engine, _, _, _ = deepspeed.initialize(
            model=model, config=zero.engine_config(spec, 1)
        )
        shards, plan = zero.distribute_plan(
            mesh, lambda: zero.rl_plan([("rl", task)], rows, spec, 1), lambda: 0
        )
        result = zero.update(engine, mesh, tokenizer, spec, shards, plan)
        if result["policy_updates"] != 1 or not 0 < result["grad_norm"][0] < float(
            "inf"
        ):
            raise RuntimeError("Reduced ZeRO-3 optimizer check failed")
        print(json.dumps(dict(zero3=result)), flush=True)
    finally:
        updates._compiled_token_nll = compiled
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("head", "layout", "model", "refill"))
    args = parser.parse_args()
    if args.check == "head":
        print(json.dumps(head_check(), indent=2))
    elif args.check == "layout":
        print(json.dumps([layout(seed) for seed in (71, 97, 101, 131, 137)], indent=2))
    elif args.check == "model":
        model_check()
    else:
        from scripts.benchmark_rl_decode import compare_terminal_refill

        print(
            json.dumps(
                compare_terminal_refill(
                    reduced_model(), batch=8, prompt=512, repeats=5
                ),
                indent=2,
            )
        )
