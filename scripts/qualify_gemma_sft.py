"""Bounded fixtures and verification for the Gemma ZeRO-3 trainer."""

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from genealogy_artifacts.posttrain_data import encode_sft, source_indices
from genealogy_artifacts.recipe import write_json


def fixture(args):
    """Construct an exact-length two-document pack on every rank in every update."""
    checkpoint = args.checkpoint.resolve()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    args.dir.mkdir(parents=True, exist_ok=False)
    world = args.ranks
    seed = 8102
    rows = [None] * (2 * world * len(args.packs))
    order = source_indices(len(rows), seed, "qualification")
    for step, pack in enumerate(args.packs):
        for example in range(2 * world):
            length = pack * 3 // 4 if example < world else pack - pack * 3 // 4
            key = f"qualification-{step}-{example}"
            row = {
                "id": key,
                "prompt": f"{key}. Copy the following text." + " stone" * (length // 2),
                "completion": "Maple",
            }
            ids, _ = encode_sft(tokenizer, row, enable_thinking=True)
            row["completion"] += " maple" * (length - len(ids))
            ids, labels = encode_sft(tokenizer, row, enable_thinking=True)
            if len(ids) != length or not any(label != -100 for label in labels):
                raise ValueError(
                    f"Could not render {length} tokens for {key}: got {len(ids)}"
                )
            rows[next(order)] = row
    with (args.dir / "sft.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    recipe = {
        "version": 2,
        "seed": seed,
        "model": {
            "checkpoint": str(checkpoint),
            "lora": None,
            "activation_checkpointing": True,
        },
        "datasets": {
            "qualification": {
                "kind": "sft_jsonl",
                "path": "sft.jsonl",
                "num_samples": len(rows),
            }
        },
        "stages": [
            {
                "name": "trained",
                "kind": "sft",
                "mix": {"qualification": 1},
                "context": max(args.packs),
                "batch_size": 2 * world,
                "micro_batch_size": 2,
                "steps": len(args.packs),
                "lr": 1e-5,
                "checkpoint_every": args.checkpoint_every,
                "evaluate_at": [1] if len(args.packs) > 1 else [],
                "export_at": args.export_at,
            }
        ],
    }
    if len(args.packs) > 1:
        evaluation = {
            "id": "qualification-evaluation",
            "prompt": "Which season follows spring?",
            "completion": "Summer.",
        }
        (args.dir / "evaluation.jsonl").write_text(json.dumps(evaluation) + "\n")
        recipe["datasets"]["evaluation"] = {
            "kind": "sft_jsonl",
            "path": "evaluation.jsonl",
            "num_samples": 1,
        }
        recipe["evaluations"] = {"evaluation": {"limit": 1, "context": 128}}
    (args.dir / "sft.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))


@torch.no_grad()
def probe_logits(model):
    # All vocabulary logits for every position, with distinct RoPE positions.
    device = next(model.parameters()).device
    ids = torch.tensor([[2, 815, 2949, 384, 6252, 11, 98, 1]], device=device)
    model.eval()
    return model(input_ids=ids, use_cache=False).logits.float().cpu()


def check_logits(actual, expected, *, exact_mode):
    delta = actual - expected
    rms = delta.square().mean().sqrt().item()
    print(
        json.dumps(
            {
                "comparison": exact_mode,
                "max_logit_error": delta.abs().max().item(),
                "rms_logit_error": rms,
                "positions": actual.shape[1],
            }
        ),
        flush=True,
    )
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.015)
    if rms > 0.025:
        raise ValueError(f"{exact_mode} logit RMS error {rms}")


def reference(args):
    from transformers import (
        Gemma4ForConditionalGeneration,
        Gemma4UnifiedForConditionalGeneration,
    )

    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    family = {
        "gemma4_unified": Gemma4UnifiedForConditionalGeneration,
        "gemma4": Gemma4ForConditionalGeneration,
    }.get(config.model_type, AutoModelForCausalLM)
    model = family.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("Independent HF reload lost the tied embedding")
    actual = probe_logits(model)
    if args.compare:
        check_logits(
            actual,
            torch.load(args.compare, weights_only=True),
            exact_mode="portable HF reload",
        )
    torch.save(actual, args.out)


def kernels(args):
    """Record CUDA forward and backward kernel names for each layer type."""
    from copy import deepcopy

    from genealogy_artifacts.attention import compiled_fa4, packed_block_mask
    from genealogy_artifacts.posttrain_updates import packed_attention_runtime

    device = torch.device("cuda", torch.cuda.current_device())
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    report = deepcopy(packed_attention_runtime(config, device))
    for choice in report["layers"].values():
        boundaries = (0, 173, 257)
        mask = packed_block_mask(
            boundaries, device, tuple(choice["block_size"]), window=choice["window"]
        )

        def tensor(heads):
            return (
                torch.randn(
                    1,
                    boundaries[-1],
                    heads,
                    choice["head_dim"],
                    device=device,
                    dtype=torch.bfloat16,
                )
                .transpose(1, 2)
                .requires_grad_()
            )

        q, k, v = (
            tensor(choice["query_heads"]),
            tensor(choice["kv_heads"]),
            tensor(choice["kv_heads"]),
        )
        fn = compiled_fa4(choice["backend"])

        def forward():
            return fn(
                q, k, v, mask, 1.0, choice["query_heads"] != choice["kv_heads"], False
            )

        grad = torch.randn_like(q)
        torch.autograd.grad(forward(), (q, k, v), grad)
        torch.cuda.synchronize()

        def measured(run):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as capture:
                result = run()
                torch.cuda.synchronize()
            names = sorted(
                {
                    e.name
                    for e in capture.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA
                }
            )
            if not names:
                raise RuntimeError("CUDA profiler returned no kernel events")
            return result, names

        output, choice["forward_kernels"] = measured(forward)
        _, choice["backward_kernels"] = measured(
            lambda: torch.autograd.grad(output, (q, k, v), grad)
        )
    write_json(args.out, report)


def metrics(args):
    """Recount the synthetic packs from the exact rows used by the trainer."""
    from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
    from genealogy_artifacts.posttrain_zero3 import sft_plan

    recipe = read_posttrain_recipe(args.recipe)
    tokenizer = AutoTokenizer.from_pretrained(
        recipe.model["checkpoint"], local_files_only=True
    )
    (stage,) = recipe.stages
    examples = {}
    for source in stage["mix"]:
        with open(recipe.datasets[source]["path"]) as stream:
            for line in stream:
                row = json.loads(line)
                tokens, labels = encode_sft(tokenizer, row, enable_thinking=True)
                examples[source, row["id"]] = SimpleNamespace(
                    tokens=tokens, labels=labels
                )
    report = json.loads(args.report.read_text())
    result = []
    for step in report["stages"][stage["name"]]["steps"]:
        memory = step["memory_by_rank"]
        batch = [(source, examples[source, key]) for source, key in step["sample_ids"]]
        (targets, _, info, inputs), ranks = sft_plan(batch, stage, len(memory))
        if any(
            len(rank) != 1
            or len(rank[0]) != 2
            or sum(len(row.tokens) for _, row in rank[0]) != info["max_pack_tokens"]
            for rank in ranks
        ):
            raise ValueError(
                f"Qualification update {step['step']} has an unexpected pack layout"
            )
        seconds = step["backward_seconds"] + step["optimizer_seconds"]
        if not (
            inputs == sum(s["input_tokens"] for s in step["sources"].values())
            and targets == sum(s["target_tokens"] for s in step["sources"].values())
            and inputs
            == len(memory) * info["max_pack_tokens"]
            == len(memory) * step["max_pack_tokens"]
            and math.isclose(inputs / seconds, step["input_tokens_per_second"])
            and math.isclose(targets / seconds, step["supervised_tokens_per_second"])
            and step["policy_updates"] == 1
            and step["grad_norm"] > 0
            and math.isfinite(step["loss"])
        ):
            raise ValueError(f"Inconsistent SFT metrics at step {step['step']}")
        result.append(
            {
                "step": step["step"],
                "pack_tokens": info["max_pack_tokens"],
                "max_example_tokens": max(len(row.tokens) for _, row in batch),
                "input_tokens": inputs,
                "supervised_tokens": targets,
                "train_seconds": seconds,
                "input_tokens_per_second": inputs / seconds,
                "supervised_tokens_per_second": targets / seconds,
                "wall_seconds_before_checkpoint": step[
                    "step_seconds_before_checkpoint"
                ],
                "peak_allocated_GiB": max(
                    m["peak_cuda_allocated_bytes"] for m in memory
                )
                / 2**30,
                "peak_reserved_GiB": max(m["peak_cuda_reserved_bytes"] for m in memory)
                / 2**30,
                "loss": step["loss"],
                "grad_norm": step["grad_norm"],
            }
        )
    if args.out:
        write_json(args.out, result)
    else:
        print(json.dumps(result, indent=2))


def rl_fixture(args):
    """Bind a one-update smoke to the full manifest and pinned worker identity."""
    recipe = yaml.safe_load(args.template.read_text())
    recipe["model"]["checkpoint"] = str(args.checkpoint.resolve())
    source = recipe["datasets"]["rl"]
    source.update(path=str(args.manifest.resolve()), url=args.worker)
    if args.max_turns is not None:
        if not 1 <= args.max_turns <= source["max_turns"]:
            raise ValueError(
                "Smoke turn limit must fit within the approved worker limit"
            )
        source["max_turns"] = args.max_turns
    recipe["datasets"] = {"rl": source}
    recipe.pop("evaluations", None)
    stage = recipe["stages"][0]
    stage.update(
        steps=1,
        batch_size=2,
        checkpoint_every=1,
        export_at=[],
        max_new_tokens=args.max_new_tokens,
    )
    if args.gather_weights:
        stage["rollout_backend"] = "gathered_transformers"
    args.out.write_text(yaml.safe_dump(recipe, sort_keys=False))


def rl_metrics(args):
    """Verify native tool execution, reward variance and the policy update."""
    report = json.loads((args.run / "report.json").read_text())
    (stage,) = report["stages"].values()
    (step,) = stage["steps"]
    source = step["sources"]["rl"]
    trace = [
        json.loads(line)
        for line in (args.run / "envscaler-steps.jsonl").read_text().splitlines()
    ]
    calls = Counter(
        event["tool"]
        for event in trace
        if event["executed"] and event["tool"] != "chat_with_user"
    )
    terminal = [
        event["native_reward"]
        for event in trace
        if event["terminal"] and event["executed"]
    ]
    if not (
        stage["kind"] == "rl"
        and calls
        and any(x > 0 for x in terminal)
        and source["mixed_reward_groups"] > 0
        and step["policy_updates"] == 1
        and len(step["grad_norm"]) == 1
        and math.isfinite(step["grad_norm"][0])
        and step["grad_norm"][0] > 0
    ):
        raise ValueError(
            f"EnvScaler smoke failed: calls={dict(calls)}, terminal={terminal}, "
            f"metrics={source}, norms={step['grad_norm']}"
        )
    summary = {
        "tool_calls": dict(calls),
        "native_terminal_rewards": terminal,
        "episodes": source["episodes"],
        "mixed_reward_groups": source["mixed_reward_groups"],
        "policy_updates": step["policy_updates"],
        "grad_norm": step["grad_norm"][0],
        "generated_tokens": source["generated_tokens"],
        "generated_tokens_per_second": step["generated_tokens_per_second"],
        "stop_reasons": step["stop_reasons"],
    }
    write_json(args.run / "qualification-rl.json", summary)
    print(json.dumps(summary, indent=2))


def train(args):
    """Inspect live weights before training and at export."""
    import deepspeed

    from genealogy_artifacts import posttrain, posttrain_rollouts
    from genealogy_artifacts import posttrain_zero3 as zero

    initialize, export, save = deepspeed.initialize, zero.export, zero.save_checkpoint
    rank = int(os.environ["RANK"])
    expected = torch.load(args.reference, weights_only=True)
    request = posttrain_rollouts.request_worker
    advance = posttrain_rollouts.stop_or_advance

    def traced_advance(
        trajectory, tokenizer, client, tokens, truncated, turn, context, stops
    ):
        done = advance(
            trajectory, tokenizer, client, tokens, truncated, turn, context, stops
        )
        if trajectory.task.agent:
            record = {
                "task": trajectory.task.key,
                "turn": turn,
                "generated_tokens": len(tokens),
                "hit_generation_cap": truncated,
                "episode_ended": done,
                "reward_at_end": trajectory.reward if done else None,
            }
            with (args.out / "envscaler-turns.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return done

    def traced_request(client, agent, method, **kwargs):
        response = request(client, agent, method, **kwargs)
        if method == "step":
            record = {
                "tool": kwargs["action"]["name"],
                "executed": "reward" in response,
                "terminal": response["done"],
                "native_reward": response.get("reward"),
            }
            with (args.out / "envscaler-steps.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return response

    def initialized(*a, **kw):
        result = initialize(*a, **kw)
        model = result[0].module
        if (
            model.get_input_embeddings().weight
            is not model.get_output_embeddings().weight
        ):
            raise ValueError("ZeRO-3 lost the tied embedding")
        actual = probe_logits(result[0])
        check_logits(actual, expected, exact_mode="sharded load vs upstream HF")
        return result

    def exporting(path, mesh, engine, *a, **kw):
        actual = probe_logits(engine)
        if torch.equal(actual, expected):
            raise ValueError(
                "Post-update probe logits are identical to the starting checkpoint"
            )
        if rank == 0:
            delta = actual - expected
            print(
                json.dumps(
                    {
                        "export": path.name,
                        "max_change_from_start": delta.abs().max().item(),
                        "rms_change_from_start": delta.square().mean().sqrt().item(),
                    }
                ),
                flush=True,
            )
        published = export(path, mesh, engine, *a, **kw)
        if rank == 0:
            torch.save(actual, args.out / (path.name + "-logits.pt"))
        return published

    class CommittedStep(Exception):
        pass

    def saved(path, mesh, engine, state, *a, **kw):
        value = save(path, mesh, engine, state, *a, **kw)
        if args.stop_at is not None and state["step"] == args.stop_at:
            raise CommittedStep()
        return value

    command = [
        "posttrain",
        str(args.recipe),
        "--backend",
        "zero3",
        "--out",
        str(args.out),
        "--device",
        "cuda",
        "--optimizer-placement",
        "cpu",
    ]
    if args.resume:
        command.append("--resume")
    with (
        patch.object(sys, "argv", command),
        patch.object(deepspeed, "initialize", initialized),
        patch.object(zero, "export", exporting),
        patch.object(zero, "save_checkpoint", saved),
        patch.object(posttrain_rollouts, "request_worker", traced_request),
        patch.object(posttrain_rollouts, "stop_or_advance", traced_advance),
    ):
        try:
            posttrain.main()
        except CommittedStep:
            if rank == 0:
                write_json(
                    args.out / "qualification-interruption.json",
                    {"committed_step": args.stop_at},
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("fixture")
    spec.add_argument("checkpoint", type=Path)
    spec.add_argument("dir", type=Path)
    spec.add_argument("--packs", nargs="+", type=int, required=True)
    spec.add_argument("--ranks", type=int, default=4)
    spec.add_argument("--checkpoint-every", type=int, default=1)
    spec.add_argument("--export-at", type=int, nargs="+", default=[])
    ref = commands.add_parser("reference")
    ref.add_argument("checkpoint", type=Path)
    ref.add_argument("out", type=Path)
    ref.add_argument("--compare", type=Path)
    events = commands.add_parser("kernels")
    events.add_argument("checkpoint", type=Path)
    events.add_argument("out", type=Path)
    counts = commands.add_parser("metrics")
    counts.add_argument("recipe", type=Path)
    counts.add_argument("report", type=Path)
    counts.add_argument("--out", type=Path)
    rewards = commands.add_parser("rl-metrics")
    rewards.add_argument("run", type=Path)
    rl = commands.add_parser("rl-fixture")
    rl.add_argument("template", type=Path)
    rl.add_argument("checkpoint", type=Path)
    rl.add_argument("manifest", type=Path)
    rl.add_argument("out", type=Path)
    rl.add_argument("--worker", default="http://127.0.0.1:18869")
    rl.add_argument("--max-new-tokens", type=int, default=192)
    rl.add_argument("--max-turns", type=int)
    rl.add_argument("--gather-weights", action="store_true")
    runner = commands.add_parser("train")
    runner.add_argument("recipe", type=Path)
    runner.add_argument("out", type=Path)
    runner.add_argument("--reference", type=Path, required=True)
    runner.add_argument("--resume", action="store_true")
    runner.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    {
        "fixture": fixture,
        "reference": reference,
        "metrics": metrics,
        "kernels": kernels,
        "train": train,
        "rl-fixture": rl_fixture,
        "rl-metrics": rl_metrics,
    }[args.command](args)


if __name__ == "__main__":
    main()
