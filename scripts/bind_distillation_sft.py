"""Write a native v2 SFT recipe from a reviewed cohort config and frozen components."""

import argparse
import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow.compute as pc
import yaml

from genealogy_artifacts.distillation_pools import inventory, proportional_targets
from genealogy_artifacts.frozen import frozen_batches
from genealogy_artifacts.posttrain_data import (
    frozen_manifest,
    source_indices,
    stage_batches,
)
from genealogy_artifacts.posttrain_recipe import (
    UniqueYaml,
    read_posttrain_recipe,
    source_schedule,
    validate_backend,
)
from genealogy_artifacts.recipe import checksum
from genealogy_artifacts.tokenization import IGNORE


def read_yaml(path):
    return yaml.load(path.read_text(), Loader=UniqueYaml)


def frozen_lengths(source, tokenizer, context, seen, origin):
    report = frozen_manifest(source)
    if report.get("distillation_origin") != origin:
        raise ValueError(f"Frozen source differs from its handoff or dataset: {origin}")
    if not report["tokenizer"] or any(
        Path(name).name != name or checksum(tokenizer / name) != digest
        for name, digest in report["tokenizer"].items()
    ):
        raise ValueError(
            f"Student tokenizer differs from frozen source {source['path']}"
        )
    lengths = []
    cols = ["input_ids", "labels", "supervised_tokens", "request_id"]
    for batch in frozen_batches(source["path"], report, cols):
        ids, labels, counts, request_ids = batch.columns
        for key in request_ids.to_pylist():
            if not key or key in seen:
                raise ValueError(
                    f"Missing or duplicate accepted request in stage: {key}"
                )
            seen.add(key)
        widths = pc.list_value_length(ids).to_numpy()
        if (widths < 2).any() or (widths > context).any():
            raise ValueError(f"Empty or over-context row in {source['path']}")
        if not np.array_equal(widths, pc.list_value_length(labels).to_numpy()):
            raise ValueError("Frozen input and label lengths differ")
        starts = np.cumsum(widths, dtype=np.int64) - widths
        y = labels.flatten().to_numpy()
        mask = y != IGNORE
        actual = np.add.reduceat(mask, starts, dtype=np.int64)
        if (
            mask[starts].any()
            or (actual == 0).any()
            or not np.array_equal(actual, counts.to_numpy())
            or not np.array_equal(y[mask], ids.flatten().to_numpy()[mask])
        ):
            raise ValueError("Invalid frozen supervised labels or counts")
        lengths.extend(zip(widths.tolist(), actual.tolist(), strict=True))
    return lengths


def exposure(rows, name, seed, quota, max_epochs):
    stream = source_indices(len(rows), seed, name)
    remaining = quota
    for draw in range(1, max_epochs * len(rows) + 1):
        _, supervised = rows[next(stream)]
        if remaining <= supervised:
            return draw, remaining if remaining < supervised else None
        remaining -= supervised
    raise ValueError(f"{name}: supervised-token gap {remaining}")


def bind_stage(stage, rows, draws, limits, sft, seed, checkpoint_every, milestone=None):
    total_draws = sum(draws.values())
    mix = {name: count / total_draws for name, count in draws.items()}
    order = source_schedule(mix, total_draws, seed)
    if Counter(order) != draws:
        raise ValueError("Source schedule differs from planned exposure counts")
    single_rows = {"mix": mix, "steps": total_draws, "batch_size": 1}
    widths, input_counts, target_counts = [], [], []
    count = tokens = supervised = 0
    remaining = draws.copy()
    for [(name, (size, labels))] in stage_batches(
        single_rows, rows, seed, schedule=order
    ):
        if size > sft["context"] or size > sft["batch_input_tokens"]:
            raise ValueError(
                "A frozen row exceeds the pack or global input token budget"
            )
        if tokens + size > sft["batch_input_tokens"] and count:
            widths.append(count)
            input_counts.append(tokens)
            target_counts.append(supervised)
            count = tokens = supervised = 0
        remaining[name] -= 1
        count += 1
        tokens += size
        supervised += limits.get(name, labels) if remaining[name] == 0 else labels
    widths.append(count)
    input_counts.append(tokens)
    target_counts.append(supervised)
    if sum(target_counts) != sum(stage["tokens"].values()):
        raise ValueError("Scheduled supervised exposure differs from the planned stage")
    steps = len(widths)
    warmup = math.ceil(steps * sft["warmup_fraction"])
    if not 0 < warmup < steps:
        raise ValueError("Stage is too short for both warmup and cooldown")
    native = {
        k: sft[k]
        for k in ("context", "lr", "schedule", "weight_decay", "max_grad_norm")
    }
    native.update(
        name=stage["name"],
        kind="sft",
        mix=mix,
        steps=steps,
        batch_sizes=widths,
        batch_size=max(widths),
        micro_batch_size=min(sft["micro_batch_size"] or max(widths), max(widths)),
        checkpoint_every=checkpoint_every,
        warmup_steps=warmup,
    )
    native.update(
        {
            k: sft[k]
            for k in (
                "packing",
                "overlap_comm",
                "coalesce_grad_reduction",
                "gradient_communication_dtype",
                "native_causal_fa4",
                "native_sink_fa4",
                "fill_idle_ranks",
                "compile_rotary",
                "optimizer_offload_ratio",
                "fused_pointwise",
                "grouped_expert_bias",
                "tensor_parallel",
                "pipeline_stage_ends",
                "pipeline_fused_host_adam",
                "pipeline_host_moment_dtype",
                "native_sink_fa4",
                "joined_qkv",
                "quack_routed_experts",
                "quack_hopper_tile",
                "pipeline_host_gib",
                "pipeline_reserve_gib",
                "pipeline_live_tokens",
                "fused_expert_activation",
                "fused_loss_chunk_multiplier",
                "persistent_parameter_elements",
                "sequence_parallel_size",
                "sequence_parallel_thresholds",
                "pack_target_tokens",
            )
            if k in sft
        }
    )
    if limits:
        native["final_draw_targets"] = limits
    if milestone is not None:
        threshold = math.ceil(sum(target_counts) * milestone)
        cumulative = 0
        for step, count in enumerate(target_counts, 1):
            cumulative += count
            if cumulative >= threshold:
                break
        if step >= steps:
            raise ValueError(
                "Intermediate checkpoint would coincide with the final step"
            )
        native["export_at"] = [step]
        print(
            f"{stage['name']} intermediate checkpoint at update {step}, "
            f"{cumulative} supervised"
        )
    return native, input_counts


def bound_stages(student, run_id, binding):
    run = student["runs"][run_id]
    ordered = run["stages"]
    selected = set(binding["stages"])
    indices = [i for i, stage in enumerate(ordered) if stage["name"] in selected]
    if not indices or len(indices) != len(selected):
        raise ValueError("Binding must identify stages of the selected curriculum")
    first, last = indices[0], indices[-1]
    if len(indices) != last - first + 1:
        raise ValueError("Binding must preserve contiguous curriculum stages")
    origin = run.get("parent", f"{student['model_id']}@{student['revision']}")
    if first:
        origin = f"{run_id}/{ordered[first - 1]['name']}"
    elif student.get("require_all_stages_frozen_before_start") and len(indices) != len(
        ordered
    ):
        raise ValueError("Every stage must be frozen before starting this student")
    if binding["initialization"] != origin:
        raise ValueError(f"Expected initialization {origin}")
    return first, ordered[first : last + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("run")
    parser.add_argument("binding", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    common = read_yaml(args.student.with_name("common.yaml"))
    student, binding = read_yaml(args.student), read_yaml(args.binding)
    first, selected = bound_stages(student, args.run, binding)
    sft = {**common["sft"], **student.get("sft", {})}
    interval = sft["checkpoint_every"]
    base = args.binding.resolve().parent
    model = {
        **common["model"],
        **student.get("model", {}),
        "checkpoint": str((base / binding["checkpoint"]).resolve()),
    }
    if "tokenizer" in binding:
        model["tokenizer"] = str((base / binding["tokenizer"]).resolve())
    tokenizer = Path(model.get("tokenizer", model["checkpoint"]))
    src = common["source"]
    digest = binding.get("handoff_sha256", src["review_handoff_sha256"])
    if "handoff" in binding:
        handoff = base / binding["handoff"]
    else:
        handoff = Path(__file__).resolve().parents[1] / src["review_handoff"]
    pools = inventory(common, handoff, digest)
    datasets, stages = {}, []
    for i, stage in enumerate(selected, start=first):
        name = stage["name"]
        parts = binding["stages"][name]
        if parts.keys() != stage["tokens"].keys():
            raise ValueError(f"{name}: frozen components differ from the recipe")
        rows, draws, limits, seen = {}, {}, {}, set()
        seed = common["seed"] + i
        for pool, target in stage["tokens"].items():
            teacher, capability = pool.split("/")
            members = parts[pool]
            if members.keys() != pools.get(pool, {}).keys():
                raise ValueError(f"{pool}: bind every verified dataset in the handoff")
            by_source, specs = {}, {}
            for domain in sorted(members):
                part = members[domain]
                key = f"{name}-{teacher}-{domain}"
                source = {
                    "kind": "frozen",
                    "path": str((base / part["path"]).resolve()),
                    "approved_recipe_sha256": part["approved_recipe_sha256"],
                    "manifest_sha256": part["manifest_sha256"],
                }
                origin = {"source": f"{teacher}/{domain}", "handoff_sha256": digest}
                by_source[key] = frozen_lengths(
                    source, tokenizer, common["sft"]["context"], seen, origin
                )
                specs[key] = {**source, "num_samples": len(by_source[key])}
            mass = {key: sum(n for _, n in sizes) for key, sizes in by_source.items()}
            cap = common["sft"]["max_epochs"][capability]
            try:
                quotas = proportional_targets(mass, target, cap)
            except ValueError as exc:
                raise ValueError(f"{name}/{pool}: {exc}") from exc
            for key, quota in quotas.items():
                if quota == 0:
                    continue
                rows[key] = by_source[key]
                datasets[key] = specs[key]
                draws[key], last = exposure(rows[key], key, seed, quota, cap)
                if last is not None:
                    limits[key] = last
                print(
                    f"{key}: {len(rows[key])} eligible rows, "
                    f"{mass[key]} unique supervised, "
                    f"{draws[key]} draws, {quota} supervised exposure"
                )
        milestone = (
            student.get("branch_export_fraction")
            if "parent" in student["runs"][args.run]
            else None
        )
        native, counts = bind_stage(
            stage, rows, draws, limits, sft, seed, interval, milestone
        )
        stages.append(native)
        print(
            f"{name}: {sum(native['batch_sizes'])} rows, "
            f"{sum(stage['tokens'].values())} supervised, "
            f"{sum(counts)} packed input, gap 0, "
            f"{len(counts)} updates, {native['warmup_steps']} warmup"
        )
    recipe = dict(
        version=common["posttrain_version"],
        model=model,
        seed=common["seed"] + first,
        datasets=datasets,
        stages=stages,
    )
    with NamedTemporaryFile(dir=args.output.parent, suffix=".yaml", mode="w+") as draft:
        yaml.safe_dump(recipe, draft, sort_keys=False)
        draft.flush()
        parsed = read_posttrain_recipe(draft.name)
        validate_backend(parsed, sft["backend"])
        # Link the verified bytes atomically. Preserve any existing output.
        args.output.hardlink_to(draft.name)
    print(f"Recipe SHA-256 {parsed.digest}, YAML SHA-256 {checksum(args.output)}")


if __name__ == "__main__":
    main()
