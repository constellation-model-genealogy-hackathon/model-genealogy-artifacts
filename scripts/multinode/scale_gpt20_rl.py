"""Copy a committed full-weight GPT-OSS ZeRO-3/CPU AdamW run to a larger DP world."""

import argparse
from collections import OrderedDict
from contextlib import redirect_stdout
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
from time import monotonic

import numpy as np
import torch

FIELDS = ("master", "exp_avg", "exp_avg_sq")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with path.open("w") as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def names(rank):
    return (
        f"zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
        f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
        f"rng-{rank}.pt",
    )


def read_native(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def shard_size(elements, world):
    return (elements + world - 1) // world


def offsets(groups, world):
    slots = {}
    sizes = []
    for i, group in enumerate(groups):
        pos = 0
        for name, shape in group.items():
            if name in slots:
                raise ValueError(f"Duplicate optimizer parameter {name}")
            n = math.prod(shape)
            width = shard_size(n, world)
            slots[name] = (i, pos, width, n)
            pos += width
        sizes.append(pos)
    return slots, sizes


def regroup(groups, world, threshold):
    result = []
    current = OrderedDict()
    count = 0
    for group in groups:
        for name, shape in group.items():
            current[name] = shape
            count += shard_size(math.prod(shape), world)
            if count >= threshold:
                result.append(current)
                current = OrderedDict()
                count = 0
    if current:
        result.append(current)
    return result


def tensors(optimizer):
    zero = optimizer["optimizer_state_dict"]
    adam = zero["optimizer_state_dict"]
    masters = zero["fp32_flat_groups"]
    states = adam["state"]
    groups = adam["param_groups"]
    if len(groups) != 1 or groups[0]["params"] != list(range(len(masters))):
        raise ValueError("Expected one full-weight AdamW parameter group")
    if states and set(states) != set(range(len(masters))):
        raise ValueError("Incomplete saved AdamW subgroups")
    if any(set(s) != {"step", "exp_avg", "exp_avg_sq"} for s in states.values()):
        raise ValueError("Unsupported optimizer state")
    columns = {"master": masters}
    if states:
        columns.update(
            {key: [states[g][key] for g in range(len(masters))] for key in FIELDS[1:]}
        )
    return columns


def logical_hashes(all_columns, layout):
    output = {}
    for name, (group, pos, width, n) in layout.items():
        result = {}
        for key in all_columns[0]:
            h = hashlib.sha256()
            for rank, columns in enumerate(all_columns):
                count = min(width, n - rank * width)
                if count > 0:
                    part = columns[key][group].narrow(0, pos, count)
                    h.update(memoryview(part.numpy()).cast("B"))
            result[key] = h.hexdigest()
        output[name] = result
    return output


def cuda_rng(seed):
    if not torch.cuda.is_available():
        raise ValueError(
            "Generate new CUDA rank streams on a host with a visible CUDA device"
        )
    return torch.Generator(device="cuda").manual_seed(seed).get_state()


def rng_for_new_rank(pointer_sha, rank, make_cuda_rng):
    seed = int.from_bytes(
        hashlib.sha256(f"{pointer_sha}/{rank}".encode()).digest()[:8], "big"
    )
    algorithm, keys, position, has_gauss, cached = np.random.RandomState(
        seed % 2**32
    ).get_state()
    return seed, {
        "python": random.Random(seed).getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.Generator().manual_seed(seed).get_state(),
        "cuda": make_cuda_rng(seed),
    }


def copy_immutable(source, dest):
    try:
        return os.link(source, dest)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        copied = shutil.copy2(source, dest)
        with Path(dest).open("rb") as file:
            os.fsync(file.fileno())
        return copied


def write_native(path, value):
    with path.open("wb") as out:
        torch.save(value, out)
        out.flush()
        os.fsync(out.fileno())


def convert(source, destination, source_sha, world, *, make_cuda_rng=cuda_rng):
    from genealogy_artifacts.posttrain_zero3 import export_fingerprint

    started = monotonic()
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if source in destination.parents or destination == source:
        raise ValueError("Use a separate destination outside the source run")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        (source / ".lock").open("a") as src_lock,
        (destination.parent / f".{destination.name}.convert.lock").open(
            "a"
        ) as dest_lock,
    ):
        for lock in (src_lock, dest_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(destination)
        pointer = source / "resume-zero3.json"
        if (
            not re.fullmatch("[a-f0-9]{64}", source_sha)
            or digest(pointer) != source_sha
        ):
            raise ValueError(
                "Source pointer differs from the authenticated pause receipt"
            )
        state = json.loads(pointer.read_bytes())
        contract = state["contract"]
        old_world = contract["world_size"]
        per_host = contract["ranks_per_host"]
        step = state["step"]
        if (
            state["stage"] != 0
            or not 0 <= step <= 16
            or contract.get("node_local_output") is not False
            or contract["optimizer_placement"] != "cpu"
            or world <= old_world
            or per_host < 1
            or old_world % per_host
            or world % per_host
            or not re.fullmatch("step-[0-9a-f]{32}", state["tag"])
        ):
            raise ValueError(
                "Expected a committed shared-output RL stage and more equally sized hosts"
            )
        marker = json.loads((source / ".zero3-run.json").read_bytes())
        if marker != {"recipe": contract["recipe"]}:
            raise ValueError("Source ownership differs from the native pointer")
        tag = state["tag"]
        old = source / "zero-shards" / tag
        expected = state["checkpoint_files"]
        if set(expected) != {n for rank in range(old_world) for n in names(rank)}:
            raise ValueError("Incomplete native model, optimizer or RNG inventory")
        for n, row in expected.items():
            path = old / n
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError(f"Corrupt source shard {n}")

        old_cuda_rng = torch.load(
            old / names(0)[2], map_location="cpu", weights_only=True
        )["cuda"]
        models = [read_native(old / names(r)[0]) for r in range(old_world)]
        optimizers = [read_native(old / names(r)[1]) for r in range(old_world)]
        model = models[0]
        cfg = model["ds_config"]
        zero_cfg = cfg["zero_optimization"]
        groups = model["param_shapes"]
        old_slots, old_sizes = offsets(groups, old_world)
        target_groups = regroup(groups, world, zero_cfg["sub_group_size"])
        target_slots, sizes = offsets(target_groups, world)
        original = [tensors(opt) for opt in optimizers]
        common_step = None
        has_moments = "exp_avg" in original[0]
        for rank, (md, opt, columns) in enumerate(
            zip(models, optimizers, original, strict=True)
        ):
            zero = opt["optimizer_state_dict"]
            adam = zero["optimizer_state_dict"]
            if (
                md["dp_world_size"] != old_world
                or md["global_steps"] != step
                or md["param_shapes"] != groups
                or md["global_samples"] != model["global_samples"]
                or md["shared_params"] != model["shared_params"]
                or md["ds_config"] != cfg
                or md["frozen_param_shapes"]
                or md["frozen_param_fragments"]
                or zero["zero_stage"] != 3
                or zero["partition_count"] != old_world
                or zero.get("ds_zero_partition_groups")
                or zero["dynamic_loss_scale"]
                or zero["overflow"]
                or cfg["zero_optimization"]["offload_optimizer"]["device"] != "cpu"
                or cfg.get("bf16", {}).get("enabled") is not True
                or set(columns) != set(original[0])
                or adam["param_groups"]
                != optimizers[0]["optimizer_state_dict"]["optimizer_state_dict"][
                    "param_groups"
                ]
            ):
                raise ValueError(
                    f"Unsupported or inconsistent native topology or optimizer metadata on rank {rank}"
                )
            if md["module"].keys() != model["module"].keys() or any(
                not torch.equal(value, model["module"][key])
                for key, value in md["module"].items()
            ):
                raise ValueError("Native model buffers differ across source ranks")
            for values in columns.values():
                if len(values) != len(old_sizes) or any(
                    t.dtype != torch.float32 or t.shape != (n,) or not t.is_contiguous()
                    for t, n in zip(values, old_sizes, strict=True)
                ):
                    raise ValueError("Unexpected native FP32 shard dtype or layout")
            for item in adam["state"].values():
                if int(item["step"]) != step:
                    raise ValueError("AdamW steps differ across source subgroups")
                common_step = item["step"]
        if step > 0 and not has_moments:
            raise ValueError("The checkpoint contains no Adam moments")
        before = logical_hashes(original, old_slots)
        stage_steps = list(state["report"]["stages"].values())
        if (
            len(stage_steps) != 1
            or len(stage_steps[0]["steps"]) != step
            or stage_steps[0]["kind"] != "rl"
        ):
            raise ValueError(
                "Native progress differs from the actual RL update history"
            )
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}-", dir=destination.parent
        ) as temp:
            root = Path(temp) / "run"
            out = root / "zero-shards" / tag
            out.mkdir(parents=True)
            new_cfg = dict(
                cfg,
                train_batch_size=cfg["train_micro_batch_size_per_gpu"]
                * cfg["gradient_accumulation_steps"]
                * world,
            )
            new_model = dict(
                model,
                dp_world_size=world,
                ds_config=new_cfg,
                param_shapes=target_groups,
            )
            old_zero = optimizers[0]["optimizer_state_dict"]
            old_adam = old_zero["optimizer_state_dict"]
            group = dict(
                old_adam["param_groups"][0], params=list(range(len(target_groups)))
            )
            receipts = {}
            seeds = {}
            for rank in range(world):
                values = {
                    key: [torch.zeros(n, dtype=torch.float32) for n in sizes]
                    for key in original[0]
                }
                for name, (g, pos, width, n) in target_slots.items():
                    src_g, src_pos, old_width, _ = old_slots[name]
                    first = rank * width
                    end = min(first + width, n)
                    while first < end:
                        old_rank, offset = divmod(first, old_width)
                        count = min(old_width - offset, end - first)
                        for key, value in values.items():
                            value[g].narrow(0, pos + first - rank * width, count).copy_(
                                original[old_rank][key][src_g].narrow(
                                    0, src_pos + offset, count
                                )
                            )
                        first += count
                moments = (
                    {
                        i: {
                            "step": common_step,
                            **{k: values[k][i] for k in FIELDS[1:]},
                        }
                        for i in range(len(target_groups))
                    }
                    if has_moments
                    else {}
                )
                new_adam = dict(old_adam, state=moments, param_groups=[group])
                new_zero = dict(
                    old_zero,
                    partition_count=world,
                    optimizer_state_dict=new_adam,
                    fp32_flat_groups=values["master"],
                )
                new_opt = dict(
                    optimizers[0], ds_config=new_cfg, optimizer_state_dict=new_zero
                )
                model_name, opt_name, rng_name = names(rank)
                write_native(out / model_name, new_model)
                write_native(out / opt_name, new_opt)
                if rank < old_world:
                    copy_immutable(old / rng_name, out / rng_name)
                else:
                    seed, rng = rng_for_new_rank(source_sha, rank, make_cuda_rng)
                    if (
                        rng["cuda"].dtype != old_cuda_rng.dtype
                        or rng["cuda"].shape != old_cuda_rng.shape
                    ):
                        raise ValueError(
                            "New CUDA generator format differs from the source runtime"
                        )
                    seeds[str(rank)] = seed
                    write_native(out / rng_name, rng)
                for n in names(rank):
                    receipts[n] = {
                        "bytes": (out / n).stat().st_size,
                        "sha256": digest(out / n),
                    }
                del new_opt, new_zero, new_adam, moments, values
            saved = [tensors(read_native(out / names(r)[1])) for r in range(world)]
            if before != logical_hashes(saved, target_slots):
                raise ValueError(
                    "Stored FP32 masters or first/second moments changed during repartition"
                )
            for relative, fp in state["report"].get("intermediate_exports", {}).items():
                sub = Path(relative)
                if (
                    sub.is_absolute()
                    or ".." in sub.parts
                    or sub.parts[0] != "intermediate-checkpoints"
                ):
                    raise ValueError("Invalid portable checkpoint relative path")
                if export_fingerprint(source / sub) != fp:
                    raise ValueError(
                        "Source portable fingerprint differs from the native pointer"
                    )
                shutil.copytree(source / sub, root / sub, copy_function=copy_immutable)
                if export_fingerprint(root / sub) != fp:
                    raise ValueError("Destination portable checkpoint differs")
            new_state = dict(
                state,
                contract=dict(contract, world_size=world),
                checkpoint_files=receipts,
            )
            save_json(root / ".zero3-run.json", marker)
            save_json(root / "resume-zero3.json", new_state)
            receipt = {
                "source_pointer_sha256": source_sha,
                "destination_pointer_sha256": digest(root / "resume-zero3.json"),
                "source_world": old_world,
                "destination_world": world,
                "step": step,
                "logical_parameters_verified": len(before),
                "logical_arrays_verified": sum(map(len, before.values())),
                "logical_hashes_sha256": hashlib.sha256(
                    json.dumps(before, sort_keys=True).encode()
                ).hexdigest(),
                "source_subgroups": len(groups),
                "destination_subgroups": len(target_groups),
                "stored_native_bytes": sum(r["bytes"] for r in receipts.values()),
                "new_rank_seeds": seeds,
                "seconds": monotonic() - started,
            }
            save_json(root / "world-change.json", receipt)
            for folder, _, _ in os.walk(root, topdown=False):
                sync_dir(folder)
            root.rename(destination)
            sync_dir(destination.parent)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--pointer-sha", required=True)
    p.add_argument("--world", required=True, type=int)
    p.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="The same pinned trainer source used to write the checkpoint",
    )
    a = p.parse_args()
    sys.path.insert(0, str(a.runtime.resolve()))
    with redirect_stdout(sys.stderr):
        from scripts.launch_envscaler import verify_release

        pointer = a.source / "resume-zero3.json"
        if digest(pointer) != a.pointer_sha:
            raise ValueError(
                "Source pointer differs from the authenticated pause receipt"
            )
        verify_release(json.loads(pointer.read_bytes())["contract"]["rl_release"])
        result = convert(a.source, a.destination, a.pointer_sha, a.world)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
