"""Single-node ZeRO-3 stage runner with a rank-zero rollout coordinator."""

import fcntl
import gc
import json
import os
import random
import re
import resource
import shutil
import subprocess
import uuid
from bisect import bisect_left
from collections import Counter, deque
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from .lora import base_identity
from .packing import best_fit_packs
from .posttrain import (
    aggregate,
    evaluate_cases,
    evaluation_changes,
    log_stage_quotas,
    sft_metrics,
)
from .posttrain_cache import (
    load_model_tokenizer,
    load_sources,
    open_cache,
    tokenizer_identity,
    tokenizer_path,
)
from .posttrain_data import (
    SFT_KINDS,
    Task,
    source_identity,
    stage_batches,
    validate_source_counts,
)
from .posttrain_harmony import HarmonyRollout
from .posttrain_hybrid import (
    CPU_RATIO,
    HybridCheckpoint,
    planned_layout,
    set_lr,
    sync_directory,
    sync_file,
    verify_layout,
)
from .posttrain_mfu import dense_bf16_peak, sft_flops, sft_work
from .posttrain_recipe import source_schedule, stage_draws
from .posttrain_rollouts import environment_contracts, eos_ids, rollout, sample
from .posttrain_updates import (
    group_advantages,
    packed_attention_runtime,
    prepare_fused_sft,
    rl_minibatches,
    rl_objective,
    rollout_statistics,
    schedule_lr,
    set_policy_scoring_mode,
    sft_attention,
    sft_loss_sum,
    sft_minibatches,
    sft_nll,
    slices,
    token_logps,
)
from .posttrain_weights import (
    TensorWriter,
    checkpoint_tensors,
    construct_sharded_model,
    load_sharded,
    read_config,
    save_sidecars,
)
from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import IGNORE


def engine_config(stage, world, placement="cpu"):
    overlap = stage.get("overlap_comm", False)
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "train_batch_size": world,
        "gradient_clipping": stage["max_grad_norm"],
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "fp32"},
        "communication_data_type": stage.get("gradient_communication_dtype", "fp32"),
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": stage["lr"], "weight_decay": stage["weight_decay"]},
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True,
                "ratio": (
                    stage.get("optimizer_offload_ratio", CPU_RATIO)
                    if placement == "hybrid"
                    else 1.0
                ),
            },
            "reduce_bucket_size": 25_000_000,
            "sub_group_size": 250_000_000,
            "stage3_prefetch_bucket_size": 50_000_000 if overlap else 0,
            "stage3_param_persistence_threshold": 100_000 if overlap else 0,
            "overlap_comm": overlap,
            "pipeline_loading_checkpoint": True,
        },
    }
    if placement == "gpu":
        del config["zero_optimization"]["offload_optimizer"]
    if budget := stage.get("persistent_parameter_elements"):
        config["zero_optimization"].update(
            stage3_param_persistence_threshold=budget,
            stage3_model_persistence_threshold=budget,
        )
    return config


class Mesh:
    def __init__(self):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        # The coordinator may spend time grading or writing a large artifact.
        self.control = dist.new_group(backend="gloo", timeout=timedelta(hours=2))

    def broadcast(self, value=None):
        if self.world == 1:
            return value
        data = [value]
        dist.broadcast_object_list(data, src=0, group=self.control)
        return data[0]

    def root(self, function, *args, **kwargs):
        if self.rank == 0:
            try:
                value = function(*args, **kwargs)
            except Exception as error:
                self.broadcast((type(error).__name__ + ": " + str(error), None))
                raise
            self.broadcast((None, value))
            return value
        error, value = self.broadcast()
        if error:
            raise RuntimeError(f"Rank zero failed: {error}")
        return value

    def scatter(self, rows):
        result = [None]
        dist.scatter_object_list(result, rows, src=0, group=self.control)
        return result[0]

    def all(self, function, *args):
        try:
            result = function(*args)
            error = None
        except Exception as exception:
            error = f"Rank {self.rank}: {type(exception).__name__}: {exception}"
        errors = [None] * self.world
        dist.all_gather_object(errors, error, group=self.control)
        if any(errors):
            raise RuntimeError("; ".join(item for item in errors if item))
        return result

    def gather(self, row):
        results = [None] * self.world if self.rank == 0 else None
        dist.gather_object(row, results, dst=0, group=self.control)
        return results


def rollout_weight_context(engine, mesh, stage):
    """Gather the live ZeRO weights once while HF generates an RL batch."""
    if stage.get("rollout_backend", "transformers") != "gathered_transformers":
        return nullcontext()
    from deepspeed.runtime.zero.stage3 import unwrap_model_for_generation

    def check_capacity():
        required = sum(
            p.ds_numel * p.element_size() for p in engine.module.parameters()
        )
        free, _ = torch.cuda.mem_get_info()
        if free < required:
            raise ValueError(
                f"Gathered rollout needs {required} additional weight bytes per GPU, "
                f"found {free}"
            )

    mesh.all(check_capacity)
    return unwrap_model_for_generation(engine)


class CollectiveRollouts:
    def __init__(self, mesh, model, tokenizer, template_date):
        self.mesh = mesh
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = (
            HarmonyRollout(template_date)
            if model.config.model_type == "gpt_oss"
            else None
        )

    def wave(self, prompts, cap, temperature, dummy):
        result = sample(
            self.model,
            self.tokenizer,
            prompts or [dummy],
            cap,
            temperature,
            synced_gpus=True,
            stops=list(
                dict.fromkeys(
                    [
                        *(self.adapter.stops if self.adapter else []),
                        *eos_ids(self.model, self.tokenizer),
                    ]
                )
            ),
        )
        return self.mesh.gather(result if prompts else [])

    def sample(self, model, tokenizer, prompts, cap, temperature):
        mesh = self.mesh
        mesh.broadcast((cap, temperature, prompts[0]))
        here = mesh.scatter([prompts[i :: mesh.world] for i in range(mesh.world)])
        result = self.wave(here, cap, temperature, prompts[0])
        return [result[i % mesh.world][i // mesh.world] for i in range(len(prompts))]

    def serve(self, run):
        self.model.eval()
        if self.mesh.rank == 0:
            try:
                value = run()
            except Exception as error:
                self.mesh.broadcast((None, None, str(error)))
                raise
            self.mesh.broadcast((None, value, None))
            return value
        while True:
            cap, value, dummy = self.mesh.broadcast()
            if cap is None:
                if dummy is not None:
                    raise RuntimeError(f"Rank zero rollout failed: {dummy}")
                return value
            if cap == "supervised":
                self.evaluate_supervised(None, value)
            else:
                self.wave(self.mesh.scatter(None), cap, value, dummy)

    def request_supervised(self, model, tokenizer, tasks, spec):
        self.mesh.broadcast(("supervised", spec, None))
        return self.evaluate_supervised(tasks, spec)

    def rollout(self, *args, **kwargs):
        return rollout(*args, **kwargs, sampler=self.sample, adapter=self.adapter)

    @torch.no_grad()
    def evaluate_supervised(self, tasks, spec):
        def plan():
            return sft_plan(
                [("evaluation", task) for task in tasks],
                {**spec, "micro_batch_size": spec["batch_size"]},
                self.mesh.world,
            )

        local, info = distribute_plan(self.mesh, plan, lambda: 0)
        tokens, _, _, _, iterations, dummy = info
        loss = torch.zeros((), dtype=torch.float64, device=self.model.device)
        with sft_attention(self.model):
            for i in range(iterations):
                rows = [row for _, row in local[i]] if i < len(local) else []
                nll = sft_nll(self.model, self.tokenizer, rows, dummy_token=dummy)
                loss += nll.double().sum()
        dist.all_reduce(loss)
        if self.mesh.rank == 0:
            return sft_metrics(tasks, loss.item(), tokens)

    def evaluate(self, recipe, sources, phase):
        if not recipe.evaluations:
            return {}
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                return self.serve(
                    partial(
                        evaluate_cases,
                        self.model,
                        self.tokenizer,
                        recipe,
                        sources,
                        phase,
                        rollout_fn=self.rollout,
                        sft_fn=self.request_supervised,
                    )
                )
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)


def sft_plan(batch, spec, world, *, window=None):
    counts = {}
    targets = 0
    for source, row in batch:
        if len(row.tokens) > spec["context"]:
            raise ValueError(
                f"SFT example {source}/{row.key} exceeds configured context"
            )
        count = int(np.count_nonzero(np.asarray(row.labels)[1:] != IGNORE))
        metrics = counts.setdefault(source, Counter())
        metrics.update(examples=1, input_tokens=len(row.tokens), target_tokens=count)
        targets += count
    width = spec["micro_batch_size"]
    if spec.get("packing") == "best_fit":
        lengths = [len(row.tokens) for _, row in batch]
        indices = best_fit_packs(
            lengths,
            spec.get("pack_target_tokens", spec["context"]),
            window=len(batch),
            max_examples=width,
        )
        packs = [[batch[j] for j in pack] for pack in indices]
        packs.sort(
            key=lambda p: sum(len(row.tokens) ** 2 for _, row in p), reverse=True
        )
        thresholds = spec.get("sequence_parallel_thresholds")
        local = (
            sequence_lanes(
                packs,
                thresholds,
                world,
                fill_idle_ranks=spec.get("fill_idle_ranks", False),
            )
            if thresholds
            else [packs[i::world] for i in range(world)]
        )
    else:
        ordered = sorted(batch, key=lambda pair: len(pair[1].tokens), reverse=True)
        local = [
            list(
                sft_minibatches(
                    ordered[i::world],
                    width,
                    spec["context"],
                    example=lambda pair: pair[1],
                )
            )
            for i in range(world)
        ]
    if not targets:
        raise ValueError("Supervised batch has no next-token labels")
    longest_pack = max(
        sum(len(row.tokens) for _, row in pack) for rank in local for pack in rank
    )
    lengths = [len(row.tokens) for _, row in batch]
    pairs = sum(n * (n + 1) // 2 for n in lengths)
    attention = {"causal_attention_pairs": pairs}
    if window:
        beyond = (n - window for n in lengths if n > window)
        attention["sliding_attention_pairs"] = pairs - sum(
            n * (n + 1) // 2 for n in beyond
        )
    return (
        targets,
        counts,
        {
            "max_pack_tokens": longest_pack,
            "microbatch_rounds": max(map(len, local)),
            **attention,
        },
        sum(item["input_tokens"] for item in counts.values()),
    ), local


def sequence_lanes(packs, thresholds, world, *, fill_idle_ranks=False):
    """Assign each pack to one contiguous power-of-two group of ranks."""
    lanes = [[] for _ in range(world)]
    by_size = {}
    for pack in packs:
        tokens = sum(len(row.tokens) for _, row in pack)
        size = 1 << bisect_left(thresholds, tokens)
        by_size.setdefault(size, deque()).append(pack)
    sizes = sorted(by_size, reverse=True)
    for index, size in enumerate(sizes):
        while by_size[size]:
            used = 0
            for width in sizes[index:] if fill_idle_ranks else (size,):
                queue = by_size[width]
                for _ in range(min(len(queue), (world - used) // width)):
                    # Fill a leftover subgroup with a shorter pack. Keep the
                    # expensive small packs paired in their own normal rounds.
                    pack = queue.popleft() if width == size else queue.pop()
                    for lane in lanes[used : used + width]:
                        lane.append(pack)
                    used += width
                if used == world:
                    break
            for lane in lanes[used:]:
                lane.append([])
    return lanes


def sequence_subgroups(world, rank):
    """Each rank creates subgroups in identical order and keeps its own."""
    groups = {1: None, world: dist.group.WORLD}
    size = 2
    while size < world:
        for start in range(0, world, size):
            ranks = list(range(start, start + size))
            group = dist.new_group(ranks)
            if rank in ranks:
                groups[size] = group
        size *= 2
    return groups


def rl_plan(batch, trajectories, spec, world):
    width = spec["samples_per_prompt"]
    tokens, counts = rollout_statistics(batch, trajectories, width)
    advantages = group_advantages([item.reward for item in trajectories], width)
    groups = list(slices(list(zip(trajectories, advantages, strict=True)), width))
    local = []
    for rank in range(world):
        effective = [
            (
                replace(
                    item, task=Task(item.task.key, [], agent=item.task.agent), tools={}
                ),
                advantage,
            )
            for group in groups[rank::world]
            for item, advantage in group
            if advantage
        ]
        local.append(rl_minibatches(effective, spec))
    reasons = Counter(item.stop_reason for item in trajectories if item.stop_reason)
    update_tokens = sum(
        len(item.tokens)
        for rows in local
        for minibatch in rows
        for item, _ in minibatch
    )
    return (tokens, counts, dict(reasons), update_tokens), local


def distribute_plan(mesh, planner, dummy, *, shared_pack=False):
    shards = None

    def describe():
        nonlocal shards
        metrics, shards = planner()
        return (*metrics, max(map(len, shards)), dummy())

    tokens, counts, reasons, update_tokens, iterations, dummy_token = mesh.root(
        describe
    )
    shard = (
        mesh.broadcast(shards[0] if mesh.rank == 0 else None)
        if shared_pack
        else mesh.scatter(shards)
    )
    return shard, (tokens, counts, reasons, update_tokens, iterations, dummy_token)


def dummy_logps(model, tokenizer, token, forward):
    return token_logps(
        model,
        [[token, token]],
        [[False, True]],
        tokenizer.pad_token_id,
        backend="selected",
        forward=forward,
    )


def tool_seconds(sampler):
    return sampler.adapter.tool_seconds if sampler.adapter else 0.0


def update(
    engine,
    mesh,
    tokenizer,
    stage,
    minibatches,
    info,
    *,
    sequence_group=None,
    sequence_groups=None,
):
    tokens, counts, reasons, update_tokens, iterations, dummy_token = info
    rl = stage["kind"] == "rl"
    model = engine.module
    losses, norms = [], []
    backward_seconds = optimizer_seconds = 0.0
    with (
        nullcontext()
        if rl or not iterations
        else sft_attention(
            model,
            fused_loss=True,
            fused_loss_chunk_multiplier=stage.get("fused_loss_chunk_multiplier", 1),
            **{
                key: True
                for key in ("native_causal_fa4", "native_sink_fa4", "compile_rotary")
                if stage.get(key)
            },
        )
    ):
        if iterations:
            if rl:
                set_policy_scoring_mode(model)
            else:
                model.train()
            old = [None] * len(minibatches)
            for _ in range(stage.get("update_epochs", 1)):
                loss = torch.zeros((), device=model.device)
                start = perf_counter()
                reduction = (
                    engine.coalesce_grad_reduction()
                    if stage.get("coalesce_grad_reduction")
                    else nullcontext()
                )
                with reduction:
                    for index in range(iterations):
                        engine.set_gradient_accumulation_boundary(
                            index == iterations - 1
                        )
                        if index >= len(minibatches):
                            objective = (
                                dummy_logps(model, tokenizer, dummy_token, engine).sum()
                                * 0
                                if rl
                                else sft_loss_sum(
                                    model,
                                    tokenizer,
                                    [],
                                    forward=engine,
                                    dummy_token=dummy_token,
                                )
                            )
                        elif rl:
                            objective, old[index] = rl_objective(
                                model,
                                tokenizer,
                                stage,
                                minibatches[index],
                                old[index],
                                forward=engine,
                            )
                        else:
                            rows = [row for _, row in minibatches[index]]
                            group = sequence_group
                            if sequence_groups is not None:
                                tokens_in_pack = sum(len(row.tokens) for row in rows)
                                size = 1 << bisect_left(
                                    stage["sequence_parallel_thresholds"],
                                    tokens_in_pack,
                                )
                                group = sequence_groups[size]
                            objective = sft_loss_sum(
                                model,
                                tokenizer,
                                rows,
                                forward=engine,
                                sequence_group=group,
                            )
                        engine.backward(
                            objective * (mesh.world / tokens), scale_wrt_gas=False
                        )
                        loss += objective.detach() / tokens
                torch.cuda.synchronize()
                backward_seconds += perf_counter() - start
                if stage.get("coalesce_grad_reduction"):
                    engine.set_gradient_accumulation_boundary(True)
                start = perf_counter()
                engine.step()
                torch.cuda.synchronize()
                optimizer_seconds += perf_counter() - start
                norm = float(engine.get_global_grad_norm())
                if not torch.isfinite(torch.tensor(norm)):
                    raise FloatingPointError("ZeRO-3 gradient norm is nonfinite")
                dist.all_reduce(loss)
                losses.append(loss.item())
                norms.append(norm)
    if not rl and (not losses or not np.isfinite(losses[0])):
        raise FloatingPointError(
            "ZeRO-3 SFT has zero supervised tokens or nonfinite NLL"
        )
    return {
        "loss": losses if rl else losses[0],
        "grad_norm": norms if rl else norms[0],
        "policy_updates": len(losses),
        "update_tokens": update_tokens * len(losses),
        "sources": counts,
        "stop_reasons": reasons if rl else {},
        **({} if rl else reasons),
        "backward_seconds": backward_seconds,
        "optimizer_seconds": optimizer_seconds,
    }


def rng_state():
    generator, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (generator, keys.tolist(), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(value):
    random.setstate(value["python"])
    generator, keys, position, has_gaussian, gaussian = value["numpy"]
    np.random.set_state(
        (generator, np.array(keys, dtype=np.uint32), position, has_gaussian, gaussian)
    )
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state(value["cuda"])


def publish(path, state):
    temporary = path / ".resume-zero3.tmp"
    write_json(temporary, state)
    sync_file(temporary)
    temporary.replace(path / "resume-zero3.json")
    sync_directory(path)


def seed_rank(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def checkpoint_paths(engine, folder, tag, rank):
    return [
        Path(engine._get_zero_ckpt_name(str(folder), tag)),
        Path(engine._get_ckpt_name(str(folder), tag)),
        folder / tag / f"rng-{rank}.pt",
    ]


def checkpoint_receipt(path, digest=None):
    return {"bytes": sync_file(path), "sha256": digest or checksum(path)}


def verify_checkpoint_file(path, receipt, *, verify_digest):
    if path.stat().st_size != receipt["bytes"] or (
        verify_digest and checksum(path) != receipt["sha256"]
    ):
        raise ValueError(f"Checkpoint file changed: {path.name}")


def save_checkpoint(
    path,
    mesh,
    engine,
    state,
    entry=None,
    *,
    hybrid=None,
    lr=None,
    publish_state=publish,
):
    start = perf_counter()
    previous = state.get("tag")
    tag = mesh.root(lambda: "step-" + uuid.uuid4().hex)
    folder = path / "zero-shards"
    saved = engine.save_checkpoint(str(folder), tag=tag, save_latest=False)

    def write_rank():
        if not saved:
            raise OSError(f"DeepSpeed did not save {tag}")
        files = checkpoint_paths(engine, folder, tag, mesh.rank)
        torch.save(rng_state(), files[-1])
        receipts = {file.name: checkpoint_receipt(file) for file in files}
        if hybrid:
            digest = hybrid.save(folder / tag, state["step"], lr)
            payload = folder / tag / f"hybrid-{mesh.rank}.bin"
            metadata = payload.with_suffix(".json")
            receipts[metadata.name] = checkpoint_receipt(metadata)
            receipts[payload.name] = checkpoint_receipt(payload, digest)
        return receipts

    files = mesh.all(write_rank)
    checkpoint_files = mesh.gather(files)
    peaks = mesh.gather(memory_metrics())
    state["tag"] = tag
    if entry is not None:
        entry["checkpoint_seconds"] = perf_counter() - start
        if mesh.rank == 0:
            entry["checkpoint_memory_by_rank"] = peaks

    def commit():
        state["checkpoint_files"] = {
            name: receipt for rank in checkpoint_files for name, receipt in rank.items()
        }
        sync_directory(folder / tag)
        sync_directory(folder)
        publish_state(path, state)

    mesh.root(commit)
    if previous:
        mesh.root(shutil.rmtree, folder / previous)
    if mesh.rank == 0:
        print(
            json.dumps(
                {
                    "event": "checkpoint_committed",
                    "tag": tag,
                    "step": state["step"],
                    "save_seconds": perf_counter() - start,
                }
            ),
            flush=True,
        )


def export_fingerprint(path):
    contents = base_identity(path)
    contents.pop("export-provenance.json", None)
    return identity(contents)


def committed_export(path, stage_report, provenance):
    if not path.exists():
        return None
    metadata = read_json(path / "export-provenance.json")
    fingerprint = metadata.pop("fingerprint")
    if metadata != provenance or read_json(path / "report.json") != stage_report:
        raise ValueError(f"Existing export does not belong to this step: {path}")
    if export_fingerprint(path) != fingerprint:
        raise ValueError(f"Stage export content differs from its manifest: {path}")
    return fingerprint


def export(path, mesh, engine, tokenizer, stage_report, provenance):
    import deepspeed

    model = engine.module
    entries = list(checkpoint_tensors(model))

    with ExitStack() as stack:
        staging = mesh.root(stack.enter_context, new_directory(path))
        writer = TensorWriter(staging, len(entries))
        for tensor, aliases in entries:
            if isinstance(tensor, torch.nn.Parameter):
                with deepspeed.zero.GatheredParameters(tensor):
                    value = tensor.detach().cpu() if mesh.rank == 0 else None
            else:
                value = tensor.detach().cpu() if mesh.rank == 0 else None
            # A failed write must reach every rank before the next parameter gather.
            mesh.root(writer.add, aliases[0], value)
            del value

        def commit():
            writer.finish()
            save_sidecars(staging, model.config, tokenizer, model.generation_config)
            write_json(staging / "report.json", stage_report)
            fingerprint = export_fingerprint(staging)
            write_json(
                staging / "export-provenance.json",
                {**provenance, "fingerprint": fingerprint},
            )
            for directory, _, files in os.walk(staging, topdown=False):
                for filename in files:
                    sync_file(Path(directory) / filename)
                sync_directory(directory)
            stack.close()
            return fingerprint

        return mesh.root(commit)


def run_contract(recipe, world, recorded_workers=None):
    validate_source_counts(recipe.datasets)
    workers = environment_contracts(recipe.datasets, recorded_workers)
    packages = {
        item.metadata["Name"].lower(): item.version for item in metadata.distributions()
    }
    files = Path(__file__).parent
    return {
        "recipe": recipe.digest,
        "world_size": world,
        "base": base_identity(recipe.model["checkpoint"]),
        "datasets": {
            name: source_identity(source) for name, source in recipe.datasets.items()
        },
        "environment_workers": workers,
        "runtime": packages,
        "implementation": {
            file.name: checksum(file)
            for file in sorted(
                [
                    *files.glob("posttrain*.py"),
                    files / "attention.py",
                    files / "packing.py",
                    files / "fused_loss.py",
                ]
            )
        },
    }


def memory_metrics():
    result = {
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }
    for folder in memory_cgroups():
        file = folder / "memory.peak"
        if file.is_file():
            result["cgroup_peak_bytes"] = int(file.read_text())
            break
    return result


def memory_cgroups(
    membership_path=Path("/proc/self/cgroup"),
    mountinfo_path=Path("/proc/self/mountinfo"),
):
    # Resolve the mount root as well as the process path (containers may have
    # a delegated cgroup subtree mounted as their filesystem root).
    memberships = [
        line.split(":", 2) for line in membership_path.read_text().splitlines()
    ]
    for line in mountinfo_path.read_text().splitlines():
        left, right = line.split(" - ", 1)
        filesystem, _, options = right.split()[:3]
        if filesystem != "cgroup2" and (
            filesystem != "cgroup" or "memory" not in options.split(",")
        ):
            continue
        member = next(
            (
                path
                for _, controllers, path in memberships
                if (filesystem == "cgroup2" and controllers == "")
                or (filesystem == "cgroup" and "memory" in controllers.split(","))
            ),
            None,
        )
        if member is None:
            continue
        root, mount = (
            Path(re.sub(r"\\([0-7]{3})", lambda value: chr(int(value[1], 8)), item))
            for item in left.split()[3:5]
        )
        membership = Path(member)
        relative = membership.relative_to(
            root if membership.is_relative_to(root) else "/"
        )
        leaf = mount / relative
        yield leaf
        for parent in leaf.parents:
            if parent.is_relative_to(mount):
                yield parent


def host_resources(path):
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable"):
            values[key] = int(value.split()[0]) * 1024
    limits = []
    for folder in memory_cgroups():
        for limit_name, current_name, inactive_name in (
            ("memory.max", "memory.current", "inactive_file"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
        ):
            limit_file = folder / limit_name
            if (
                not limit_file.is_file()
                or (value := limit_file.read_text().strip()) == "max"
            ):
                continue
            limit, used = int(value), int((folder / current_name).read_text())
            stat = folder / "memory.stat"
            inactive = 0
            if stat.is_file():
                inactive = int(
                    dict(line.split() for line in stat.read_text().splitlines()).get(
                        inactive_name, 0
                    )
                )
            # Checkpoint/cache I/O can leave reclaimable pages charged to this cgroup.
            limits.append((limit, min(limit, max(0, limit - used + inactive))))
    available = min([values["MemAvailable"], *(headroom for _, headroom in limits)])
    return {
        "scratch_available_bytes": shutil.disk_usage(path).free,
        "memory_total_bytes": values["MemTotal"],
        "memory_available_bytes": values["MemAvailable"],
        "cgroup_memory_limit": min((limit for limit, _ in limits), default=None),
        "usable_host_headroom_bytes": available,
    }


def device_resources():
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "uuid": str(properties.uuid),
        "name": properties.name,
        "free_bytes": free,
        "total_bytes": total,
    }


def gpu_topology(devices):
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=20,
    )
    names = {
        uuid.removeprefix("GPU-"): "GPU" + index
        for index, uuid in (line.strip().split(", ") for line in listing.splitlines())
    }
    topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=20)
    topo = re.sub(r"\x1b\[[0-9;]*m", "", topo)
    indices = [names[device["uuid"]] for device in devices]
    header, *lines = [line.split() for line in topo.splitlines() if line.split()]
    rows = {row[0]: row[1:] for row in lines if row[0] in indices}
    return {
        source: {target: rows[source][header.index(target)] for target in indices}
        for source in indices
    }


def gpu_transient_bytes(model, world, bucket_elements):
    largest = max(param.numel() for param in model.parameters())
    module_gather = max(
        sum(
            ((param.numel() + world - 1) // world) * world
            for param in module.parameters(recurse=False)
        )
        for module in model.modules()
    )
    # A large gradient retains its BF16 tensor alongside the FP32 cast.
    # An unaligned reduce-scatter may require a further FP32 padded copy.
    large_gradient = max(
        6 * size + (4 * ((size + world - 1) // world) * world if size % world else 0)
        for size in (param.numel() for param in model.parameters())
    )
    # Coalesced all-gather holds the BF16 flat buffer and reconstructed tensors.
    # Small gradients have a persistent FP32 bucket and can be coalesced again.
    gpu_transient = 4 * (module_gather + bucket_elements) + max(
        large_gradient, 8 * bucket_elements
    )
    return largest, gpu_transient


def preflight(
    source,
    config,
    path,
    mesh,
    *,
    needs_restore,
    committed_bytes,
    extra_exports=0,
    stage_weights_only=False,
    sequence_stage=None,
):
    zero = config["zero_optimization"]
    ratio = zero.get("offload_optimizer", {}).get("ratio", 0.0)

    def inspect_layout():
        with torch.device("meta"):
            model = construct_sharded_model(read_config(source))
        layout = planned_layout(model, mesh.world, zero["sub_group_size"], ratio)
        largest, transient = gpu_transient_bytes(
            model, mesh.world, zero["reduce_bucket_size"]
        )
        if zero["overlap_comm"]:
            # Allow a whole prefetched parameter and live gradient buffers.
            transient += 4 * max(largest, zero["stage3_prefetch_bucket_size"])
            transient += 8 * zero["reduce_bucket_size"]
        # ZeRO keeps a complete BF16 copy on each rank in addition to its shard.
        # Match its traversal and both element limits, including tied parameters.
        retained = 0
        budget = zero.get("stage3_model_persistence_threshold", 0)
        if budget:
            for param in model.parameters():
                n = param.numel()
                if (
                    n <= zero["stage3_param_persistence_threshold"]
                    and retained + n <= budget
                ):
                    retained += n
            transient += 2 * retained
        host_activations = 0
        if (
            sequence_stage
            and model.config.model_type == "llama"
            and sequence_stage.get("pack_target_tokens", sequence_stage["context"])
            < sequence_stage["context"]
        ):
            tokens = -(-sequence_stage["context"] // mesh.world) * mesh.world
            host_activations = (
                4
                * tokens
                * model.config.intermediate_size
                * model.config.num_hidden_layers
            )
        return layout, largest, transient, host_activations

    layout, largest, gpu_transient, host_activations = mesh.root(inspect_layout)
    devices = mesh.gather(mesh.all(device_resources))

    def check():
        host = host_resources(path)
        cpu = sum(group["elements"] for group in layout if group["placement"] == "cpu")
        gpu = sum(group["elements"] for group in layout if group["placement"] == "gpu")
        if 0 < ratio < 1 and (not cpu or not gpu):
            raise ValueError("Hybrid requires both CPU and GPU optimizer subgroups")
        total = cpu + gpu
        host_bytes = mesh.world * (4 * total + 16 * cpu)
        gpu_bytes = 2 * total + 16 * gpu
        checkpoint_bytes = mesh.world * 12 * total
        # New checkpoint coexists with the committed one. Include the portable export
        # and room for serial native restore and CPU-side tensor/gather buffers.
        scratch = (
            0
            if stage_weights_only
            else max(checkpoint_bytes, 2 * checkpoint_bytes - committed_bytes)
        ) + (1 + extra_exports) * mesh.world * 2 * total
        host_peak = host_bytes + max(
            2 * largest, 12 * total if needs_restore else 0, host_activations
        )
        gpu_floor = gpu_bytes + gpu_transient
        large = total * mesh.world >= 100_000_000_000
        topology = gpu_topology(devices)
        if len(topology) != mesh.world:
            raise ValueError("ZeRO-3 ranks must use distinct GPUs")
        if large and not committed_bytes and not stage_weights_only:
            scratch = max(scratch, 4_000_000_000_000)
        report = {
            **host,
            "devices": devices,
            "gpu_topology": topology,
            "subgroups": len(layout),
            "layout_sha256": identity(layout),
            "gpu_optimizer_fraction": gpu / total,
            "host_state_bytes": host_bytes,
            "host_activation_bytes": host_activations,
            "gpu_state_bytes_per_rank": gpu_bytes,
            "gpu_collective_bytes_per_rank": gpu_transient,
            "host_bytes_required": host_peak,
            "gpu_bytes_required_per_rank": gpu_floor,
            "scratch_bytes_required": scratch,
        }
        print(
            json.dumps(
                {"event": "zero3_preflight", "checkpoint": str(source), **report}
            ),
            flush=True,
        )
        if (
            large
            and 0 < ratio < 1
            and (
                mesh.world != 8
                or not all("B200" in item["name"] for item in devices)
                or any(
                    not link.startswith("NV")
                    for a, row in topology.items()
                    for b, link in row.items()
                    if a != b
                )
            )
        ):
            raise ValueError(
                "120B hybrid requires eight B200s with all-pairs NVLink connectivity"
            )
        if host["usable_host_headroom_bytes"] < host_peak:
            raise ValueError("Insufficient host or cgroup memory headroom for ZeRO-3")
        if min(item["free_bytes"] for item in devices) < gpu_floor:
            raise ValueError(
                "Insufficient free VRAM for estimated ZeRO-3 state and gathers"
            )
        if host["scratch_available_bytes"] < scratch:
            raise ValueError(
                "Insufficient free scratch for ZeRO-3 checkpoints and stage export"
            )
        return report

    return layout, mesh.root(check)


def clear_uncommitted(path, state, recipe):
    shards = path / "zero-shards"
    if shards.is_dir():
        for folder in shards.glob("step-????????????????????????????????"):
            if re.fullmatch(
                r"step-[0-9a-f]{32}", folder.name
            ) and folder.name != state.get("tag"):
                shutil.rmtree(folder)
    for stage in recipe.stages:
        for folder in path.glob(f".{stage['name']}-????????"):
            if (folder / "output").is_dir():
                shutil.rmtree(folder)
        for step in stage.get("export_at", ()):
            directory = path / "intermediate-checkpoints" / stage["name"]
            for folder in directory.glob(f".step-{step:06d}-????????"):
                if (folder / "output").is_dir():
                    shutil.rmtree(folder)


def run_locked(
    recipe, path, mesh, resume, optimizer_placement, sft_cache, stage_weights_only=False
):
    import deepspeed

    started = perf_counter()
    attention_runtime = None
    if any(stage["kind"] == "sft" for stage in recipe.stages) or any(
        recipe.datasets[name]["kind"] in SFT_KINDS for name in recipe.evaluations
    ):
        from transformers import AutoConfig

        attention_runtime = packed_attention_runtime(
            AutoConfig.from_pretrained(
                recipe.model["checkpoint"], local_files_only=True
            ),
            torch.device("cuda", torch.cuda.current_device()),
        )
    deepspeed.init_distributed(dist_backend="nccl")
    pointer = path / "resume-zero3.json"
    owner = path / ".zero3-run.json"

    def read_state():
        if resume != pointer.is_file():
            raise ValueError(
                "Use --resume with an existing ZeRO-3 checkpoint or a new output"
            )
        if resume:
            saved = read_json(pointer)
            if stage_weights_only and saved.get("pending_export"):
                name = recipe.stages[saved["stage"]]["name"]
                if not (path / name).exists():
                    # An interrupted atomic weights export leaves the preceding stage
                    # boundary as the last usable initializer.
                    saved.update(step=0, pending_export=False)
                    saved["report"]["stages"].pop(name)
            return saved
        if owner.is_file():
            owner_recipe = read_json(owner)["recipe"]
            if owner_recipe != recipe.digest:
                raise ValueError("ZeRO-3 output belongs to a different recipe")
        elif any(file.name != ".lock" for file in path.iterdir()):
            raise ValueError("New ZeRO-3 runs require an empty output directory")
        return None

    state = mesh.root(read_state)
    prior_elapsed = state.get("elapsed_seconds", 0.0) if state else 0.0

    def publish_progress(path, state):
        state["elapsed_seconds"] = prior_elapsed + perf_counter() - started
        publish(path, state)

    recorded_workers = None
    if state and mesh.root(
        lambda: state["stage"] == len(recipe.stages)
        or (state.get("pending_export") and state["stage"] == len(recipe.stages) - 1)
    ):
        recorded_workers = state["contract"]["environment_workers"]
    tokenizer_directory = tokenizer_path(recipe)
    tokenizer = mesh.all(load_model_tokenizer, recipe.model)
    cached = None

    def resolve_cache():
        nonlocal cached
        if sft_cache is None:
            return None
        manifest, cached = open_cache(recipe, sft_cache, tokenizer)
        return manifest

    cache = mesh.root(resolve_cache)
    contract = mesh.root(run_contract, recipe, mesh.world, recorded_workers)
    contract.update(
        tokenizer=mesh.root(tokenizer_identity, tokenizer_directory, tokenizer),
        sft_cache=None if cache is None else identity(cache),
        optimizer_placement=optimizer_placement,
    )
    if stage_weights_only:
        contract["checkpoint_mode"] = "stage_weights_only"
    if state is not None:
        if state["contract"] != contract:
            raise ValueError("ZeRO-3 resume contract differs")
    else:
        mesh.root(write_json, owner, {"recipe": recipe.digest})
        state = {
            "stage": 0,
            "step": 0,
            "contract": contract,
            "template_date": (
                cache["contract"]["template_date"]
                if cache is not None
                else mesh.root(lambda: datetime.now(UTC).date().isoformat())
            ),
            "exports": {},
            "report": {
                "recipe_sha256": recipe.digest,
                "stages": {},
                "host_at_start": mesh.root(host_resources, path),
            },
        }

    def check_committed_files():
        if state.get("tag"):
            folder = path / "zero-shards" / state["tag"]
            for name, receipt in state["checkpoint_files"].items():
                verify_checkpoint_file(folder / name, receipt, verify_digest=False)

    mesh.root(check_committed_files)
    mesh.root(clear_uncommitted, path, state, recipe)
    report = state["report"]
    seed_rank(recipe.seed + mesh.rank)
    base = recipe.model["checkpoint"]
    template_date = state["template_date"]
    sources = None

    def read_sources():
        nonlocal sources
        sources = load_sources(recipe, tokenizer, template_date, cached)

    def finish_stage(index, name, fingerprint):
        state["exports"][name] = fingerprint
        state.update(stage=index + 1, step=0, initial_save=False, pending_export=False)

        def commit():
            sync_directory(path)
            elapsed = prior_elapsed + perf_counter() - started
            timing = report.setdefault("stage_active_seconds", {})
            timing[name] = elapsed - sum(timing.values())
            stage_result = report["stages"][name]
            if (peak := stage_result.get("dense_bf16_flops_per_second")) and all(
                "useful_flops" in r for r in stage_result["steps"]
            ):
                flops = sum(r["useful_flops"] for r in stage_result["steps"])
                report.setdefault("stage_end_to_end_mfu", {})[name] = flops / (
                    peak * timing[name]
                )
            publish_progress(path, state)

        mesh.root(commit)

    resume_stage = state["stage"]
    if resume_stage == len(recipe.stages):
        last_stage = recipe.stages[-1]["name"]
        if (
            mesh.root(export_fingerprint, path / last_stage)
            != state["exports"][last_stage]
        ):
            raise ValueError(
                "Final stage export content differs from the resume pointer"
            )
    for i in range(state["stage"], len(recipe.stages)):
        stage = recipe.stages[i]
        name = stage["name"]
        start = state["step"]
        stage_seed = recipe.seed + i
        provenance = {"recipe": recipe.digest, "tag": state.get("tag")}
        pending_export = state.get("pending_export", False)
        stage_report = report["stages"].setdefault(
            name, {"kind": stage["kind"], "steps": []}
        )
        if pending_export:
            fingerprint = mesh.root(
                committed_export, path / name, stage_report, provenance
            )
            if fingerprint is not None:
                finish_stage(i, name, fingerprint)
                continue
        if not pending_export or i < len(recipe.stages) - 1:
            if mesh.root(lambda: sources is None):
                mesh.root(read_sources)
        source = str(path / recipe.stages[i - 1]["name"]) if i else base
        if resume and i == resume_stage and i:
            previous_stage = recipe.stages[i - 1]["name"]
            if (
                mesh.root(export_fingerprint, source)
                != state["exports"][previous_stage]
            ):
                raise ValueError(
                    f"Stage export content differs from the resume pointer: {source}"
                )
        config = engine_config(stage, mesh.world, optimizer_placement)
        milestone_dir = path / "intermediate-checkpoints" / name
        milestones = stage.get("export_at", ())
        sp_size = stage.get("sequence_parallel_size", 1)
        if sp_size > 1 and sp_size != mesh.world:
            raise ValueError(
                f"This SFT stage requires {sp_size} sequence-parallel ranks"
            )
        layout, resources = preflight(
            source,
            config,
            path,
            mesh,
            needs_restore=bool(start or state.get("initial_save")),
            stage_weights_only=stage_weights_only,
            sequence_stage=stage if sp_size > 1 else None,
            extra_exports=mesh.root(
                lambda: sum(
                    step >= start and not (milestone_dir / f"step-{step:06d}").exists()
                    for step in milestones
                )
            ),
            committed_bytes=mesh.root(
                lambda: sum(
                    receipt["bytes"]
                    for receipt in state.get("checkpoint_files", {}).values()
                )
            ),
        )
        stage_report.setdefault("preflight", resources)
        if stage["kind"] == "sft":
            stage_runtime = attention_runtime
            if stage.get("native_causal_fa4") or stage.get("native_sink_fa4"):
                stage_runtime = {
                    **attention_runtime,
                    "implementation": "FlashAttention-4",
                    "kernel_backend": (
                        "native causal/varlen with learned sinks"
                        if stage.get("native_sink_fa4")
                        else "native causal/varlen"
                    ),
                }
            stage_report.setdefault("packed_attention", stage_runtime)
        if stage_weights_only:
            seed_rank(recipe.seed + i * mesh.world + mesh.rank)
        sequence_group = None
        sequence_groups = None
        model = load_sharded(
            source,
            config,
            mesh=mesh,
            activation_checkpointing=recipe.model["activation_checkpointing"],
        )
        if stage["kind"] == "sft":
            work = sft_work(model)
            window = getattr(model.config, "sliding_window", None)
            peak = dense_bf16_peak(resources["devices"])
            stage_report["work_model"] = work
            if stage.get("fused_pointwise"):
                prepare_fused_sft(model)
                if stage.get("grouped_expert_bias"):
                    from .gpt_grouped_experts import install_grouped_experts

                    install_grouped_experts(
                        model,
                        fused_activation=stage.get("fused_expert_activation", False),
                    )
        if sp_size > 1:
            if model.config.model_type == "llama":
                from .posttrain_updates import prepare_sequence_llama

                prepare_sequence_llama(
                    model, sp_size, stage.get("pack_target_tokens", stage["context"])
                )
            elif model.config.num_attention_heads % sp_size:
                raise ValueError("Sequence group size must divide the query head count")
            stage_report["sequence_parallel_size"] = sp_size
            if thresholds := stage.get("sequence_parallel_thresholds"):
                sequence_groups = sequence_subgroups(mesh.world, mesh.rank)
                stage_report["sequence_parallel_thresholds"] = thresholds
            else:
                sequence_group = dist.group.WORLD
        engine, _, _, _ = deepspeed.initialize(model=model, config=config)
        if sp_size > 1 and engine.optimizer.sequence_parallel_size != 1:
            raise ValueError(
                "Sequence-sharded losses require world-average ZeRO gradient reduction"
            )
        del model
        try:
            mesh.all(verify_layout, engine, layout)
            hybrid = (
                HybridCheckpoint(engine, layout, mesh.rank)
                if optimizer_placement == "hybrid" and not stage_weights_only
                else None
            )
            sampler = CollectiveRollouts(mesh, engine.module, tokenizer, template_date)
            if state.get("tag"):
                tag = state["tag"]
                folder = path / "zero-shards"
                needs_restore = start or state.get("initial_save", False)
                restore_start = perf_counter()
                rank_dir = folder / tag
                rng_path = rank_dir / f"rng-{mesh.rank}.pt"

                def validate_rank_files(receipts):
                    files = (
                        checkpoint_paths(engine, folder, tag, mesh.rank)
                        if needs_restore
                        else [rng_path]
                    )
                    if hybrid and needs_restore:
                        files.extend(
                            rank_dir / f"hybrid-{mesh.rank}.{ext}"
                            for ext in ("json", "bin")
                        )
                    for file in files:
                        verify_checkpoint_file(
                            file, receipts[file.name], verify_digest=True
                        )

                receipts = mesh.root(lambda: state["checkpoint_files"])
                mesh.all(validate_rank_files, receipts)
                if needs_restore:
                    restored_lr = (
                        schedule_lr(stage, start - 1) if start else stage["lr"]
                    )
                    if hybrid:
                        validated = mesh.all(
                            hybrid.validate,
                            rank_dir,
                            start,
                            restored_lr,
                            receipts[f"hybrid-{mesh.rank}.bin"],
                        )
                    loaded, _ = engine.load_checkpoint(str(folder), tag=tag)
                    if loaded is None:
                        raise OSError(f"Could not load ZeRO checkpoint {tag}")
                    if hybrid:
                        mesh.all(hybrid.restore, validated, start)
                    set_lr(engine, restored_lr)
                    print(
                        json.dumps(
                            {
                                "event": "checkpoint_restored",
                                "rank": mesh.rank,
                                "stage": name,
                                "step": start,
                                "restore_seconds": perf_counter() - restore_start,
                                "memory": memory_metrics(),
                            }
                        ),
                        flush=True,
                    )
                restore_rng(
                    torch.load(
                        rng_path,
                        weights_only=True,
                    )
                )
            if "initial_evaluation" not in report:
                report["initial_evaluation"] = sampler.evaluate(
                    recipe, sources, "initial"
                )
                if stage_weights_only:
                    mesh.root(publish_progress, path, state)
                else:
                    state["initial_save"] = True
                    save_checkpoint(
                        path,
                        mesh,
                        engine,
                        state,
                        hybrid=hybrid,
                        lr=stage["lr"],
                        publish_state=publish_progress,
                    )

            batches = None
            if not pending_export:
                schedule = (
                    source_schedule(stage["mix"], stage_draws(stage), stage_seed)
                    if mesh.rank == 0
                    else None
                )
                mesh.root(
                    log_stage_quotas, stage, sources, schedule, start, resumed=resume
                )
                batches = (
                    iter(
                        stage_batches(
                            stage, sources, stage_seed, start, schedule=schedule
                        )
                    )
                    if mesh.rank == 0
                    else None
                )
            for step in range(start, stage["steps"]):
                if step in milestones:
                    destination = milestone_dir / f"step-{step:06d}"
                    provenance = {"recipe": recipe.digest, "tag": state.get("tag")}
                    if stage_weights_only:
                        provenance.update(stage=name, step=step)
                    relative = str(destination.relative_to(path))
                    intermediate = report.setdefault("intermediate_exports", {})

                    def existing_milestone():
                        expected = stage_report
                        if stage_weights_only and destination.exists():
                            # Replaying a stage changes the timing in its live report.
                            expected = read_json(destination / "report.json")
                        existing = committed_export(destination, expected, provenance)
                        if (
                            relative in intermediate
                            and existing != intermediate[relative]
                        ):
                            raise ValueError(
                                f"Committed milestone changed: {destination}"
                            )
                        return existing

                    fingerprint = mesh.root(existing_milestone)
                    if fingerprint is None:
                        fingerprint = export(
                            destination,
                            mesh,
                            engine,
                            tokenizer,
                            stage_report,
                            provenance,
                        )
                    intermediate[relative] = fingerprint
                    if stage_weights_only:
                        # Advertise weights to the uploader without advancing recovery
                        # past the last stage boundary, where AdamW starts fresh.
                        def commit_milestone():
                            boundary = read_json(pointer)
                            boundary["report"]["intermediate_exports"] = intermediate
                            publish(path, boundary)

                        mesh.root(commit_milestone)
                    else:
                        mesh.root(publish_progress, path, state)
                torch.cuda.reset_peak_memory_stats()
                step_start = perf_counter()
                batch = next(batches) if mesh.rank == 0 else None
                lr = schedule_lr(stage, step)
                set_lr(engine, lr)
                metrics = {}
                if stage["kind"] == "rl":
                    width = stage["samples_per_prompt"]
                    began = perf_counter()
                    before_tools = tool_seconds(sampler)

                    def roll():
                        trajectories = sampler.rollout(
                            engine.module,
                            tokenizer,
                            [task for _, task in batch for _ in range(width)],
                            stage,
                            temperature=stage["temperature"],
                            group_size=width,
                            seed=(stage_seed + 1) * 1_000_000
                            + step * stage["batch_size"] * width,
                        )
                        return rl_plan(batch, trajectories, stage, mesh.world)

                    planned = None

                    def plan_on_root():
                        nonlocal planned
                        planned = roll()

                    with rollout_weight_context(engine, mesh, stage):
                        sampler.serve(plan_on_root)
                    planner = lambda: planned  # noqa: E731
                    elapsed = perf_counter() - began
                    metrics.update(
                        generation_seconds=elapsed,
                        tool_seconds=tool_seconds(sampler) - before_tools,
                    )
                else:
                    replicas = 1 if sequence_group is not None else mesh.world
                    planner = partial(sft_plan, batch, stage, replicas, window=window)
                minibatches, plan = distribute_plan(
                    mesh,
                    planner,
                    lambda: 0,
                    shared_pack=sequence_group is not None,
                )
                if stage["kind"] == "rl":
                    metrics["generated_tokens_per_second"] = plan[0] / elapsed
                metrics.update(
                    update(
                        engine,
                        mesh,
                        tokenizer,
                        stage,
                        minibatches,
                        plan,
                        sequence_group=sequence_group,
                        sequence_groups=sequence_groups,
                    )
                )
                if stage["kind"] == "sft":
                    seconds = metrics["backward_seconds"] + metrics["optimizer_seconds"]
                    metrics.update(
                        input_tokens_per_second=plan[3] / seconds,
                        supervised_tokens_per_second=plan[0] / seconds,
                    )
                    metrics["sample_ids"] = mesh.root(
                        lambda: [[source, row.key] for source, row in batch]
                    )
                memory = mesh.gather(memory_metrics())
                record = {"stage": name, "step": step + 1, "lr": lr, **metrics}
                if mesh.rank == 0:
                    record["memory_by_rank"] = memory
                stage_report["steps"].append(record)
                state.update(step=step + 1, initial_save=False)
                due = step + 1 in stage.get("evaluate_at", ())
                if due:
                    evaluations = stage_report.setdefault(
                        "intermediate_evaluations", {}
                    )
                    evaluations[str(step + 1)] = sampler.evaluate(
                        recipe, sources, f"{name}/{step + 1}"
                    )
                interval = stage["checkpoint_every"]
                record["step_seconds_before_checkpoint"] = perf_counter() - step_start
                if stage["kind"] == "sft":
                    record["useful_flops"] = sft_flops(work, plan[3], plan[0], plan[2])
                    if peak:
                        record["useful_mfu"] = record["useful_flops"] / (
                            peak * record["step_seconds_before_checkpoint"]
                        )
                        stage_report["dense_bf16_flops_per_second"] = peak
                if not stage_weights_only and (
                    due
                    or step + 1 in milestones
                    or step + 1 == stage["steps"]
                    or interval
                    and (step + 1) % interval == 0
                ):
                    save_checkpoint(
                        path,
                        mesh,
                        engine,
                        state,
                        record,
                        hybrid=hybrid,
                        lr=lr,
                        publish_state=publish_progress,
                    )
                mesh.root(lambda: print(json.dumps(record), flush=True))

            if not pending_export:
                stage_report["totals"] = aggregate(stage_report["steps"])
                if stage["kind"] == "sft":
                    seconds = sum(
                        record["step_seconds_before_checkpoint"]
                        + record.get("checkpoint_seconds", 0)
                        for record in stage_report["steps"]
                    )
                    totals = stage_report["totals"].values()
                    stage_report["throughput"] = {
                        "step_and_checkpoint_seconds": seconds,
                        "input_tokens_per_second": sum(
                            row["input_tokens"] for row in totals
                        )
                        / seconds,
                        "supervised_tokens_per_second": sum(
                            row["target_tokens"] for row in totals
                        )
                        / seconds,
                    }
                stage_report["evaluation"] = sampler.evaluate(recipe, sources, name)
                previous = (
                    report["stages"][recipe.stages[i - 1]["name"]]["evaluation"]
                    if i
                    else report["initial_evaluation"]
                )
                stage_report["evaluation_vs_previous"] = evaluation_changes(
                    previous, stage_report["evaluation"]
                )
                state["pending_export"] = True
                mesh.root(publish_progress, path, state)

            fingerprint = export(
                path / name,
                mesh,
                engine,
                tokenizer,
                stage_report,
                {"recipe": recipe.digest, "tag": state.get("tag")},
            )
            finish_stage(i, name, fingerprint)
        finally:
            engine.destroy()
            sampler = engine = hybrid = None
            validated = None
            gc.collect()
            torch.cuda.empty_cache()

    def finish_report():
        seconds = state["elapsed_seconds"]
        totals = [
            counts
            for stage in report["stages"].values()
            if stage["kind"] == "sft"
            for counts in stage["totals"].values()
        ]
        report["run_timing"] = {
            "active_seconds": seconds,
            "sft_input_tokens_per_second": sum(row["input_tokens"] for row in totals)
            / seconds,
            "sft_supervised_tokens_per_second": sum(
                row["target_tokens"] for row in totals
            )
            / seconds,
        }
        write_json(path / "report.json", report)

    mesh.root(finish_report)
    return report


def run_zero3(
    recipe,
    output,
    *,
    resume,
    device,
    optimizer_placement="cpu",
    sft_cache=None,
    stage_weights_only=False,
):
    if device != "cuda" or "LOCAL_RANK" not in os.environ:
        raise ValueError("ZeRO-3 requires torchrun with one process per CUDA GPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    if os.environ["WORLD_SIZE"] != os.environ["LOCAL_WORLD_SIZE"]:
        raise ValueError("ZeRO-3 post-training requires a single node")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        timeout=timedelta(minutes=20),
        device_id=torch.device("cuda", local_rank),
    )
    try:
        mesh = Mesh()
        path = Path(output).resolve()
        with ExitStack() as stack:

            def lock():
                path.mkdir(parents=True, exist_ok=True)
                file = stack.enter_context((path / ".lock").open("a"))
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

            mesh.root(lock)
            return run_locked(
                recipe,
                path,
                mesh,
                resume,
                optimizer_placement,
                sft_cache,
                stage_weights_only,
            )
    finally:
        dist.destroy_process_group()
