"""Single-node ZeRO-3 stage runner with a rank-zero rollout coordinator."""

import fcntl
import gc
import json
import os
import random
import re
import resource
import shutil
import uuid
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import requests
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from .lora import base_identity
from .posttrain import aggregate, evaluate_cases, evaluation_changes, log_stage_quotas
from .posttrain_data import (
    Task,
    load_source,
    source_identity,
    stage_batches,
    validate_source_counts,
)
from .posttrain_harmony import HarmonyRollout
from .posttrain_recipe import source_schedule
from .posttrain_rollouts import eos_ids, request_worker, rollout, sample
from .posttrain_updates import (
    group_advantages,
    rl_minibatches,
    rl_objective,
    rollout_statistics,
    schedule_lr,
    set_policy_scoring_mode,
    slices,
    token_logps,
)
from .posttrain_weights import (
    TensorWriter,
    load_sharded,
    parameter_aliases,
    save_sidecars,
)
from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import IGNORE


def engine_config(stage, world):
    return {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "train_batch_size": world,
        "gradient_clipping": stage["max_grad_norm"],
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "fp32"},
        "communication_data_type": "fp32",
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": stage["lr"], "weight_decay": stage["weight_decay"]},
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "reduce_bucket_size": 25_000_000,
            "sub_group_size": 250_000_000,
            "stage3_prefetch_bucket_size": 0,
            "stage3_param_persistence_threshold": 0,
            "overlap_comm": False,
            "pipeline_loading_checkpoint": True,
        },
    }


class Mesh:
    def __init__(self):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        # The coordinator may spend time grading or writing a large artifact.
        self.control = dist.new_group(backend="gloo", timeout=timedelta(hours=2))

    def broadcast(self, value=None):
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

    def gather(self, row):
        results = [None] * self.world if self.rank == 0 else None
        dist.gather_object(row, results, dst=0, group=self.control)
        return results


class CollectiveRollouts:
    def __init__(self, mesh, model, tokenizer, template_date):
        self.mesh = mesh
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = HarmonyRollout(template_date)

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
                    [*self.adapter.stops, *eos_ids(self.model, self.tokenizer)]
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
            self.wave(self.mesh.scatter(None), cap, value, dummy)

    def rollout(self, *args, **kwargs):
        return rollout(*args, **kwargs, sampler=self.sample, adapter=self.adapter)

    def evaluate(self, recipe, sources, phase):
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
                    )
                )
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)


def sft_plan(batch, spec, world):
    counts = {}
    targets = 0
    for source, row in batch:
        if len(row.tokens) > spec["context"]:
            raise ValueError(f"SFT example {row.key} exceeds the configured context")
        count = sum(label != IGNORE for label in row.labels[1:])
        metrics = counts.setdefault(source, Counter())
        metrics.update(examples=1, input_tokens=len(row.tokens), target_tokens=count)
        targets += count
    local = [
        list(slices(batch[i::world], spec["micro_batch_size"])) for i in range(world)
    ]
    return (targets, counts, {}, sum(len(row.tokens) for _, row in batch)), local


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


def distribute_plan(mesh, planner, dummy):
    shards = None

    def describe():
        nonlocal shards
        metrics, shards = planner()
        return (*metrics, max(map(len, shards)), dummy())

    tokens, counts, reasons, update_tokens, iterations, dummy_token = mesh.root(
        describe
    )
    shard = mesh.scatter(shards)
    return shard, (tokens, counts, reasons, update_tokens, iterations, dummy_token)


def update(engine, mesh, tokenizer, stage, minibatches, info):
    tokens, counts, reasons, update_tokens, iterations, dummy_token = info
    rl = stage["kind"] == "rl"
    model = engine.module
    losses, norms = [], []
    backward_seconds = optimizer_seconds = 0.0
    if iterations:
        if rl:
            set_policy_scoring_mode(model)
        else:
            model.train()
        old = [None] * len(minibatches)
        for _ in range(stage.get("update_epochs", 1)):
            loss = torch.zeros((), device=model.device)
            start = perf_counter()
            for index in range(iterations):
                engine.set_gradient_accumulation_boundary(index == iterations - 1)
                if index >= len(minibatches):
                    objective = (
                        token_logps(
                            model,
                            [[dummy_token, dummy_token]],
                            [[False, True]],
                            tokenizer.pad_token_id,
                            backend="selected",
                            forward=engine,
                        ).sum()
                        * 0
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
                    objective = -token_logps(
                        model,
                        [row.tokens for row in rows],
                        [[label != IGNORE for label in row.labels] for row in rows],
                        tokenizer.pad_token_id,
                        backend="selected",
                        forward=engine,
                    ).sum()
                engine.backward(objective * (mesh.world / tokens), scale_wrt_gas=False)
                loss += objective.detach() / tokens
            torch.cuda.synchronize()
            backward_seconds += perf_counter() - start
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
    return {
        "loss": losses if rl else losses[0],
        "grad_norm": norms if rl else norms[0],
        "policy_updates": len(losses),
        "update_tokens": update_tokens * len(losses),
        "sources": counts,
        "stop_reasons": reasons,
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
    temporary.replace(path / "resume-zero3.json")


def save_checkpoint(path, mesh, engine, state, entry=None):
    start = perf_counter()
    previous = state.get("tag")
    tag = mesh.root(lambda: "step-" + uuid.uuid4().hex)
    folder = path / "zero-shards"
    saved = engine.save_checkpoint(str(folder), tag=tag, save_latest=False)
    if not saved:
        raise OSError(f"DeepSpeed did not save {tag}")
    torch.save(rng_state(), folder / tag / f"rng-{mesh.rank}.pt")
    peaks = mesh.gather(memory_metrics())
    state["tag"] = tag
    if entry is not None:
        entry["checkpoint_seconds"] = perf_counter() - start
        if mesh.rank == 0:
            entry["checkpoint_memory_by_rank"] = peaks
    mesh.root(publish, path, state)
    if previous:
        mesh.root(shutil.rmtree, folder / previous)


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
    entries = list(parameter_aliases(model))

    with ExitStack() as stack:
        staging = mesh.root(stack.enter_context, new_directory(path))
        writer = TensorWriter(staging, len(entries))
        for parameter, aliases in entries:
            with deepspeed.zero.GatheredParameters(parameter):
                value = parameter.detach().cpu() if mesh.rank == 0 else None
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
            stack.close()
            return fingerprint

        return mesh.root(commit)


def run_contract(recipe, world, recorded_workers=None):
    validate_source_counts(recipe.datasets)
    workers = {}
    if recorded_workers is not None:
        workers = recorded_workers
    else:
        with requests.Session() as client:
            client.trust_env = False
            for source in recipe.datasets.values():
                if source["kind"] == "envscaler" and source["url"] not in workers:
                    workers[source["url"]] = request_worker(
                        client, {"timeout": 15, **source}, "info"
                    )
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
            file.name: checksum(file) for file in sorted(files.glob("posttrain*.py"))
        },
    }


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or not tokenizer.chat_template:
        raise ValueError(
            "GPT-OSS tokenizer must have a pad/EOS token and chat template"
        )
    return tokenizer


def memory_metrics():
    result = {
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }
    cgroup = next(
        (
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        ),
        "/",
    )
    folder = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    for key in ("memory.peak", "memory.max"):
        file = folder / key
        if file.is_file():
            result[key] = file.read_text().strip()
    return result


def host_resources(path):
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable"):
            values[key] = int(value.split()[0]) * 1024
    return {
        "scratch_available_bytes": shutil.disk_usage(path).free,
        "memory_total_bytes": values.get("MemTotal"),
        "memory_available_bytes": values.get("MemAvailable"),
        "cgroup_memory_limit": memory_metrics().get("memory.max"),
    }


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


def run_locked(recipe, path, mesh, resume):
    import deepspeed

    deepspeed.init_distributed(dist_backend="nccl")
    pointer = path / "resume-zero3.json"
    owner = path / ".zero3-run.json"

    def read_state():
        if resume != pointer.is_file():
            raise ValueError(
                "Use --resume with an existing ZeRO-3 checkpoint or a new output"
            )
        if resume:
            return read_json(pointer)
        if owner.is_file():
            owner_recipe = read_json(owner)["recipe"]
            if owner_recipe != recipe.digest:
                raise ValueError("ZeRO-3 output belongs to a different recipe")
        elif any(file.name != ".lock" for file in path.iterdir()):
            raise ValueError("New ZeRO-3 runs require an empty output directory")
        return None

    state = mesh.root(read_state)
    recorded_workers = None
    if state and mesh.root(
        lambda: state["stage"] == len(recipe.stages)
        or (state.get("pending_export") and state["stage"] == len(recipe.stages) - 1)
    ):
        recorded_workers = state["contract"]["environment_workers"]
    contract = mesh.root(run_contract, recipe, mesh.world, recorded_workers)
    if state is not None:
        if state["contract"] != contract:
            raise ValueError("ZeRO-3 resume contract differs")
    else:
        mesh.root(write_json, owner, {"recipe": recipe.digest})
        state = {
            "stage": 0,
            "step": 0,
            "contract": contract,
            "template_date": mesh.root(lambda: datetime.now(UTC).date().isoformat()),
            "exports": {},
            "report": {
                "recipe_sha256": recipe.digest,
                "stages": {},
                "host_at_start": mesh.root(host_resources, path),
            },
        }
    mesh.root(clear_uncommitted, path, state, recipe)
    report = state["report"]
    random.seed(recipe.seed + mesh.rank)
    np.random.seed((recipe.seed + mesh.rank) % 2**32)
    torch.manual_seed(recipe.seed + mesh.rank)
    base = recipe.model["checkpoint"]
    template_date = state["template_date"]
    tokenizer = None
    sources = {}

    def load_sources():
        sources.update(
            {
                name: load_source(spec, tokenizer, base, template_date=template_date)
                for name, spec in recipe.datasets.items()
            }
        )

    def finish_stage(index, name, fingerprint):
        state["exports"][name] = fingerprint
        state.update(stage=index + 1, step=0, initial_save=False, pending_export=False)
        mesh.root(publish, path, state)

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
        if tokenizer is None:
            tokenizer = load_tokenizer(base)
            if not pending_export or i < len(recipe.stages) - 1:
                mesh.root(load_sources)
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
        config = engine_config(stage, mesh.world)
        model = load_sharded(
            source,
            config,
            mesh=mesh,
            activation_checkpointing=recipe.model["activation_checkpointing"],
        )
        engine, _, _, _ = deepspeed.initialize(model=model, config=config)
        del model
        try:
            sampler = CollectiveRollouts(mesh, engine.module, tokenizer, template_date)
            if state.get("tag"):
                tag = state["tag"]
                folder = path / "zero-shards"
                if start or state.get("initial_save", False):
                    loaded, _ = engine.load_checkpoint(str(folder), tag=tag)
                    if loaded is None:
                        raise OSError(f"Could not load ZeRO checkpoint {tag}")
                restore_rng(
                    torch.load(
                        folder / tag / f"rng-{mesh.rank}.pt",
                        weights_only=True,
                    )
                )
            if "initial_evaluation" not in report:
                report["initial_evaluation"] = sampler.evaluate(
                    recipe, sources, "initial"
                )
                state["initial_save"] = True
                save_checkpoint(path, mesh, engine, state)

            batches = None
            if not pending_export:
                schedule = (
                    source_schedule(
                        stage["mix"], stage["steps"] * stage["batch_size"], stage_seed
                    )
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
                torch.cuda.reset_peak_memory_stats()
                batch = next(batches) if mesh.rank == 0 else None
                lr = schedule_lr(stage, step)
                for group in engine.optimizer.param_groups:
                    group["lr"] = lr
                metrics = {}
                if stage["kind"] == "rl":
                    width = stage["samples_per_prompt"]
                    began = perf_counter()
                    before_tools = sampler.adapter.tool_seconds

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

                    sampler.serve(plan_on_root)
                    planner = lambda: planned  # noqa: E731
                    elapsed = perf_counter() - began
                    metrics.update(
                        generation_seconds=elapsed,
                        tool_seconds=sampler.adapter.tool_seconds - before_tools,
                    )
                else:
                    planner = partial(sft_plan, batch, stage, mesh.world)
                minibatches, plan = distribute_plan(
                    mesh, planner, lambda: tokenizer.pad_token_id
                )
                if stage["kind"] == "rl":
                    metrics["generated_tokens_per_second"] = plan[0] / elapsed
                metrics.update(
                    update(engine, mesh, tokenizer, stage, minibatches, plan)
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
                if (
                    due
                    or step + 1 == stage["steps"]
                    or interval
                    and (step + 1) % interval == 0
                ):
                    save_checkpoint(path, mesh, engine, state, record)
                mesh.root(lambda: print(json.dumps(record), flush=True))

            if not pending_export:
                stage_report["totals"] = aggregate(stage_report["steps"])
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
                mesh.root(publish, path, state)

            fingerprint = export(
                path / name,
                mesh,
                engine,
                tokenizer,
                stage_report,
                {"recipe": recipe.digest, "tag": state["tag"]},
            )
            finish_stage(i, name, fingerprint)
        finally:
            engine.destroy()
            sampler = engine = None
            gc.collect()
            torch.cuda.empty_cache()
    mesh.root(write_json, path / "report.json", report)
    return report


def run_zero3(recipe, output, *, resume, device):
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
            return run_locked(recipe, path, mesh, resume)
    finally:
        dist.destroy_process_group()
