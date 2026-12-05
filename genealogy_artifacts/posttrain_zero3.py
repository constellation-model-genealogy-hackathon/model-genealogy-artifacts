"""ZeRO-3 stage runner with global updates and host-local rollout engines."""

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
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy, deepcopy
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
from .posttrain import (
    aggregate,
    evaluate_cases,
    evaluation_metrics,
    evaluation_changes,
    log_stage_quotas,
    sft_metrics,
)
from .posttrain_async_checkpoint import CheckpointWrites, SnapshotEngine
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
from .posttrain_recipe import source_schedule, stage_draws
from .posttrain_rollouts import environment_contracts, eos_ids, rollout, sample
from .posttrain_updates import (
    group_advantages,
    packed_attention_runtime,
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
    GEMMA_TEXT,
    TensorWriter,
    checkpoint_tensors,
    construct_sharded_model,
    load_frozen_evaluation_parent,
    load_sharded,
    read_config,
    replicated_initializer_identity,
    save_sidecars,
)
from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import IGNORE


def engine_config(stage, world, placement="cpu"):
    config = {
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
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True,
                "ratio": CPU_RATIO if placement == "hybrid" else 1.0,
            },
            "reduce_bucket_size": 25_000_000,
            "sub_group_size": 250_000_000,
            "stage3_prefetch_bucket_size": 0,
            "stage3_param_persistence_threshold": 0,
            "overlap_comm": False,
            "pipeline_loading_checkpoint": True,
        },
    }
    if stage.get("rl_gradient_reduction") in {
        "bf16_exchange_fp32_sum",
        "hierarchical_bf16_exchange_fp32_sum",
    }:
        config["communication_data_type"] = "bf16"
    if stage.get("zero3_cpu_parameter_shards"):
        config["zero_optimization"]["offload_param"] = {
            "device": "cpu",
            "pin_memory": True,
        }
    if stage.get("zero3_overlap_comm"):
        config["zero_optimization"].update(
            overlap_comm=True, stage3_prefetch_bucket_size=50_000_000
        )
    return config


class Mesh:
    def __init__(self, *, host_groups=True, node_local_output=False):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.rollout_sequence = 0
        # The coordinator may spend time grading or writing a large artifact.
        self.control = dist.new_group(backend="gloo", timeout=timedelta(hours=2))

        self.local_world = int(os.environ.get("LOCAL_WORLD_SIZE", self.world))
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
        self.node_local_output = node_local_output
        self.host_index = self.rank // max(1, self.local_world)
        self.host_control = None
        self.leader_control = None
        self.rollout_groups = {}
        self.tensor_groups = {}
        self.staging_groups = {}
        if host_groups:
            self.initialize_hosts()

    def rollout_replicas(self, width):
        if width < 1 or self.local_world % width:
            raise ValueError(
                "Serving TP size must divide the number of local trainer GPUs"
            )
        if width == self.local_world:
            return self
        if width not in self.rollout_groups:
            replica = copy(self)
            replica.local_world = width
            replica.local_rank = self.rank % width
            replica.initialize_hosts()
            self.rollout_groups[width] = replica
        return self.rollout_groups[width]

    def native_tensor_group(self, width):
        replicas = self.rollout_replicas(width)
        if width == self.world:
            return replicas, dist.group.WORLD
        if width not in self.tensor_groups:
            first = self.rank - replicas.local_rank
            self.tensor_groups[width] = dist.new_group(
                list(range(first, first + width)),
                backend=dist.get_backend(),
                timeout=timedelta(hours=2),
                use_local_synchronization=True,
            )
        return replicas, self.tensor_groups[width]

    def native_staging_group(self, width):
        """Group equal TP ranks across rollout replicas on the same physical host."""
        if self.host_count == 1 or width == self.local_world:
            return None
        if width not in self.staging_groups:
            first = self.rank - self.local_rank + self.rank % width
            peers = [first + i for i in range(0, self.local_world, width)]
            self.staging_groups[width] = dist.new_group(
                peers,
                backend=dist.get_backend(),
                timeout=timedelta(hours=2),
                use_local_synchronization=True,
            )
        return self.staging_groups[width]

    def initialize_hosts(self):
        layouts = [None] * self.world
        dist.all_gather_object(
            layouts, (self.local_world, self.local_rank), group=self.control
        )
        if (
            self.local_world < 1
            or self.world % self.local_world
            or layouts
            != [(self.local_world, i % self.local_world) for i in range(self.world)]
        ):
            raise ValueError(
                "ZeRO-3 requires equal, contiguous torchrun ranks per host"
            )
        self.host_count = self.world // self.local_world
        self.host_index = self.rank // self.local_world
        self.host_control = self.control
        if self.host_count > 1:
            leaders = list(range(0, self.world, self.local_world))
            first = self.rank - self.local_rank
            # With an eagerly bound NCCL default, nonmembers must not enter
            # a no-color communicator split when the members create Gloo.
            self.host_control = dist.new_group(
                list(range(first, first + self.local_world)),
                backend="gloo",
                timeout=timedelta(hours=2),
                use_local_synchronization=True,
            )
            # Each rank creates one cross-host group. Pinned Torch salts future
            # group names with a process-local creation counter, including the
            # full-world writer group. Keep that counter aligned on nonleaders.
            peers = [leader + self.local_rank for leader in leaders]
            peers_control = dist.new_group(
                peers,
                backend="gloo",
                timeout=timedelta(hours=2),
                use_local_synchronization=True,
            )
            if self.local_rank == 0:
                self.leader_control = peers_control

    def host_gather(self, row):
        if self.local_world == 1:
            return [row]
        result = [None] * self.local_world if self.local_rank == 0 else None
        dist.gather_object(
            row, result, dst=self.rank - self.local_rank, group=self.host_control
        )
        return result

    def on_hosts(self, function, *args, **kwargs):
        return self.all(
            lambda: function(*args, **kwargs) if self.local_rank == 0 else None
        )

    def gather_hosts(self, value):
        if self.local_rank:
            return None
        if self.host_count == 1:
            return [value]
        result = [None] * self.host_count if self.rank == 0 else None
        dist.gather_object(value, result, dst=0, group=self.leader_control)
        return result

    def scatter_hosts(self, shards):
        if self.local_rank:
            return None
        if self.host_count == 1:
            return shards[0]
        result = [None]
        dist.scatter_object_list(result, shards, src=0, group=self.leader_control)
        return result[0]

    def shard_root(self, path):
        if self.node_local_output and self.host_index:
            return path.with_name(f"{path.name}.zero3-host-{self.host_index}")
        return path

    def verify_shared_output(self, path):
        if self.host_count == 1:
            return
        nonce = self.root(lambda: uuid.uuid4().hex)
        markers = [path / f".zero3-{nonce}-{i}" for i in range(self.host_count)]

        def check():
            if any(marker.read_text() != nonce for marker in markers):
                raise ValueError("Inconsistent ZeRO-3 shared output")

        try:
            self.on_hosts(lambda: markers[self.host_index].write_text(nonce))
            self.on_hosts(check)
        except Exception as error:
            raise ValueError(
                f"ZeRO-3 requires output visible and writable across all hosts: {error}"
            ) from error
        finally:
            self.on_hosts(lambda: markers[self.host_index].unlink(missing_ok=True))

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

    def all(self, function, *args):
        try:
            result = function(*args)
            error = None
        except Exception as exception:
            error = f"Rank {self.rank}: {type(exception).__name__}: {exception}"
        # A successful call needs only consensus. Serialize rank diagnostics
        # when a participant actually failed.
        failed = torch.tensor(error is not None, dtype=torch.uint8, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.control)
        if not failed.item():
            return result
        errors = [None] * self.world
        dist.all_gather_object(errors, error, group=self.control)
        raise RuntimeError("; ".join(item for item in errors if item))

    def live_rollouts(self, function):
        """Stop independent decoders at the next wave after a peer fails."""
        # Each Mesh owns a distinct Gloo group and its prefixed rendezvous store.
        store = dist.distributed_c10d._get_process_group_store(self.control)
        self.rollout_sequence += 1
        key = f"envscaler-rollout-failed/{self.rollout_sequence}"

        def check():
            if store.check([key]):
                raise RuntimeError("Another rank failed its native rollout")

        def run():
            try:
                return function(check)
            except Exception:
                store.set(key, b"1")
                raise

        try:
            return self.all(run)
        finally:
            # all() synchronizes successes and exceptions before the next update.
            if self.rank == 0:
                store.delete_key(key)

    def gather(self, row):
        results = [None] * self.world if self.rank == 0 else None
        dist.gather_object(row, results, dst=0, group=self.control)
        return results


@contextmanager
def gathered_rollout(engine, parameters=None):
    from deepspeed import zero

    offload = engine.optimizer.parameter_offload
    # The ZeRO coordinator and the engine's throughput timer are separate
    # root hooks. The timer synchronizes every forward starting at update
    # three, which is illegal inside CUDA graph capture. Gathered inference
    # needs neither these training hooks nor the submodule partition hooks.
    handles = [
        engine.module_forward_pre_hook,
        engine.module_forward_post_hook,
        offload.fwd_pre_hook,
        *offload.forward_hooks,
        *offload.backward_hooks,
    ]
    parameters = engine.module.parameters() if parameters is None else parameters
    with zero.GatheredParameters(parameters), ExitStack() as restore:
        for handle in handles:
            hooks = handle.hooks_dict_ref()
            if hooks is None or handle.id not in hooks:
                raise RuntimeError(
                    "Missing registered ZeRO hook on the gathered policy"
                )
            restore.callback(hooks.__setitem__, handle.id, hooks[handle.id])
            # Keep the handle and its ordering relative to user-installed hooks.
            hooks[handle.id] = _inactive_zero_hook
        yield engine


def _inactive_zero_hook(*args):
    return None


def gathered_policy_free_bytes(required, *, reclaim, rank):
    """Count bytes returned by the CUDA driver on this rank's current device."""
    device = torch.cuda.current_device()
    free, _ = torch.cuda.mem_get_info(device)
    if free >= required or not reclaim:
        return free
    # A completed scoring pass or CUDA graph can leave allocator segments idle.
    # Outstanding stream uses and live tensors do not count as available memory.
    before = {
        "driver_free": free,
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
    }
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    print(
        json.dumps(
            {
                "event": "gathered_policy_memory_retry",
                "rank": rank,
                "device": device,
                "required": required,
                "before": before,
                "after": {
                    "driver_free": free,
                    "allocated": torch.cuda.memory_allocated(device),
                    "reserved": torch.cuda.memory_reserved(device),
                },
            }
        ),
        flush=True,
    )
    return free


def rollout_weight_context(engine, mesh, stage):
    """Gather the live ZeRO weights once while HF generates an RL batch."""
    if stage.get("rollout_backend") == "tensor_parallel_envscaler":
        from .posttrain_graph_decode import gemma_rollout_pointwise
        from .posttrain_tensor_rollout import tensor_partitions, tensor_views

        width = stage.get("rollout_tensor_parallel_size")
        if width is None:
            rank, size, data_group = mesh.rank, mesh.world, None
        else:
            replicas, data_group = mesh.native_tensor_group(width)
            rank, size = replicas.local_rank, width

        def tensor_plan():
            matrices, kv, groups, shared = tensor_partitions(
                engine.module, rank, size, shard_world=mesh.world if width else None
            )
            allocated = [
                linear.weight.ds_numel * linear.weight.element_size() // size
                for linear, axis in matrices
                if width is not None or axis == 1
            ]
            required = (
                sum(p.ds_numel * p.element_size() for p in shared)
                + sum(allocated)
                + (3 if width else 2) * max(allocated)
            )
            free = torch.cuda.mem_get_info()[0]
            if free < required:
                free = gathered_policy_free_bytes(required, reclaim=True, rank=mesh.rank)
            if free < required:
                raise ValueError(
                    f"Tensor-parallel policy weights need {required} bytes on rank "
                    f"{mesh.rank}, but the CUDA driver reports {free} after reclamation"
                )
            return matrices, kv, groups, shared

        matrices, kv, groups, shared = mesh.all(tensor_plan)
        staging_group = (
            mesh.native_staging_group(width)
            if stage.get("rollout_hierarchical_weights")
            else None
        )

        @contextmanager
        def tensor_weights():
            fused = (
                gemma_rollout_pointwise(engine.module)
                if stage.get("rollout_fused_pointwise")
                else nullcontext()
            )
            with (
                gathered_rollout(engine, shared),
                tensor_views(
                    matrices,
                    kv,
                    groups,
                    size,
                    data_group,
                    trainer_rank=mesh.rank if width else None,
                    trainer_world=mesh.world if width else None,
                    device=engine.module.device,
                    staging_group=staging_group,
                ),
                fused,
            ):
                yield engine

        return tensor_weights()
    if stage.get("rollout_backend") == "expert_parallel_envscaler":
        from .posttrain_expert_rollout import expert_partitions, expert_views

        width = stage.get("rollout_expert_parallel_size")
        replicas, group = mesh.native_tensor_group(width) if width else (None, None)

        def partition():
            modules, shared, first = expert_partitions(
                engine.module,
                replicas.local_rank if replicas else mesh.rank,
                width or mesh.world,
                trainer_world=mesh.world if width else None,
            )
            required = sum(p.ds_numel * p.element_size() for p in shared)
            if width:
                sizes = [
                    p.ds_numel * p.element_size() // width
                    for _, views in modules
                    for p, shard in views
                    if mesh.world != width or not shard.is_cuda
                ]
                # Each rebuilt expert shard persists through rollout. The largest
                # redistribution also needs a send buffer and a source fragment.
                required += sum(sizes) + 2 * max(sizes, default=0)
            if torch.cuda.mem_get_info()[0] < required:
                raise ValueError("Insufficient free VRAM for GPT-OSS rollout weights")
            return modules, shared, first

        modules, shared, first = mesh.all(partition)

        @contextmanager
        def distributed_weights():
            with (
                gathered_rollout(engine, shared),
                expert_views(
                    modules,
                    first,
                    group=group,
                    replica_size=width,
                    device=engine.module.device,
                ),
            ):
                yield engine

        return distributed_weights()
    if stage.get("rollout_backend") not in {
        "gathered_transformers",
        "replicated_envscaler",
    }:
        return nullcontext()

    def check_capacity():
        required = sum(
            p.ds_numel * p.element_size() for p in engine.module.parameters()
        )
        free = gathered_policy_free_bytes(
            required,
            reclaim=engine.module.config.model_type in {"gpt_oss", *GEMMA_TEXT},
            rank=mesh.rank,
        )
        if free < required:
            raise ValueError(
                f"Gathered rollout needs {required} additional weight bytes per GPU, "
                f"found {free}"
            )

    mesh.all(check_capacity)
    if stage.get("rollout_fused_pointwise"):
        from .posttrain_graph_decode import gemma_rollout_pointwise

        @contextmanager
        def fused_weights():
            with gathered_rollout(engine), gemma_rollout_pointwise(engine.module):
                yield engine

        return fused_weights()
    return gathered_rollout(engine)


def episode_shards(count, world, group_shard_size=None):
    if group_shard_size is None:
        bounds = [rank * count // world for rank in range(world + 1)]
        return [list(range(a, b)) for a, b in zip(bounds, bounds[1:])]
    shards = [[] for _ in range(world)]
    for start in range(0, count, group_shard_size):
        rank = (start // group_shard_size) % world
        shards[rank].extend(range(start, min(start + group_shard_size, count)))
    return shards


def task_on_replica(task, rank):
    if not task.agent or not task.agent.get("replica_urls"):
        return task
    urls = [task.agent["url"], *task.agent["replica_urls"]]
    return replace(task, agent={**task.agent, "url": urls[rank % len(urls)]})


class CollectiveRollouts:
    def __init__(
        self, mesh, model, tokenizer, template_date, evaluation_weights=nullcontext
    ):
        self.evaluation_weights = evaluation_weights
        self.mesh = mesh
        self.model = model
        self.tokenizer = tokenizer
        self.replica_metrics = []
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

    def replicated_rollout(self, batch, spec, seed):
        """Run independent EnvScaler episodes on each gathered live policy replica."""
        mesh = self.mesh
        width = spec["samples_per_prompt"]
        if mesh.rank == 0:
            tasks = [task for _, task in batch for _ in range(width)]
            indices_by_rank = episode_shards(
                len(tasks), mesh.world, spec.get("rollout_group_shard_size")
            )
            shards = [(ids, [tasks[i] for i in ids]) for ids in indices_by_rank]
        else:
            shards = None
        episode_indices, tasks = mesh.scatter(shards)
        tasks = [task_on_replica(task, mesh.rank) for task in tasks]

        def local_rollouts(check_cancelled):
            metrics = {"environment_phase_seconds": 0.0, "episodes": len(tasks)}
            if not tasks:
                return [], metrics
            stops = list(
                dict.fromkeys(
                    [
                        *(self.adapter.stops if self.adapter else []),
                        *eos_ids(self.model, self.tokenizer, spec.get("rollout_action_format")),
                    ]
                )
            )
            sampler = partial(
                sample, synced_gpus=False, stops=stops, share_prefill=True
            )
            if spec.get("rollout_decode") in {"cuda_graph", "cuda_graph_pipelined"}:
                from .posttrain_graph_decode import GraphSampler

                sampler = GraphSampler.from_stage(stops, spec)
            started = perf_counter()
            items = rollout(
                self.model,
                self.tokenizer,
                tasks,
                spec,
                temperature=spec["temperature"],
                seed=seed,
                group_size=width,
                episode_indices=episode_indices,
                timings=metrics,
                check_cancelled=check_cancelled,
                adapter=self.adapter,
                sampler=sampler,
            )
            metrics["local_rollout_seconds"] = perf_counter() - started
            # Native session handles and Harmony tool schemas are rank-local.
            for item in items:
                item.session = None
                item.tools = {}
                item.recent = []
            if hasattr(sampler, "metrics"):
                metrics.update(sampler.metrics)
            return items, metrics

        results = mesh.gather(mesh.live_rollouts(local_rollouts))
        if mesh.rank == 0:
            self.replica_metrics = [metrics for _, metrics in results]
            ordered = [None] * (len(batch) * width)
            for ids, (items, _) in zip(indices_by_rank, results, strict=True):
                for index, item in zip(ids, items, strict=True):
                    ordered[index] = item
            return ordered
        return None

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

    def evaluate_resident_replicas(self, recipe, sources, phase):
        """Run each held-out case on one resident greedy policy, preserving its ordinal."""
        mesh = self.mesh
        self.model.eval()
        action_format = recipe.stages[0].get("rollout_action_format", "json")
        stops = list(
            dict.fromkeys(
                [
                    *(self.adapter.stops if self.adapter else []),
                    *eos_ids(self.model, self.tokenizer, action_format),
                ]
            )
        )
        sampler = partial(
            sample, synced_gpus=False, stops=stops, prefill_chunk_size=128
        )
        metrics = {}
        for name, spec in recipe.evaluations.items():

            def select_cases():
                cases = [
                    sources[name][i]
                    for i in range(min(spec["limit"], len(sources[name])))
                ]
                print(
                    json.dumps(
                        dict(
                            event="evaluation_started",
                            phase=phase,
                            dataset=name,
                            count=len(cases),
                        )
                    ),
                    flush=True,
                )
                return cases

            tasks = mesh.root(select_cases)
            indices = list(range(mesh.rank, len(tasks), mesh.world))

            def score(check_cancelled):
                local = [tasks[i] for i in indices]
                rows = rollout(
                    self.model,
                    self.tokenizer,
                    local,
                    dict(spec, rollout_batch_size=1, agent_rollout_batch_size=1, rollout_action_format=action_format),
                    temperature=0,
                    seed=recipe.seed,
                    episode_indices=indices,
                    adapter=self.adapter,
                    sampler=sampler,
                    check_cancelled=check_cancelled,
                )
                return [
                    (i, (item.task.key, item.reward, item.truncated, sum(item.mask)))
                    for i, item in zip(indices, rows, strict=True)
                ]

            score_shards = mesh.gather(mesh.live_rollouts(score))

            def report():
                ordered = [
                    row
                    for _, row in sorted(
                        entry for shard in score_shards for entry in shard
                    )
                ]
                result = evaluation_metrics(ordered)
                if result["task_ids"] != [task.key for task in tasks]:
                    raise ValueError(
                        "Held-out replicas returned different cases or case order"
                    )
                print(
                    json.dumps(
                        dict(
                            event="evaluation_finished",
                            phase=phase,
                            dataset=name,
                            count=len(ordered),
                            successes=result["successes"],
                            mean_reward=result["mean_reward"],
                        )
                    ),
                    flush=True,
                )
                return result

            metrics[name] = mesh.root(report)
        return metrics

    def evaluate(self, recipe, sources, phase):
        rollout_fn = self.rollout
        if (
            self.model.config.model_type == "apertus1p5_text"
            and len(recipe.stages) == 1
            and recipe.stages[0].get("rollout_backend") == "replicated_envscaler"
        ):

            def rollout_fn(model, tokenizer, tasks, spec, **kwargs):
                spec = dict(
                    spec,
                    agent_rollout_batch_size=min(
                        spec["rollout_batch_size"], self.mesh.world
                    ),
                    rollout_action_format=recipe.stages[0].get(
                        "rollout_action_format", "json"
                    ),
                )
                return self.rollout(model, tokenizer, tasks, spec, **kwargs)

        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        try:
            devices = [self.model.device] if self.model.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), self.evaluation_weights():
                if (
                    len(recipe.stages) == 1
                    and (
                        (
                            self.model.config.model_type == "gpt_oss"
                            and recipe.stages[0].get("rollout_backend")
                            == "replicated_envscaler"
                        )
                        or (
                            self.model.config.model_type in GEMMA_TEXT
                            and recipe.stages[0].get("rollout_backend")
                            == "tensor_parallel_envscaler"
                        )
                    )
                    and all(
                        recipe.datasets[k]["kind"] == "envscaler"
                        for k in recipe.evaluations
                    )
                ):
                    return self.evaluate_resident_replicas(recipe, sources, phase)
                return self.serve(
                    partial(
                        evaluate_cases,
                        self.model,
                        self.tokenizer,
                        recipe,
                        sources,
                        phase,
                        rollout_fn=rollout_fn,
                        sft_fn=self.request_supervised,
                    )
                )
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)


def evaluate_immutable_parent(
    mesh, recipe, sources, tokenizer, template_date, contract, device
):
    """Evaluate the original parent after training in a separately loaded policy."""
    parent = recipe.model["checkpoint"]
    specs = {name: recipe.datasets[name] for name in recipe.evaluations}

    def verify_host():
        if base_identity(parent) != contract["base"]:
            raise ValueError(
                "Original parent differs from the committed training identity"
            )
        for name, spec in specs.items():
            if source_identity(spec) != contract["datasets"][name]:
                raise ValueError(f"Evaluation data changed: {name}")
        workers = environment_contracts(specs)
        if any(
            contract["environment_workers"].get(url) != info
            for url, info in workers.items()
        ):
            raise ValueError(
                "Evaluation worker differs from the committed training identity"
            )

    mesh.on_hosts(verify_host)
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model = mesh.all(load_frozen_evaluation_parent, parent, device)
        sampler = CollectiveRollouts(mesh, model, tokenizer, template_date)
        return sampler.evaluate(recipe, sources, "initial")


def sft_plan(batch, spec, world):
    counts = {}
    targets = 0
    for source, row in batch:
        if len(row.tokens) > spec["context"]:
            raise ValueError(
                f"SFT example {source}/{row.key} exceeds configured context"
            )
        count = sum(label != IGNORE for label in row.labels[1:])
        metrics = counts.setdefault(source, Counter())
        metrics.update(examples=1, input_tokens=len(row.tokens), target_tokens=count)
        targets += count
    width = spec["micro_batch_size"]
    ordered = sorted(batch, key=lambda pair: len(pair[1].tokens), reverse=True)
    local = [
        list(
            sft_minibatches(
                ordered[i::world], width, spec["context"], example=lambda pair: pair[1]
            )
        )
        for i in range(world)
    ]
    if not targets:
        raise ValueError("Supervised batch has no next-token labels")
    longest_pack = max(
        sum(len(row.tokens) for _, row in pack) for rank in local for pack in rank
    )
    return (
        targets,
        counts,
        {"max_pack_tokens": longest_pack},
        sum(item["input_tokens"] for item in counts.values()),
    ), local


def rl_plan(batch, trajectories, spec, world):
    width = spec["samples_per_prompt"]
    tokens, counts = rollout_statistics(batch, trajectories, width)
    advantages = group_advantages([item.reward for item in trajectories], width)
    weighted = list(zip(trajectories, advantages, strict=True))
    if spec.get("rollout_backend") in {
        "replicated_envscaler",
        "tensor_parallel_envscaler",
        "expert_parallel_envscaler",
        "vllm_envscaler",
    }:
        # Group normalization is complete. Spread long transcripts and nonzero
        # advantages across ranks before scoring under the global denominator.
        effective = sorted(
            (pair for pair in weighted if pair[1]),
            key=lambda pair: len(pair[0].tokens),
            reverse=True,
        )
        shards = [effective[i::world] for i in range(world)]
    else:
        groups = list(slices(weighted, width))
        shards = [
            [pair for group in groups[i::world] for pair in group if pair[1]]
            for i in range(world)
        ]

    def scoring_row(pair):
        item, advantage = pair
        task = Task(item.task.key, [], agent=item.task.agent)
        return replace(item, task=task, tools={}, session=None, recent=[]), advantage

    if spec.get("score_best_fit"):
        # Pack globally before rank assignment so spare capacity on one rank
        # can absorb a shorter transcript originally generated on another.
        pairs = [scoring_row(pair) for pair in weighted if pair[1]]
        local = [rl_minibatches(pairs, spec)]
    else:
        local = [
            rl_minibatches([scoring_row(pair) for pair in shard], spec)
            for shard in shards
        ]
    if spec.get("score_best_fit") or (
        world > 1
        and spec["logprob_backend"] == "packed"
        and spec.get("rollout_backend")
        in {"tensor_parallel_envscaler", "vllm_envscaler"}
    ):
        packs = sorted(
            (pack for shard in local for pack in shard),
            key=lambda pack: sum(len(item.tokens) for item, _ in pack),
            reverse=True,
        )
        local = [packs[i::world] for i in range(world)]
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


@contextmanager
def cached_scoring_weights(engine, limit):
    """Hold unchanged ZeRO views across backward rounds up to a per-GPU byte limit."""
    if not limit:
        yield
        return

    # ZeRO releases a fetched BF16 view after its last active consumer. Module
    # IDs are nonnegative. This extra consumer lasts for one scoring epoch.
    consumer = -1
    retained = []
    for param in engine.module.parameters():
        size = param.ds_numel * param.element_size()
        if param.dtype == torch.bfloat16 and size <= limit:
            if consumer in param.ds_active_sub_modules:
                raise RuntimeError("Scoring weight cache is already active")
            retained.append(param)
            limit -= size
    try:
        for param in retained:
            param.ds_active_sub_modules.add(consumer)
        yield
    finally:
        for param in retained:
            param.ds_active_sub_modules.discard(consumer)
        if retained:
            engine.optimizer.parameter_offload.partition_all_parameters()


def update(engine, mesh, tokenizer, stage, minibatches, info):
    tokens, counts, reasons, update_tokens, iterations, dummy_token = info
    rl = stage["kind"] == "rl"
    model = engine.module
    losses, norms = [], []
    backward_seconds = optimizer_seconds = 0.0
    packed_rl = rl and stage["logprob_backend"] == "packed"
    with (
        sft_attention(
            model,
            fused_loss=not rl,
            fused_global_backward=stage.get("fused_global_backward", False),
        )
        if iterations and (not rl or packed_rl)
        else nullcontext()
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
                with cached_scoring_weights(
                    engine, stage.get("score_weight_cache_bytes", 0)
                ):
                    for index in range(iterations):
                        engine.set_gradient_accumulation_boundary(
                            index == iterations - 1
                        )
                        if index >= len(minibatches):
                            if packed_rl:
                                objective = sft_nll(
                                    model,
                                    tokenizer,
                                    [],
                                    forward=engine,
                                    dummy_token=dummy_token,
                                ).sum()
                            elif rl:
                                objective = (
                                    dummy_logps(
                                        model, tokenizer, dummy_token, engine
                                    ).sum()
                                    * 0
                                )
                            else:
                                objective = sft_loss_sum(
                                    model,
                                    tokenizer,
                                    [],
                                    forward=engine,
                                    dummy_token=dummy_token,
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
                            objective = sft_loss_sum(
                                model, tokenizer, rows, forward=engine
                            )
                        engine.backward(
                            objective * (mesh.world / tokens), scale_wrt_gas=False
                        )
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


def checkpoint_paths(engine, folder, tag, rank):
    return [
        Path(engine._get_zero_ckpt_name(str(folder), tag)),
        Path(engine._get_ckpt_name(str(folder), tag)),
        folder / tag / f"rng-{rank}.pt",
    ]


@contextmanager
def node_local_restore(engine, mesh, receipts):
    """Supply the committed global filename inventory to rigid ZeRO-3 restore."""
    if not mesh.node_local_output:
        yield
        return
    from unittest.mock import patch

    def names(load_dir, tag, bf16_mode):
        if (
            engine.loaded_checkpoint_dp_world_size != mesh.world
            or engine.zero_elastic_checkpoint()
        ):
            raise ValueError(
                "Node-local optimizer restore requires its original ZeRO world"
            )
        paths = engine._get_mp_rank_zero_checkpoint_names(
            load_dir, tag, engine.checkpoint_mp_rank, mesh.world, bf16_mode
        )
        return paths if all(Path(p).name in receipts for p in paths) else None

    # DeepSpeed checks existence of all world shards, then reads only the local
    # rank. All owners have already validated their actual files and digests.
    with patch.object(engine, "_get_all_zero_checkpoint_names", names):
        yield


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
    pending=None,
):
    start = perf_counter()
    previous = state.get("tag")
    tag = mesh.root(lambda: "step-" + uuid.uuid4().hex)
    folder = mesh.shard_root(path) / "zero-shards"
    step = state["step"]
    snapshot = None
    if pending is not None:
        if hybrid is not None:
            raise ValueError(
                "Hybrid optimizer placement requires a ZeRO-3 SFT-only recipe"
            )
        snapshot = SnapshotEngine(
            engine.checkpoint_engine,
            engine.optimizer if pending.borrow_optimizer else None,
        )
        engine.checkpoint_engine = snapshot
    try:
        saved = engine.save_checkpoint(str(folder), tag=tag, save_latest=False)
    finally:
        if snapshot is not None:
            engine.checkpoint_engine = snapshot.backend

    def stage_rank():
        if not saved:
            raise OSError(f"DeepSpeed did not save {tag}")
        if snapshot is not None and snapshot.error is not None:
            raise snapshot.error
        files = checkpoint_paths(engine, folder, tag, mesh.rank)
        rng = rng_state()

        def write_rank():
            if snapshot:
                snapshot.write()
            torch.save(rng, files[-1])
            receipts = {file.name: checkpoint_receipt(file) for file in files}
            if hybrid:
                digest = hybrid.save(folder / tag, step, lr)
                payload = folder / tag / f"hybrid-{mesh.rank}.bin"
                metadata = payload.with_suffix(".json")
                receipts[metadata.name] = checkpoint_receipt(metadata)
                receipts[payload.name] = checkpoint_receipt(payload, digest)
            return receipts

        return write_rank

    write_rank = mesh.all(stage_rank)
    state["tag"] = tag

    def record_time():
        peaks = mesh.gather(memory_metrics())
        if entry is not None:
            entry["checkpoint_seconds"] = perf_counter() - start
            if mesh.rank == 0:
                entry["checkpoint_memory_by_rank"] = peaks

    if pending is not None:
        entry["checkpoint_mode"] = "async"
        record_time()
    frozen = deepcopy(state) if pending is not None else state

    def commit_rank(files, control):
        checkpoint_files = control.gather(files)
        if pending is None:
            record_time()

        def sync_shards():
            sync_directory(folder / tag)
            sync_directory(folder)

        if mesh.node_local_output:
            control.on_hosts(sync_shards)

        def commit():
            if mesh.node_local_output:
                frozen["checkpoint_files_by_host"] = [
                    [
                        name
                        for row in checkpoint_files[start : start + mesh.local_world]
                        for name in row
                    ]
                    for start in range(0, mesh.world, mesh.local_world)
                ]
            frozen["checkpoint_files"] = {
                name: receipt
                for rank in checkpoint_files
                for name, receipt in rank.items()
            }
            sync_directory(folder / tag)
            sync_directory(folder)
            publish_state(path, frozen)
            print(
                json.dumps(
                    {
                        "event": "checkpoint_committed",
                        "tag": tag,
                        "step": step,
                        "async": pending is not None,
                        "save_seconds": perf_counter() - start,
                    }
                ),
                flush=True,
            )

        control.root(commit)
        if previous:
            if mesh.node_local_output:
                control.on_hosts(shutil.rmtree, folder / previous)
            else:
                control.root(shutil.rmtree, folder / previous)

    if pending is None:
        commit_rank(mesh.all(write_rank), mesh)
    else:
        pending.submit(write_rank, commit_rank)
        if mesh.rank == 0:
            print(
                json.dumps(
                    {
                        "event": "checkpoint_staged",
                        "step": step,
                        "staging_seconds": entry["checkpoint_seconds"],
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


def finish_export(
    staging, writer, config, tokenizer, generation, stage_report, provenance
):
    writer.finish()
    save_sidecars(staging, config, tokenizer, generation)
    write_json(staging / "report.json", stage_report)
    fingerprint = export_fingerprint(staging)
    write_json(
        staging / "export-provenance.json", {**provenance, "fingerprint": fingerprint}
    )
    for directory, _, files in os.walk(staging, topdown=False):
        for filename in files:
            sync_file(Path(directory) / filename)
        sync_directory(directory)
    return fingerprint


def export_midpoint(
    path, mesh, engine, tokenizer, stage_report, provenance, pending, on_commit
):
    started = perf_counter()
    model = engine.module

    def snapshot_rank():
        shards = []
        for tensor, aliases in checkpoint_tensors(model):
            if isinstance(tensor, torch.nn.Parameter):
                if pending.borrow_optimizer:
                    optimizer = engine.optimizer
                    subgroup, offset, count = optimizer.grad_position[
                        optimizer.get_param_id(tensor)
                    ]
                    master = optimizer.fp32_partitioned_groups_flat[subgroup]
                    value = master.detach().narrow(0, offset, count)
                else:
                    value = tensor.ds_tensor.detach().to("cpu", copy=True).reshape(-1)
                shards.append((aliases[0], tensor.ds_shape, tensor.dtype, value))
            else:
                value = tensor.detach().to("cpu", copy=True) if mesh.rank == 0 else None
                shards.append((aliases[0], None, tensor.dtype, value))
        metadata = (
            deepcopy((model.config, tokenizer, model.generation_config, stage_report))
            if mesh.rank == 0
            else None
        )
        return shards, metadata

    shards, metadata = mesh.all(snapshot_rank)
    io = pending.mesh

    def write():
        # Gather only CPU snapshots, on the writer's Gloo group. The live ZeRO
        # parameters and the trainer's NCCL group are free for the next rollout.
        with ExitStack() as stack:
            staging = io.root(stack.enter_context, new_directory(path))
            writer = TensorWriter(staging, len(shards))
            for name, shape, dtype, value in shards:
                if shape is None:
                    io.root(writer.add, name, value)
                    continue

                # The CPU master is rounded exactly as DeepSpeed rounds its
                # live BF16 partition after Adam. Materialize one tensor at a time.
                value = io.all(lambda: value.to(dtype))

                def allocate():
                    if io.rank == 0:
                        return torch.empty((io.world, value.numel()), dtype=value.dtype)

                full = io.all(allocate)
                parts = (
                    list(full.view(torch.uint8).unbind(0)) if full is not None else None
                )
                dist.gather(value.view(torch.uint8), parts, dst=0, group=io.control)

                def write_parameter():
                    writer.add(name, full.flatten()[: shape.numel()].view(shape))

                io.root(write_parameter)
            shards.clear()

            def commit():
                fingerprint = finish_export(staging, writer, *metadata, provenance)
                stack.close()
                sync_directory(path.parent)
                sync_directory(path.parent.parent)
                return fingerprint

            return io.root(commit)

    def publish_export(fingerprint, control):
        def commit():
            on_commit(fingerprint)
            print(
                json.dumps(
                    {
                        "event": "portable_export_committed",
                        "path": str(path),
                        "elapsed_seconds": perf_counter() - started,
                    }
                ),
                flush=True,
            )

        control.root(commit)

    pending.submit(write, publish_export)
    if mesh.rank == 0:
        print(
            json.dumps(
                {
                    "event": "portable_export_staged",
                    "path": str(path),
                    "staging_seconds": perf_counter() - started,
                }
            ),
            flush=True,
        )


def export(
    path,
    mesh,
    engine,
    tokenizer,
    stage_report,
    provenance,
    *,
    pending=None,
    on_commit=None,
):
    import deepspeed

    model = engine.module
    if pending is not None:
        export_midpoint(
            path, mesh, engine, tokenizer, stage_report, provenance, pending, on_commit
        )
        return None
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
            mesh.root(writer.add, aliases[0], value)
            del value

        def commit():
            fingerprint = finish_export(
                staging,
                writer,
                model.config,
                tokenizer,
                model.generation_config,
                stage_report,
                provenance,
            )
            stack.close()
            return fingerprint

        return mesh.root(commit)


def run_contract(recipe, world, recorded_workers=None, *, base=None):
    validate_source_counts(recipe.datasets)
    workers = environment_contracts(recipe.datasets, recorded_workers)
    packages = {
        item.metadata["Name"].lower(): item.version for item in metadata.distributions()
    }
    files = Path(__file__).parent
    gradient_files = (
        [files / "grpo_reduction.py"]
        if any(
            stage.get("rl_gradient_reduction")
            in {"bf16_exchange_fp32_sum", "hierarchical_bf16_exchange_fp32_sum"}
            for stage in recipe.stages
        )
        else []
    )
    return {
        "recipe": recipe.digest,
        "world_size": world,
        "base": base if base is not None else base_identity(recipe.model["checkpoint"]),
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
                    *gradient_files,
                    files / "attention.py",
                    files / "gemma_global_attention.py",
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


def gpu_transient_bytes(model, world, bucket_elements, *, prefetch_elements=0):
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
    if prefetch_elements:
        # ZeRO may fetch a whole submodule beyond the requested prefetch bucket
        # and keep the previous FP32 reduce-scatter in flight on a side stream.
        gpu_transient += 4 * (prefetch_elements + module_gather) + max(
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
    async_rl=False,
    writes_checkpoints=True,
    share_cpu_grad=False,
    score_weight_cache_bytes=0,
    rl_host_gradient_cache_bytes=0,
    hierarchical_gradients=False,
):
    if not writes_checkpoints and (needs_restore or committed_bytes or extra_exports):
        raise ValueError("A resume or export requires checkpoint workspace")
    zero = config["zero_optimization"]
    ratio = zero["offload_optimizer"]["ratio"]

    def inspect_layout():
        with torch.device("meta"):
            model = construct_sharded_model(read_config(source))
        layout = planned_layout(model, mesh.world, zero["sub_group_size"], ratio)
        largest, transient = gpu_transient_bytes(
            model,
            mesh.world,
            zero["reduce_bucket_size"],
            prefetch_elements=zero.get("stage3_prefetch_bucket_size", 0),
        )
        return layout, largest, transient

    layout, largest, gpu_transient = mesh.root(inspect_layout)
    devices = mesh.host_gather(mesh.all(device_resources))

    def check():
        host = host_resources(mesh.shard_root(path))
        cpu = sum(group["elements"] for group in layout if group["placement"] == "cpu")
        gpu = sum(group["elements"] for group in layout if group["placement"] == "gpu")
        if ratio < 1 and (not cpu or not gpu):
            raise ValueError("Hybrid requires both CPU and GPU optimizer subgroups")
        total = cpu + gpu
        if share_cpu_grad and (ratio != 1 or gpu):
            raise ValueError("Shared gradients require full CPU optimizer offload")
        host_bytes = mesh.local_world * (
            4 * total + (12 if share_cpu_grad else 16) * cpu
        )
        gpu_bytes = 2 * total + 16 * gpu
        cpu_shards = zero.get("offload_param", {}).get("device") == "cpu"
        if cpu_shards:
            host_bytes += mesh.local_world * 2 * total
            gpu_bytes -= 2 * total
        storage_ranks = mesh.local_world if mesh.node_local_output else mesh.world
        checkpoint_bytes = storage_ranks * 12 * total
        # New checkpoint coexists with the committed one. Include the portable export
        # and room for serial native restore and CPU-side tensor/gather buffers.
        scratch = max(checkpoint_bytes, 2 * checkpoint_bytes - committed_bytes) + (
            (1 + extra_exports) * mesh.world * 2 * total
            if not mesh.node_local_output or mesh.host_index == 0
            else 0
        )
        simultaneous_restores = mesh.local_world if mesh.host_count > 1 else 1
        host_peak = host_bytes + max(
            2 * largest, 12 * total * simultaneous_restores if needs_restore else 0
        )
        if async_rl and writes_checkpoints and not share_cpu_grad:
            host_peak += 12 * total * mesh.local_world + (
                2 * total * mesh.local_world if extra_exports else 0
            )
        scoring_cache = min(score_weight_cache_bytes, 2 * total * mesh.world)
        gpu_floor = gpu_bytes + gpu_transient + scoring_cache
        if hierarchical_gradients:
            from .grpo_reduction import WIRE_BYTES

            # Two BF16 communication stripes plus an FP32 partial, conversion
            # scratch and the output shard. Local ranks share no device memory.
            gpu_floor += 2 * WIRE_BYTES + 6 * WIRE_BYTES // mesh.local_world
        if rl_host_gradient_cache_bytes:
            from .grpo_reduction import WIRE_BYTES

            host_peak += mesh.local_world * (
                min(rl_host_gradient_cache_bytes, 4 * total * mesh.world)
                + 2 * WIRE_BYTES
            )
            gpu_floor += 2 * WIRE_BYTES
        large = total * mesh.world >= 100_000_000_000
        topology = gpu_topology(devices)
        if len(topology) != mesh.local_world:
            raise ValueError("ZeRO-3 ranks must use distinct GPUs")
        if large and not committed_bytes and not mesh.node_local_output:
            scratch = max(scratch, 4_000_000_000_000)
        if not writes_checkpoints:
            scratch = 0
        report = {
            **host,
            "node_rank": mesh.host_index,
            "devices": devices,
            "gpu_topology": topology,
            "subgroups": len(layout),
            "layout_sha256": identity(layout),
            "gpu_optimizer_fraction": gpu / total,
            "host_state_bytes": host_bytes,
            "bf16_parameter_shard_device": "cpu" if cpu_shards else "cuda",
            "gpu_state_bytes_per_rank": gpu_bytes,
            "gpu_collective_bytes_per_rank": gpu_transient,
            "scoring_weight_cache_bytes_per_rank": scoring_cache,
            "host_gradient_cache_limit_per_rank": rl_host_gradient_cache_bytes,
            "zero3_overlap_comm": zero.get("overlap_comm", False),
            "zero3_prefetch_elements": zero.get("stage3_prefetch_bucket_size", 0),
            "host_bytes_required": host_peak,
            "gpu_bytes_required_per_rank": gpu_floor,
            "scratch_bytes_required": scratch,
            "writes_checkpoints": writes_checkpoints,
        }
        print(
            json.dumps(
                {"event": "zero3_preflight", "checkpoint": str(source), **report}
            ),
            flush=True,
        )
        if (
            large
            and ratio < 1
            and (
                mesh.world != 8
                or mesh.local_world != 8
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

    reports = mesh.gather_hosts(mesh.on_hosts(check))

    def summary():
        uuids = [gpu.get("uuid") for report in reports for gpu in report["devices"]]
        if mesh.host_count > 1 and len(set(uuids)) != mesh.world:
            raise ValueError("ZeRO-3 hosts must own distinct GPUs")
        return (
            reports[0]
            if mesh.host_count == 1
            else {"hosts": reports, "world_size": mesh.world}
        )

    return layout, mesh.root(summary)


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
    recipe,
    path,
    mesh,
    resume,
    optimizer_placement,
    sft_cache,
    defer_initial_evaluation=False,
    skip_heldout_evaluations=False,
):
    import deepspeed

    started = perf_counter()
    hierarchical_groups = None
    if any(
        stage.get("rl_gradient_reduction") == "hierarchical_bf16_exchange_fp32_sum"
        for stage in recipe.stages
    ):
        from .grpo_reduction import GradientHierarchy

        hierarchical_groups = mesh.all(GradientHierarchy, mesh.local_world)
    attention_runtime = None
    if any(
        stage["kind"] == "sft" or stage.get("logprob_backend") == "packed"
        for stage in recipe.stages
    ) or any(recipe.datasets[name]["kind"] in SFT_KINDS for name in recipe.evaluations):
        from transformers import AutoConfig

        config = mesh.root(
            AutoConfig.from_pretrained,
            recipe.model["checkpoint"],
            local_files_only=True,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        attention_runtime = packed_attention_runtime(config, device)
        overrides = {
            stage["name"]: packed_attention_runtime(
                config, device, fused_global_backward=True
            )
            for stage in recipe.stages
            if stage.get("fused_global_backward")
        }
        if overrides:
            attention_runtime["stage_overrides"] = overrides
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
    tokenizer = (mesh.root if mesh.node_local_output else mesh.all)(
        load_model_tokenizer, recipe.model
    )
    cached = None

    def resolve_cache():
        nonlocal cached
        if sft_cache is None:
            return None
        manifest, cached = open_cache(recipe, sft_cache, tokenizer)
        return manifest

    cache = mesh.root(resolve_cache)
    replicated_base = (
        replicated_initializer_identity(recipe.model["checkpoint"], mesh)
        if recipe.model.get("replicated_initializer")
        else None
    )
    contract = mesh.root(
        run_contract, recipe, mesh.world, recorded_workers, base=replicated_base
    )
    if mesh.host_count > 1:
        contract["ranks_per_host"] = mesh.local_world
        contract["node_local_output"] = mesh.node_local_output

        def verify_workers():
            if (
                mesh.host_index
                and environment_contracts(recipe.datasets, recorded_workers)
                != contract["environment_workers"]
            ):
                raise ValueError(
                    "Host-local EnvScaler workers differ from the bound contract"
                )

        mesh.on_hosts(verify_workers)
    contract.update(
        tokenizer=mesh.root(tokenizer_identity, tokenizer_directory, tokenizer),
        sft_cache=None if cache is None else identity(cache),
        optimizer_placement=optimizer_placement,
    )
    if release := os.environ.get("GENEALOGY_RL_RELEASE"):
        contract["rl_release"] = release
    if skip_heldout_evaluations:
        if (
            defer_initial_evaluation
            or len(recipe.stages) != 1
            or recipe.stages[0]["kind"] != "rl"
        ):
            raise ValueError(
                "Skipping held-out evaluations requires one RL stage without deferral"
            )
        contract["heldout_evaluations"] = "skipped_by_user"
    if defer_initial_evaluation:
        if mesh.root(read_config, recipe.model["checkpoint"]).model_type not in {
            "apertus1p5_text",
            "gpt_oss",
            *GEMMA_TEXT,
        }:
            raise ValueError(
                "Deferred parent evaluation requires an Apertus, Gemma or GPT-OSS text policy"
            )
        contract["deferred_initial_evaluation"] = True
    if state is not None:
        if state["contract"] != contract:
            raise ValueError("ZeRO-3 resume contract differs")
    else:

        def mark_run():
            marker = {"recipe": recipe.digest}
            if mesh.node_local_output:
                marker["run_id"] = (
                    read_json(owner)["run_id"] if owner.is_file() else uuid.uuid4().hex
                )
            write_json(owner, marker)

        mesh.root(mark_run)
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
            folder = mesh.shard_root(path) / "zero-shards" / state["tag"]
            names = (
                state["checkpoint_files_by_host"][mesh.host_index]
                if mesh.node_local_output
                else state["checkpoint_files"]
            )
            for name in names:
                verify_checkpoint_file(
                    folder / name, state["checkpoint_files"][name], verify_digest=False
                )

    if mesh.node_local_output:
        run_id = mesh.root(lambda: read_json(owner)["run_id"])

        def own_shards():
            here = mesh.shard_root(path)
            if mesh.host_index:
                marker = here / ".zero3-run.json"
                expected = {
                    "recipe": recipe.digest,
                    "run_id": run_id,
                    "node_rank": mesh.host_index,
                }
                if marker.is_file():
                    if read_json(marker) != expected:
                        raise ValueError(
                            "Node-local shards belong to a different training run"
                        )
                elif resume or any(f.name != ".lock" for f in here.iterdir()):
                    raise ValueError("Missing node-local shard ownership record")
                else:
                    write_json(marker, expected)
            check_committed_files()
            clear_uncommitted(here, state, recipe)

        mesh.on_hosts(own_shards)
    else:
        mesh.root(check_committed_files)
        mesh.root(clear_uncommitted, path, state, recipe)
    report = state["report"]
    random.seed(recipe.seed + mesh.rank)
    np.random.seed((recipe.seed + mesh.rank) % 2**32)
    torch.manual_seed(recipe.seed + mesh.rank)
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
        if mesh.host_count > 1:
            # The pinned DeepSpeed serial restore sends past the last local rank
            # on a multi-host world. Parallel rigid restore reads one shard per rank.
            config["zero_optimization"]["pipeline_loading_checkpoint"] = False
        if mesh.node_local_output:
            config["checkpoint"] = {"use_node_local_storage": True}
        milestone_dir = path / "intermediate-checkpoints" / name
        milestones = stage.get("export_at", ())
        interval = stage["checkpoint_every"]
        last = stage["steps"]
        async_rl = stage["kind"] == "rl" and (
            bool(milestones)
            or any(start < step < last for step in stage.get("evaluate_at", ()))
            or bool(interval and ((start // interval) + 1) * interval < last)
        )
        layout, resources = preflight(
            source,
            config,
            path,
            mesh,
            needs_restore=bool(start or state.get("initial_save")),
            async_rl=async_rl,
            share_cpu_grad=optimizer_placement == "cpu_shared_grad",
            score_weight_cache_bytes=stage.get("score_weight_cache_bytes", 0),
            rl_host_gradient_cache_bytes=stage.get("rl_host_gradient_cache_bytes", 0),
            hierarchical_gradients=(
                stage.get("rl_gradient_reduction")
                == "hierarchical_bf16_exchange_fp32_sum"
            ),
            extra_exports=mesh.root(
                lambda: sum(
                    step >= start and not (milestone_dir / f"step-{step:06d}").exists()
                    for step in milestones
                )
            ),
            committed_bytes=(
                mesh.root(
                    lambda: [
                        sum(state["checkpoint_files"][name]["bytes"] for name in names)
                        for names in state.get(
                            "checkpoint_files_by_host", [[]] * mesh.host_count
                        )
                    ]
                )[mesh.host_index]
                if mesh.node_local_output
                else mesh.root(
                    lambda: sum(
                        receipt["bytes"]
                        for receipt in state.get("checkpoint_files", {}).values()
                    )
                )
            ),
        )
        stage_report.setdefault("preflight", resources)
        if stage["kind"] == "sft" or stage.get("logprob_backend") == "packed":
            stage_report.setdefault("packed_attention", attention_runtime)
        replicated = i == 0 and replicated_base is not None
        load_start = perf_counter()
        model = load_sharded(
            source,
            config,
            mesh=mesh,
            activation_checkpointing=recipe.model["activation_checkpointing"],
            replicated=replicated,
        )
        stage_report.setdefault(
            "initializer",
            {
                "source": "replicated" if replicated else "rank_zero",
                "load_seconds": perf_counter() - load_start,
            },
        )
        engine, _, _, _ = deepspeed.initialize(model=model, config=config)
        del model
        writes = (
            CheckpointWrites(
                Mesh(host_groups=False),
                borrow_optimizer=optimizer_placement == "cpu_shared_grad",
            )
            if async_rl
            else None
        )
        try:
            mesh.all(verify_layout, engine, layout)
            gradient_exchange = None
            reduction = stage.get("rl_gradient_reduction")
            if reduction in {
                "bf16_exchange_fp32_sum",
                "hierarchical_bf16_exchange_fp32_sum",
            }:
                from .grpo_reduction import install_owner_gradient_reduction

                hierarchy = (
                    hierarchical_groups
                    if reduction == "hierarchical_bf16_exchange_fp32_sum"
                    else None
                )

                gradient_exchange = mesh.all(
                    partial(
                        install_owner_gradient_reduction,
                        host_cache_bytes=stage.get("rl_host_gradient_cache_bytes", 0),
                        hierarchy=hierarchy,
                    ),
                    engine,
                )
            if optimizer_placement == "cpu_shared_grad":
                from .posttrain_hybrid import share_cpu_gradients

                mesh.all(share_cpu_gradients, engine)
            hybrid = (
                HybridCheckpoint(engine, layout, mesh.rank)
                if optimizer_placement == "hybrid"
                else None
            )
            evaluation_weights = nullcontext
            if (
                recipe.evaluations
                and stage.get("rollout_backend") == "replicated_envscaler"
                and engine.module.config.model_type in {"apertus1p5_text", "gpt_oss"}
            ):
                evaluation_weights = partial(
                    rollout_weight_context, engine, mesh, stage
                )
            elif (
                recipe.evaluations
                and engine.module.config.model_type in GEMMA_TEXT
                and stage.get("rollout_backend") == "tensor_parallel_envscaler"
            ):
                # Each greedy evaluator owns a complete policy and an independent
                # case. Tensor-parallel decoding remains active for training.
                evaluation_weights = partial(
                    rollout_weight_context,
                    engine,
                    mesh,
                    {"rollout_backend": "gathered_transformers"},
                )
            sampler = CollectiveRollouts(
                mesh, engine.module, tokenizer, template_date, evaluation_weights
            )
            if state.get("tag"):
                tag = state["tag"]
                folder = mesh.shard_root(path) / "zero-shards"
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
                    with node_local_restore(engine, mesh, receipts):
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
            if (
                "initial_evaluation" not in report
                and "initial_evaluation_status" not in report
                and not state.get("parent_evaluation_pending")
            ):
                if skip_heldout_evaluations:
                    report["initial_evaluation_status"] = "skipped_by_user"
                elif defer_initial_evaluation:
                    state["parent_evaluation_pending"] = True
                else:
                    report["initial_evaluation"] = sampler.evaluate(
                        recipe, sources, "initial"
                    )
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

            def pause_at_checkpoint(step):
                if (
                    stage["kind"] != "rl"
                    or interval != 1
                    or not mesh.root((path / "PAUSE_AFTER_CHECKPOINT").is_file)
                ):
                    return None
                if writes is not None:
                    writes.finish()

                def receipt():
                    pointer = path / "resume-zero3.json"
                    durable = read_json(pointer)
                    if (durable["stage"], durable["step"], durable["tag"]) != (
                        i,
                        step,
                        state["tag"],
                    ):
                        raise ValueError("Pause requires the committed optimizer step")
                    if step in milestones:
                        key = str(
                            (milestone_dir / f"step-{step:06d}").relative_to(path)
                        )
                        if key not in durable["report"].get("intermediate_exports", {}):
                            raise ValueError(
                                "Pause requires the committed portable milestone"
                            )
                    result = {
                        "event": "paused_after_checkpoint",
                        "stage": name,
                        "step": step,
                        "tag": durable["tag"],
                        "pointer_sha256": checksum(pointer),
                    }
                    print(json.dumps(result), flush=True)
                    return result

                return mesh.root(receipt)

            for step in range(start, stage["steps"]):
                if step in milestones:
                    destination = milestone_dir / f"step-{step:06d}"
                    provenance = {"recipe": recipe.digest, "tag": state["tag"]}
                    fingerprint = mesh.root(
                        committed_export, destination, stage_report, provenance
                    )

                    def record_export(
                        fingerprint, destination=destination, tag=provenance["tag"]
                    ):
                        relative = str(destination.relative_to(path))
                        durable = read_json(path / "resume-zero3.json")
                        if durable["tag"] != tag:
                            raise ValueError(
                                "Intermediate export differs from committed checkpoint"
                            )
                        durable["report"].setdefault("intermediate_exports", {})[
                            relative
                        ] = fingerprint
                        publish_progress(path, durable)

                    if fingerprint is None:
                        fingerprint = export(
                            destination,
                            mesh,
                            engine,
                            tokenizer,
                            stage_report,
                            provenance,
                            pending=writes,
                            on_commit=record_export,
                        )
                    if fingerprint is not None:
                        mesh.root(record_export, fingerprint)
                        if mesh.rank == 0:
                            report.setdefault("intermediate_exports", {})[
                                str(destination.relative_to(path))
                            ] = fingerprint
                pause = pause_at_checkpoint(step)
                if pause is not None:
                    return pause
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

                    seed = (stage_seed + 1) * 1_000_000 + step * stage[
                        "batch_size"
                    ] * width

                    def roll():
                        return sampler.rollout(
                            engine.module,
                            tokenizer,
                            [task for _, task in batch for _ in range(width)],
                            stage,
                            temperature=stage["temperature"],
                            group_size=width,
                            seed=seed,
                        )

                    with rollout_weight_context(engine, mesh, stage):
                        if stage.get("rollout_backend") in {
                            "expert_parallel_envscaler",
                            "tensor_parallel_envscaler",
                        }:
                            from .posttrain_expert_rollout import sharded_rollout

                            trajectories = sharded_rollout(sampler, batch, stage, seed)
                        elif stage.get("rollout_backend") == "vllm_envscaler":
                            from .posttrain_vllm_rollout import paged_rollout

                            trajectories = paged_rollout(sampler, batch, stage, seed)
                        elif stage.get("rollout_backend") == "replicated_envscaler":
                            trajectories = sampler.replicated_rollout(
                                batch, stage, seed
                            )
                        else:
                            # Keep root-local task graders off the control wire.
                            trajectories = None

                            def roll_on_root():
                                nonlocal trajectories
                                trajectories = roll()

                            sampler.serve(roll_on_root)
                    planner = partial(rl_plan, batch, trajectories, stage, mesh.world)
                    elapsed = perf_counter() - began
                    metrics["generation_seconds"] = elapsed
                    if stage.get("rollout_backend") in {
                        "replicated_envscaler",
                        "expert_parallel_envscaler",
                        "tensor_parallel_envscaler",
                        "vllm_envscaler",
                    }:
                        if mesh.rank == 0:
                            metrics["rollout_by_rank"] = sampler.replica_metrics
                    else:
                        metrics["tool_seconds"] = tool_seconds(sampler) - before_tools
                else:
                    planner = partial(sft_plan, batch, stage, mesh.world)
                minibatches, plan = distribute_plan(mesh, planner, lambda: 0)
                if stage["kind"] == "rl":
                    metrics["generated_tokens_per_second"] = plan[0] / elapsed
                if writes is not None:
                    writes.before_update()
                if gradient_exchange is not None:
                    for key in gradient_exchange:
                        gradient_exchange[key] = 0
                metrics.update(
                    update(engine, mesh, tokenizer, stage, minibatches, plan)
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
                rank_memory = memory_metrics()
                if gradient_exchange is not None:
                    rank_memory["rl_gradient_exchange"] = gradient_exchange.copy()
                memory = mesh.gather(rank_memory)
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
                if writes is not None and writes.finish():

                    def read_committed_midpoint():
                        durable = read_json(path / "resume-zero3.json")
                        if durable["tag"] != state["tag"]:
                            raise ValueError("Asynchronous checkpoint tag changed")
                        state["checkpoint_files"] = durable["checkpoint_files"]
                        report.setdefault("intermediate_exports", {}).update(
                            durable["report"].get("intermediate_exports", {})
                        )

                    mesh.root(read_committed_midpoint)
                interval = stage["checkpoint_every"]
                record["step_seconds_before_checkpoint"] = perf_counter() - step_start
                sync_first = step == 0 and stage.get("sync_first_checkpoint", False)
                if (
                    sync_first
                    or due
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
                        pending=writes if step + 1 < stage["steps"] and not sync_first else None,
                        hybrid=hybrid,
                        lr=lr,
                        publish_state=publish_progress,
                    )
                mesh.root(lambda: print(json.dumps(record), flush=True))

            if not pending_export:
                pause = pause_at_checkpoint(stage["steps"])
                if pause is not None:
                    return pause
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
                if state.get("parent_evaluation_pending"):
                    report["initial_evaluation"] = evaluate_immutable_parent(
                        mesh,
                        recipe,
                        sources,
                        tokenizer,
                        template_date,
                        contract,
                        engine.module.device,
                    )
                    report["initial_evaluation_provenance"] = {
                        "source": "frozen_parent",
                        "parent_identity_sha256": identity(contract["base"]),
                        "recipe_sha256": recipe.digest,
                        "measured_after_step": state["step"],
                    }
                    del state["parent_evaluation_pending"]
                    mesh.root(publish_progress, path, state)
                if skip_heldout_evaluations:
                    stage_report["evaluation_status"] = "skipped_by_user"
                else:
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
                {"recipe": recipe.digest, "tag": state["tag"]},
            )
            finish_stage(i, name, fingerprint)
        finally:
            if writes is not None:
                writes.close()
                dist.destroy_process_group(writes.mesh.control)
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
    node_local_output=False,
    defer_initial_evaluation=False,
    skip_heldout_evaluations=False,
):
    if device != "cuda" or "LOCAL_RANK" not in os.environ:
        raise ValueError("ZeRO-3 requires torchrun with one process per CUDA GPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        timeout=timedelta(minutes=20),
        device_id=torch.device("cuda", local_rank),
    )
    try:
        mesh = Mesh(node_local_output=node_local_output)
        launch = (
            recipe.digest,
            optimizer_placement,
            resume,
            node_local_output,
            defer_initial_evaluation,
            skip_heldout_evaluations,
            os.environ.get("GENEALOGY_RL_RELEASE"),
        )
        expected = mesh.broadcast(launch if mesh.rank == 0 else None)

        def verify_launch():
            if launch != expected:
                raise ValueError(
                    "Ranks differ in recipe, release, placement or resume settings"
                )

        mesh.all(verify_launch)
        if mesh.host_count == 1:
            mesh.node_local_output = False
        path = Path(output).resolve()
        with ExitStack() as stack:

            def lock():
                here = mesh.shard_root(path)
                here.mkdir(parents=True, exist_ok=True)
                file = stack.enter_context((here / ".lock").open("a"))
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

            if mesh.node_local_output:
                mesh.on_hosts(lock)
            else:
                mesh.root(lock)
                mesh.verify_shared_output(path)
            return run_locked(
                recipe,
                path,
                mesh,
                resume,
                optimizer_placement,
                sft_cache,
                defer_initial_evaluation,
                skip_heldout_evaluations,
            )
    finally:
        dist.destroy_process_group()
