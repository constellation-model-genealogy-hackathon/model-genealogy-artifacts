"""BF16 EnvScaler decoding on live ZeRO expert partitions."""

from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter
from types import MethodType

import torch
import torch.distributed as dist
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

from .posttrain_decode_experts import routed_outputs
from .posttrain_graph_decode import GraphSampler
from .posttrain_rollouts import eos_ids, rollout
from .posttrain_tensor_rollout import replica_matrix_partition


def expert_partitions(model, rank, world, *, trainer_world=None):
    """A ZeRO flat partition is an exact contiguous range of expert IDs."""
    if model.config.model_type != "gpt_oss" or world < 2:
        raise ValueError("Expert-parallel rollout requires distributed GPT-OSS")
    experts = model.config.num_local_experts
    shards = world if trainer_world is None else trainer_world
    if experts % shards or shards % world:
        raise ValueError("The expert count must divide evenly across rollout ranks")
    modules = []
    for layer in model.model.layers:
        module = layer.mlp.experts
        if not isinstance(module, GptOssExperts):
            raise ValueError("Unexpected GPT-OSS expert implementation")
        views = []
        for param in module.parameters(recurse=False):
            shape = param.ds_shape
            shard = param.ds_tensor
            if (
                shape[0] != experts
                or shard.dtype != torch.bfloat16
                or (trainer_world is None and not shard.is_cuda)
                or not shard.is_contiguous()
                or shard.numel() * shards != param.ds_numel
            ):
                raise ValueError("Expected a contiguous BF16 ZeRO expert partition")
            views.append((param, shard.view(experts // shards, *shape[1:])))
        if len(views) != 4:
            raise ValueError("Expected both GPT-OSS expert projections and biases")
        modules.append((module, views))
    expert_ids = {id(param) for _, views in modules for param, _ in views}
    shared = [p for p in model.parameters() if id(p) not in expert_ids]
    return modules, shared, rank * (experts // world)


def prefill_routes(module, hidden, indices, scores, first_expert):
    """Group only the locally owned prompt rows for the native BF16 GEMMs."""
    top_k = indices.size(1)
    expert_ids = indices.flatten() - first_expert
    experts = module.gate_up_proj.size(0)
    slots = ((expert_ids >= 0) & (expert_ids < experts)).nonzero().flatten()
    routes = hidden.new_zeros((indices.numel(), hidden.size(-1)), dtype=scores.dtype)
    if slots.numel():
        ids, order = expert_ids[slots].sort()
        slots = slots[order]
        ends = torch.searchsorted(
            ids, torch.arange(experts, device=ids.device), right=True
        ).int()
        selected = hidden[slots // top_k]
        up = torch.nn.functional.grouped_mm(selected, module.gate_up_proj, offs=ends)
        up.add_(module.gate_up_proj_bias[ids])
        down = torch.nn.functional.grouped_mm(
            module._apply_gate(up), module.down_proj, offs=ends
        )
        down.add_(module.down_proj_bias[ids])
        routes.index_copy_(0, slots, down * scores.flatten()[slots, None])
    return routes.view(hidden.size(0), top_k, hidden.size(-1))


def parallel_forward(
    module, hidden, router_indices, routing_weights, first_expert, group=None
):
    dispatch = (
        routed_outputs
        if module.config._experts_implementation == "genealogy_graph_experts"
        else prefill_routes
    )
    routes = dispatch(module, hidden, router_indices, routing_weights, first_expert)
    # Each slot has exactly one owner. Sum the four restored slots in native
    # router order on every rank, including when some experts have no tokens.
    dist.all_reduce(routes, group=group)
    return routes.sum(1).to(hidden.dtype)


@contextmanager
def expert_views(modules, first_expert, *, group=None, replica_size=None, device=None):
    with ExitStack() as restore, torch.no_grad():
        for module, views in modules:
            for param, view in views:
                restore.callback(setattr, param, "data", param.data)
                if replica_size is not None:
                    fragment = view.reshape(view.shape[0], -1).to(device)
                    merged = replica_matrix_partition(
                        fragment,
                        0,
                        dist.get_rank(),
                        dist.get_world_size(),
                        replica_size,
                    )
                    view = merged.reshape(-1, *view.shape[1:])
                param.data = view
            if "forward" in vars(module):
                restore.callback(setattr, module, "forward", vars(module)["forward"])
            else:
                restore.callback(delattr, module, "forward")
            module.forward = MethodType(
                partial(parallel_forward, first_expert=first_expert, group=group),
                module,
            )
        yield


class ModelParallelSampler(GraphSampler):
    def __init__(self, mesh, stops, spec, *, replicas=None, data_group=None):
        self.replicas = replicas
        self.source = 0 if replicas is None else mesh.rank - replicas.local_rank
        super().__init__(
            stops,
            pipeline_tools=spec.get("rollout_decode") == "cuda_graph_pipelined",
            lookup_tokens=spec.get("rollout_prompt_lookup_tokens", 0),
            lookup_backend=spec.get("rollout_lookup_backend", "batched"),
            lookup_rows=spec.get("rollout_lookup_rows", 1),
            prefix_batches=spec.get("rollout_prefix_batches", 1),
            bucket_prefill=spec.get("rollout_bucket_prefill", False),
            prefill_chunk_tokens=spec.get("rollout_prefill_chunk_tokens", 512),
            split_sliding=spec.get("rollout_sliding_attention") == "split",
            synchronize_draws=partial(
                dist.broadcast, src=self.source, group=data_group
            ),
            rollout_context=spec.get("context"),
        )
        self.mesh = mesh

    def broadcast_wave(self, wave=None):
        if self.replicas is None:
            return self.mesh.broadcast(wave)
        payload = [wave]
        dist.broadcast_object_list(
            payload, src=self.source, group=self.replicas.host_control
        )
        return payload[0]

    def __call__(self, model, tokenizer, prompts, cap, temperature):
        self.broadcast_wave((prompts, cap, temperature, self.resuming_lookup))
        return super().__call__(model, tokenizer, prompts, cap, temperature)

    def participate(self, model, tokenizer):
        while (wave := self.broadcast_wave()) is not None:
            prompts, cap, temperature, self.resuming_lookup = wave
            super().__call__(model, tokenizer, prompts, cap, temperature)


def sharded_rollout(controller, batch, spec, seed):
    from .posttrain_zero3 import episode_shards, task_on_replica

    mesh, model, tokenizer = controller.mesh, controller.model, controller.tokenizer
    stops = list(
        dict.fromkeys(
            [
                *(controller.adapter.stops if controller.adapter else ()),
                *eos_ids(model, tokenizer, spec.get("rollout_action_format")),
            ]
        )
    )
    width = spec["samples_per_prompt"]
    replica_size = spec.get("rollout_tensor_parallel_size") or spec.get(
        "rollout_expert_parallel_size"
    )
    replicas, data_group = (
        mesh.native_tensor_group(replica_size) if replica_size else (None, None)
    )
    local_rank = replicas.local_rank if replicas is not None else mesh.rank
    sampler = ModelParallelSampler(
        mesh, stops, spec, replicas=replicas, data_group=data_group
    )
    if mesh.rank == 0:
        tasks = [task for _, task in batch for _ in range(width)]
        ids = list(range(len(tasks)))
    if replicas is not None:
        shards = None
        if mesh.rank == 0:
            per_replica = episode_shards(
                len(tasks), replicas.host_count, spec.get("rollout_group_shard_size")
            )
            shards = [(index, [tasks[i] for i in index]) for index in per_replica]
        local = replicas.scatter_hosts(shards)
        if local_rank == 0:
            ids, tasks = local
    model.eval()

    def run(check_cancelled=None):
        if local_rank:
            sampler.participate(model, tokenizer)
            return None
        try:
            assigned = [
                task_on_replica(task, i // width)
                for i, task in zip(ids, tasks, strict=True)
            ]
            metrics = {
                "environment_phase_seconds": 0.0,
                "episodes": len(tasks),
            }
            if spec["rollout_backend"] == "expert_parallel_envscaler":
                metrics.update(
                    expert_parallel_world=replica_size or mesh.world,
                    expert_prefill_backend="torch_grouped_mm",
                    expert_decode_backend="triton_cuda_graph",
                )
            else:
                metrics.update(
                    tensor_parallel_world=replica_size or mesh.world,
                    tensor_parallel_reduction="fp32_nccl",
                )
            started = perf_counter()
            items = rollout(
                model,
                tokenizer,
                assigned,
                spec,
                temperature=spec["temperature"],
                seed=seed,
                group_size=width,
                episode_indices=ids,
                check_cancelled=check_cancelled,
                timings=metrics,
                adapter=controller.adapter,
                sampler=sampler,
            )
            metrics["local_rollout_seconds"] = perf_counter() - started
            metrics.update(sampler.metrics)
            if replicas is None:
                controller.replica_metrics = [metrics]
                return items
            for item in items:
                item.session = None
                item.tools = {}
                item.recent = []
            return ids, items, metrics
        finally:
            sampler.broadcast_wave(None)

    if replicas is None:
        return mesh.all(run)
    results = replicas.gather_hosts(mesh.live_rollouts(run))
    if mesh.rank:
        return None
    ordered = [None] * (len(batch) * width)
    controller.replica_metrics = []
    for indices, items, metrics in results:
        controller.replica_metrics.append(metrics)
        for i, item in zip(indices, items, strict=True):
            ordered[i] = item
    return ordered
