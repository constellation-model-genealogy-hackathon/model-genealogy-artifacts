"""Single-node BF16 EnvScaler decoding on live ZeRO expert partitions."""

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


def expert_partitions(model, rank, world):
    """A ZeRO flat partition is an exact contiguous range of expert IDs."""
    if model.config.model_type != "gpt_oss" or world < 2:
        raise ValueError("Expert-parallel rollout requires distributed GPT-OSS")
    experts = model.config.num_local_experts
    if experts % world:
        raise ValueError("The expert count must divide evenly across rollout ranks")
    local = experts // world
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
                or not shard.is_cuda
                or not shard.is_contiguous()
                or shard.numel() * world != param.ds_numel
            ):
                raise ValueError("Expected a contiguous BF16 ZeRO expert partition")
            views.append((param, shard.view(local, *shape[1:])))
        if len(views) != 4:
            raise ValueError("Expected both GPT-OSS expert projections and biases")
        modules.append((module, views))
    expert_ids = {id(param) for _, views in modules for param, _ in views}
    shared = [p for p in model.parameters() if id(p) not in expert_ids]
    return modules, shared, rank * local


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


def parallel_forward(module, hidden, router_indices, routing_weights, first_expert):
    dispatch = (
        routed_outputs
        if module.config._experts_implementation == "genealogy_graph_experts"
        else prefill_routes
    )
    routes = dispatch(module, hidden, router_indices, routing_weights, first_expert)
    # Each slot has exactly one owner. Sum the four restored slots in native
    # router order on every rank, including when some experts have no tokens.
    dist.all_reduce(routes)
    return routes.sum(1).to(hidden.dtype)


@contextmanager
def expert_views(modules, first_expert):
    with ExitStack() as restore, torch.no_grad():
        for module, views in modules:
            for param, view in views:
                restore.callback(setattr, param, "data", param.data)
                param.data = view
            if "forward" in vars(module):
                restore.callback(setattr, module, "forward", vars(module)["forward"])
            else:
                restore.callback(delattr, module, "forward")
            module.forward = MethodType(
                partial(parallel_forward, first_expert=first_expert), module
            )
        yield


class ModelParallelSampler(GraphSampler):
    def __init__(self, mesh, stops, spec):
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
            synchronize_draws=partial(dist.broadcast, src=0),
            rollout_context=spec.get("context"),
        )
        self.mesh = mesh

    def __call__(self, model, tokenizer, prompts, cap, temperature):
        self.mesh.broadcast((prompts, cap, temperature, self.resuming_lookup))
        return super().__call__(model, tokenizer, prompts, cap, temperature)

    def participate(self, model, tokenizer):
        while (wave := self.mesh.broadcast()) is not None:
            prompts, cap, temperature, self.resuming_lookup = wave
            super().__call__(model, tokenizer, prompts, cap, temperature)


def sharded_rollout(controller, batch, spec, seed):
    from .posttrain_zero3 import task_on_replica

    mesh, model, tokenizer = controller.mesh, controller.model, controller.tokenizer
    stops = list(
        dict.fromkeys(
            [
                *(controller.adapter.stops if controller.adapter else ()),
                *eos_ids(model, tokenizer),
            ]
        )
    )
    sampler = ModelParallelSampler(mesh, stops, spec)
    model.eval()

    def run():
        if mesh.rank:
            sampler.participate(model, tokenizer)
            return None
        try:
            width = spec["samples_per_prompt"]
            tasks = [task for _, task in batch for _ in range(width)]
            tasks = [task_on_replica(task, i // width) for i, task in enumerate(tasks)]
            metrics = {
                "environment_phase_seconds": 0.0,
                "episodes": len(tasks),
            }
            if spec["rollout_backend"] == "expert_parallel_envscaler":
                metrics.update(
                    expert_parallel_world=mesh.world,
                    expert_prefill_backend="torch_grouped_mm",
                    expert_decode_backend="triton_cuda_graph",
                )
            else:
                metrics.update(
                    tensor_parallel_world=mesh.world,
                    tensor_parallel_reduction="fp32_nccl",
                )
            started = perf_counter()
            items = rollout(
                model,
                tokenizer,
                tasks,
                spec,
                temperature=spec["temperature"],
                seed=seed,
                group_size=width,
                timings=metrics,
                adapter=controller.adapter,
                sampler=sampler,
            )
            metrics["local_rollout_seconds"] = perf_counter() - started
            metrics.update(sampler.metrics)
            controller.replica_metrics = [metrics]
            return items
        finally:
            mesh.broadcast(None)

    return mesh.all(run)
