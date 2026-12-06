"""Compute the global clip norm over unique shards and update full-precision masters."""

import torch
import torch.distributed as dist

from .master_stream import StreamMasters
from .sharded_adam import ReplicaAdamW


class GemmaAdamW:
    def __init__(self, model, replicated, mesh, placement, *, shard_optimizer=False):
        self.model = model
        self.replicated = replicated
        self.mesh = mesh
        if placement not in ("cpu", "gpu") or (shard_optimizer and placement != "gpu"):
            raise ValueError(
                "Replica-sharded Gemma AdamW needs GPU optimizer placement"
            )
        self.sharded = (
            ReplicaAdamW(model.parameters(), replicated, mesh)
            if shard_optimizer
            else None
        )
        self.gradients = (
            self.sharded.gradients
            if self.sharded
            else {
                p: torch.empty_like(p, dtype=torch.float32) for p in model.parameters()
            }
        )
        for layer in model.base_model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            for linear in (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.o_proj,
                mlp.gate_proj,
                mlp.up_proj,
                mlp.down_proj,
            ):
                if linear is not None:
                    linear.weight._gemma_gradient = self.gradients[linear.weight]
        self.masters = {}
        for p, gradient in self.gradients.items():
            if placement == "cpu":
                master = torch.empty(p.shape, dtype=torch.float32, pin_memory=True)
                master.copy_(p.detach())
                self.masters[p] = master
            elif self.sharded is None:
                self.masters[p] = torch.nn.Parameter(p.detach().float())

            def accumulate(w, destination=gradient):
                if (
                    w.grad is None
                    and getattr(w, "_gemma_gradient", None) is destination
                ):
                    return
                destination.add_(w.grad)
                w.grad = None

            p.register_post_accumulate_grad_hook(accumulate)
        self.stream = (
            StreamMasters(self.masters.items()) if placement == "cpu" else None
        )
        self.optimizer = (
            None
            if self.stream or self.sharded
            else torch.optim.AdamW(list(self.masters.values()), fused=True)
        )
        layers = model.base_model.layers
        self.tracked = {
            "first_query": layers[0].self_attn.q_proj.weight,
            "middle_gate": layers[len(layers) // 2].mlp.gate_proj.weight,
            "last_query": layers[-1].self_attn.q_proj.weight,
            "tied_head": model.lm_head.weight,
        }

    def zero(self):
        torch._foreach_zero_(list(self.gradients.values()))

    @torch.no_grad()
    def step(self, loss_scale, lr, weight_decay, max_grad_norm):
        for p in self.gradients:
            if hasattr(p, "_gemma_fp8_cache"):
                del p._gemma_fp8_cache
        gradients = list(self.gradients.values())
        torch._foreach_mul_(gradients, 1.0 / loss_scale)
        samples = [
            p.view(-1)[:: max(1, p.numel() // 4096)] for p in self.tracked.values()
        ]
        query = self.tracked["first_query"]
        stride = max(1, query.numel() // 4096)
        master_sample = (
            self.sharded.master_sample(query, stride)
            if self.sharded
            else self.masters[query].view(-1)[::stride]
        )
        before = [sample.clone() for sample in samples]
        master_before = master_sample.clone()
        if self.sharded:
            norm = self.sharded.update(lr, weight_decay, max_grad_norm)
        else:
            norm = self.unsharded_update(gradients, lr, weight_decay, max_grad_norm)
        delta = (
            (master_sample - master_before).abs().max().to(query.device)
            if master_sample.numel()
            else query.new_zeros((), dtype=torch.float32)
        )
        changed = torch.stack(
            [(sample != old).sum() for sample, old in zip(samples, before, strict=True)]
        )
        dist.all_reduce(
            delta,
            op=dist.ReduceOp.MAX,
            group=None if self.sharded else self.mesh.tensor_group,
        )
        dist.all_reduce(changed, group=self.mesh.tensor_group)
        counts = dict(zip(self.tracked, changed.tolist(), strict=True))
        return dict(
            grad_norm=norm.item(),
            query_master_max_delta=delta.item(),
            bf16_query_samples_changed=counts["first_query"],
            bf16_parameter_samples_changed=counts,
        )

    def unsharded_update(self, gradients, lr, weight_decay, max_grad_norm):
        if self.mesh.replica_group is not None:
            for g in gradients:
                dist.all_reduce(g, group=self.mesh.replica_group)
        for p, g in self.gradients.items():
            if p in self.replicated:
                dist.all_reduce(g, group=self.mesh.tensor_group)
        canonical = [
            g
            for p, g in self.gradients.items()
            if self.mesh.tensor_rank == 0 or p not in self.replicated
        ]
        squared_norm = torch.stack(torch._foreach_norm(canonical)).square().sum()
        dist.all_reduce(squared_norm, group=self.mesh.tensor_group)
        norm = squared_norm.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite Gemma gradient norm")
        clip = (max_grad_norm / (norm + 1e-6)).clamp(max=1)
        torch._foreach_mul_(gradients, clip)
        if self.stream:
            self.stream.step(self.gradients, lr=lr, weight_decay=weight_decay)
        else:
            for p, master in self.masters.items():
                master.grad = self.gradients[p]
            for group in self.optimizer.param_groups:
                group.update(lr=lr, weight_decay=weight_decay)
            self.optimizer.step()
            for p, master in self.masters.items():
                p.copy_(master)
        return norm
