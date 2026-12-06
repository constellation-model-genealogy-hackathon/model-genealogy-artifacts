"""Shard FP32 AdamW and reduce gradients across replicas of each Gemma TP shard."""

import torch
import torch.distributed as dist


class Bucket:
    def __init__(self, parameters, mesh, replicated, gradients, owners):
        count = sum(p.numel() for p in parameters)
        size = (count + mesh.replicas - 1) // mesh.replicas
        device = parameters[0].device
        # Persistent views avoid flattening the entire model at the update boundary.
        self.weights = parameters[0].new_zeros(mesh.replicas * size)
        self.full_gradient = torch.zeros_like(self.weights, dtype=torch.float32)
        self.offset = mesh.replica * size
        self.replicated = replicated
        cursor = 0
        for p in parameters:
            dst = self.weights[cursor : cursor + p.numel()].view_as(p)
            dst.copy_(p.detach())
            p.data = dst
            gradients[p] = self.full_gradient[cursor : cursor + p.numel()].view_as(p)
            owners[p] = self, cursor
            cursor += p.numel()
        self.master = torch.nn.Parameter(
            self.weights[self.offset : self.offset + size].float()
        )
        self.gradient = torch.empty(size, dtype=torch.float32, device=device)
        self.outgoing = torch.empty(size, dtype=self.weights.dtype, device=device)


class ReplicaAdamW:
    """Each replica owns one contiguous portion of each optimizer bucket."""

    @torch.no_grad()
    def __init__(self, parameters, replicated, mesh, bucket_bytes=64 * 2**20):
        if mesh.replica_group is None:
            raise ValueError("Sharding Gemma AdamW requires at least two data replicas")
        self.mesh = mesh
        self.gradients = {}
        self.owners = {}
        self.buckets = []
        # Separate TP-replicated parameters so the full norm counts each once.
        parameters = list(parameters)
        for shared in (False, True):
            pending = []
            nbytes = 0
            for p in parameters:
                if (p in replicated) != shared:
                    continue
                if pending and nbytes + p.numel() * 4 > bucket_bytes:
                    self.buckets.append(
                        Bucket(pending, mesh, shared, self.gradients, self.owners)
                    )
                    pending, nbytes = [], 0
                pending.append(p)
                nbytes += p.numel() * 4
            if pending:
                self.buckets.append(
                    Bucket(pending, mesh, shared, self.gradients, self.owners)
                )
        self.optimizer = torch.optim.AdamW(
            [b.master for b in self.buckets], fused=self.buckets[0].master.is_cuda
        )

    def master_sample(self, parameter, stride):
        bucket, offset = self.owners[parameter]
        start = max(0, bucket.offset - offset)
        start = (start + stride - 1) // stride * stride
        stop = min(parameter.numel(), bucket.offset + bucket.master.numel() - offset)
        if start >= stop:
            return bucket.master[:0]
        return bucket.master[
            offset + start - bucket.offset : offset + stop - bucket.offset : stride
        ]

    @torch.no_grad()
    def update(self, lr, weight_decay, max_grad_norm):
        m = self.mesh
        for b in self.buckets:
            leader = m.replica * m.size
            if b.replicated:
                dist.reduce(b.full_gradient, dst=leader, group=m.tensor_group)
            if not b.replicated or m.tensor_rank == 0:
                dist.reduce_scatter_tensor(
                    b.gradient, b.full_gradient, group=m.replica_group
                )
            if b.replicated:
                # Give the TP copies identical Adam inputs even when different
                # inter-node communicators select different reduction trees.
                dist.broadcast(b.gradient, src=leader, group=m.tensor_group)
        owned = [
            b.gradient for b in self.buckets if not b.replicated or m.tensor_rank == 0
        ]
        squared = torch.stack(torch._foreach_norm(owned)).square().sum()
        dist.all_reduce(squared)
        norm = squared.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite sharded Gemma gradient norm")
        clip = (max_grad_norm / (norm + 1e-6)).clamp(max=1)
        torch._foreach_mul_([b.gradient for b in self.buckets], clip)
        for b in self.buckets:
            b.master.grad = b.gradient
        for group in self.optimizer.param_groups:
            group.update(lr=lr, weight_decay=weight_decay)
        self.optimizer.step()
        for b in self.buckets:
            b.outgoing.copy_(b.master)
            dist.all_gather_into_tensor(b.weights, b.outgoing, group=m.replica_group)
        return norm
