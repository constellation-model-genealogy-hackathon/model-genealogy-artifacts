"""Sequence-sharded residuals and vocabulary-parallel softcapped training loss."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def gather(x, group=None):
    local = x.squeeze(0).contiguous()
    result = x.new_empty(
        (local.shape[0] * dist.get_world_size(group), *local.shape[1:])
    )
    dist.all_gather_into_tensor(result, local, group=group)
    return result.unsqueeze(0)


def scatter_sum(x, group=None):
    value = x.squeeze(0).contiguous()
    width = dist.get_world_size(group)
    assert value.shape[0] % width == 0
    result = x.new_empty((value.shape[0] // width, *value.shape[1:]))
    dist.reduce_scatter_tensor(result, value, op=dist.ReduceOp.SUM, group=group)
    return result.unsqueeze(0)


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group=None):
        ctx.group = group
        return gather(x, group)

    @staticmethod
    def backward(ctx, dy):
        return (scatter_sum(dy, ctx.group), None)[: len(ctx.needs_input_grad)]


class Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group=None):
        ctx.group = group
        return scatter_sum(x, group)

    @staticmethod
    def backward(ctx, dy):
        return (gather(dy, ctx.group), None)[: len(ctx.needs_input_grad)]


class ColumnProjections(torch.autograd.Function):
    """Retain sequence shards between the forward and weight-gradient GEMMs."""

    @staticmethod
    def forward(ctx, local, group, *weights):
        full = gather(local, group)
        ctx.group = group
        ctx.destinations = [getattr(w, "_gemma_gradient", None) for w in weights]
        # On short packs keeping the gathered input saves the backward all-gather.
        ctx.retained = full.size(1) <= 16384
        ctx.save_for_backward(full if ctx.retained else local, *weights)
        ctx.mark_non_differentiable(full)
        ctx.set_materialize_grads(False)
        ctx.fp8_weights = None
        if getattr(weights[0], "_gemma_fp8_gate_up", False):
            from .fp8 import forward_columns

            values, ctx.fp8_weights = forward_columns(full, weights)
        else:
            values = [F.linear(full, weight) for weight in weights]
        return (full, *values)

    @staticmethod
    def backward(ctx, unused_full_gradient, *upstream):
        saved, *weights = ctx.saved_tensors
        world = dist.get_world_size(ctx.group)
        work = None
        if ctx.retained:
            full = saved.squeeze(0)
        else:
            shard = saved.squeeze(0).contiguous()
            full = shard.new_empty(shard.size(0) * world, shard.size(1))
            work = dist.all_gather_into_tensor(
                full, shard, group=ctx.group, async_op=True
            )
        derivatives = [value.reshape(-1, value.size(-1)) for value in upstream]
        if ctx.fp8_weights is None:
            terms = (
                dy @ w
                for dy, w in zip(reversed(derivatives), reversed(weights), strict=True)
            )
        else:
            from .fp8 import input_gradient

            terms = (
                input_gradient(dy, w)
                for dy, w in zip(
                    reversed(derivatives), reversed(ctx.fp8_weights), strict=True
                )
            )
        dx = next(terms)
        for term in terms:
            dx.add_(term)
        ctx.fp8_weights = None
        local_dx = dx.new_empty(dx.size(0) // world, dx.size(1))
        reduced = dist.reduce_scatter_tensor(
            local_dx, dx.contiguous(), group=ctx.group, async_op=True
        )
        if work is not None:
            work.wait()
        dw = [
            weight_gradient(derivative, full, destination)
            for derivative, destination in zip(
                derivatives, ctx.destinations, strict=True
            )
        ]
        reduced.wait()
        return (local_dx.unsqueeze(0), None, *dw)


def weight_gradient(derivative, hidden, destination):
    if destination is None:
        return derivative.t() @ hidden
    if hidden.dtype == torch.bfloat16 and hidden.is_cuda:
        torch.ops.aten.addmm.dtype_out(
            destination, derivative.t(), hidden, torch.float32, out=destination
        )
    else:
        destination.addmm_(derivative.t().to(destination), hidden.to(destination))
    return None


class RowLinear(torch.autograd.Function):
    """Round the complete row-parallel projection after summing its partial GEMMs."""

    @staticmethod
    def forward(ctx, hidden, weight, group=None):
        ctx.group = group
        ctx.destination = getattr(weight, "_gemma_gradient", None)
        x = hidden.flatten(0, -2)
        if x.dtype == torch.bfloat16 and x.is_cuda:
            partial = torch.mm(x, weight.t(), out_dtype=torch.float32)
        else:
            dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            partial = x.to(dtype) @ weight.t().to(dtype)
        ctx.save_for_backward(x, weight)
        return scatter_sum(partial.unsqueeze(0), group).to(x.dtype)

    @staticmethod
    def backward(ctx, upstream):
        x, weight = ctx.saved_tensors
        dy = gather(upstream, ctx.group).squeeze(0)
        return (
            (dy @ weight).unsqueeze(0),
            weight_gradient(dy, x, ctx.destination),
            None,
        )[: len(ctx.needs_input_grad)]


def vocab_embedding(ids, weight, scale, rank, padding_idx, group=None):
    lo = rank * weight.shape[0]
    local = ids - lo
    owned = (local >= 0) & (local < weight.shape[0])
    sub_ids = local.masked_fill(~owned, 0)
    padding = (
        None
        if padding_idx is None or not lo <= padding_idx < lo + weight.shape[0]
        else padding_idx - lo
    )
    emb = F.embedding(sub_ids, weight, padding)
    return Scatter.apply(emb.masked_fill(~owned.unsqueeze(-1), 0), group) * scale.to(
        emb.dtype
    )


class VocabLoss(torch.autograd.Function):
    """Prepare derivatives once inside forward, bounded by one vocabulary tile."""

    fused_softcap = False

    @staticmethod
    def forward(ctx, hidden, weight, targets, cap, chunk, group=None):
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        dx = torch.empty_like(hidden)
        dw = torch.zeros_like(weight, dtype=dtype)
        total = torch.zeros((), dtype=dtype, device=hidden.device)
        lo, width = dist.get_rank(group) * weight.shape[0], weight.shape[0]
        for start in range(0, len(targets), chunk):
            x = hidden[start : start + chunk]
            labels = targets[start : start + chunk] - lo
            projected = x @ weight.t()
            if VocabLoss.fused_softcap:
                from .softcap import loss_and_grad

                loss, grad = loss_and_grad(projected, labels, cap, group)
                total.add_(loss)
            else:
                raw = projected.to(dtype)
                owned = (labels >= 0) & (labels < width)
                cols = labels.clamp(0, width - 1).unsqueeze(1)
                tanh = (raw / cap).tanh()
                logits = tanh * cap
                local_target = logits.gather(1, cols).squeeze(1).masked_fill(~owned, 0)
                maximum = logits.amax(dim=1)
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
                prob = (logits - maximum[:, None]).exp_()
                stats = torch.stack((prob.sum(1), local_target))
                dist.all_reduce(stats, group=group)
                total.add_((maximum + stats[0].log() - stats[1]).sum())
                prob.div_(stats[0][:, None])
                prob.scatter_add_(1, cols, -owned.to(dtype).unsqueeze(1))
                grad = (prob * (1 - tanh.square())).to(x.dtype)
            dx[start : start + len(x)] = grad @ weight
            if hidden.dtype == torch.bfloat16 and hidden.is_cuda:
                weight_gradient(grad, x, dw)
            else:
                dw.add_(grad.t().to(dtype) @ x.to(dtype))
        ctx.save_for_backward(dx, dw.to(weight.dtype))
        return total

    @staticmethod
    def backward(ctx, upstream):
        dx, dw = ctx.saved_tensors
        return (dx * upstream, dw * upstream, None, None, None, None)[
            : len(ctx.needs_input_grad)
        ]
