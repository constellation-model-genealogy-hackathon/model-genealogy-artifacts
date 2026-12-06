"""Local GPT-OSS experts with grouped GEMMs and segmented bias gradients."""

from types import MethodType

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


class Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, order, inverse):
        ctx.save_for_backward(inverse)
        return data.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, order, inverse, choices):
        ctx.save_for_backward(inverse)
        ctx.choices = choices
        return data.index_select(0, order // choices)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        grad = grad.index_select(0, inverse)
        return grad.reshape(-1, ctx.choices, grad.shape[-1]).sum(1), None, None, None


@triton.jit
def add_bias(
    data,
    bias,
    ids,
    out,
    n,
    dim: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.program_id(1) * block_cols + tl.arange(0, block_cols)
    valid = (row[:, None] < n) & (col[None, :] < dim)
    expert = tl.load(ids + row, mask=row < n, other=0)
    address = row.to(tl.int64)[:, None] * dim + col[None, :]
    x = tl.load(data + address, mask=valid, other=0)
    b = tl.load(bias + expert[:, None] * dim + col[None, :], mask=valid, other=0)
    tl.store(out + address, x + b, mask=valid)


@triton.jit
def bias_partials(
    grad,
    end_offsets,
    partials,
    dim: tl.constexpr,
    partitions: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    expert = tl.program_id(0)
    part = tl.program_id(2)
    col = tl.program_id(1) * cols + tl.arange(0, cols)
    start = tl.load(end_offsets + expert - 1, mask=expert > 0, other=0)
    end = tl.load(end_offsets + expert)
    accum = tl.full((rows, cols), 0, dtype=tl.float32)
    for base in range(start + part * rows, end, partitions * rows):
        row = base + tl.arange(0, rows)
        values = tl.load(
            grad + row.to(tl.int64)[:, None] * dim + col[None, :],
            mask=(row[:, None] < end) & (col[None, :] < dim),
            other=0,
        )
        accum += values.to(tl.float32)
    tl.store(
        partials + (expert * partitions + part) * dim + col,
        tl.sum(accum, axis=0),
        mask=col < dim,
    )


def gpu_bias_gradient(grad, offsets):
    rows, width = grad.shape
    experts = offsets.numel()
    parts = min(32, max(1, triton.cdiv(rows, experts * 32)))
    partials = torch.empty(
        (experts, parts, width), device=grad.device, dtype=torch.float32
    )
    bias_partials[(experts, triton.cdiv(width, 64), parts)](
        grad.contiguous(), offsets, partials, width, parts, 32, 64
    )
    return partials.sum(1)


class GroupBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, bias, ids, offsets):
        ctx.save_for_backward(offsets)
        ctx.bias_dtype = bias.dtype
        if not data.is_cuda:
            return data + bias.index_select(0, ids)
        n, dim = data.shape
        out = torch.empty_like(data, memory_format=torch.contiguous_format)
        add_bias[(triton.cdiv(n, 16), triton.cdiv(dim, 128))](
            data.contiguous(), bias.contiguous(), ids, out, n, dim, 16, 128
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        (offsets,) = ctx.saved_tensors
        if not grad.is_cuda:
            lengths = torch.diff(offsets, prepend=offsets.new_zeros(1))
            bias_grad = torch.segment_reduce(grad, "sum", lengths=lengths)
        else:
            bias_grad = gpu_bias_gradient(grad, offsets)
        return grad, bias_grad.to(ctx.bias_dtype), None, None


def grouped_experts(module, hidden_states, router_indices, routing_weights):
    """Execute the local top-k experts selected by the released GPT-OSS router."""
    tokens, hidden_size = hidden_states.shape
    choices = router_indices.shape[1]
    ids = router_indices.reshape(-1)
    ordered_ids, order = ids.sort(stable=True)
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    counts = torch.zeros(module.num_experts, device=ids.device, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    offsets = counts.cumsum(0, dtype=torch.int32)
    rows = Dispatch.apply(hidden_states, order, inverse, choices)
    up = F.grouped_mm(rows, module.gate_up_proj, offs=offsets)
    fused = (
        getattr(module, "fused_expert_activation", False)
        and up.is_cuda
        and up.dtype == torch.bfloat16
        and routing_weights.dtype == up.dtype
        and up.is_contiguous()
    )
    if fused:
        from .gpt_expert_activation import BiasGate, Combine

        activated = BiasGate.apply(
            up,
            module.gate_up_proj_bias,
            ordered_ids,
            offsets,
            module.alpha,
            module.limit,
        )
    else:
        activated = module._apply_gate(
            GroupBias.apply(up, module.gate_up_proj_bias, ordered_ids, offsets)
        )
    down = F.grouped_mm(activated, module.down_proj, offs=offsets)
    biased = GroupBias.apply(down, module.down_proj_bias, ordered_ids, offsets)
    if fused:
        return Combine.apply(biased, order, inverse, routing_weights.contiguous())
    restored = Permute.apply(biased, inverse, order).reshape(
        tokens, choices, hidden_size
    )
    return (restored * routing_weights.unsqueeze(-1)).sum(1).to(hidden_states.dtype)


def install_grouped_experts(model, *, fused_activation=False):
    if model.config.model_type != "gpt_oss":
        raise ValueError("Grouped expert bias requires GPT-OSS")
    for layer in model.base_model.layers:
        experts = layer.mlp.experts
        experts.fused_expert_activation = fused_activation
        experts.forward = MethodType(grouped_experts, experts)
