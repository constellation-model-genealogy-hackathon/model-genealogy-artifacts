"""Fused BF16 gate, expert bias, and top-k output reduction for GPT-OSS."""

import torch
import triton
import triton.language as tl

from .gpt_grouped_experts import gpu_bias_gradient


@triton.jit
def bias_gate_kernel(
    values,
    bias,
    ids,
    grad_output,
    output,
    rows,
    width: tl.constexpr,
    alpha: tl.constexpr,
    limit: tl.constexpr,
    backward: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    column = tl.program_id(1) * block_cols + tl.arange(0, block_cols)
    pair = tl.program_id(1) * 2 * block_cols + tl.arange(0, 2 * block_cols)
    index = row.to(tl.int64)[:, None] * (2 * width) + pair[None, :]
    expert = tl.load(ids + row, mask=row < rows, other=0)
    raw = tl.load(
        values + index,
        mask=(row[:, None] < rows) & (pair[None, :] < 2 * width),
        other=0,
    ).to(tl.float32)
    bias_value = tl.load(
        bias + expert[:, None] * (2 * width) + pair[None, :],
        mask=pair[None, :] < 2 * width,
        other=0,
    ).to(tl.float32)
    projection = (raw + bias_value).to(tl.bfloat16).to(tl.float32)
    unclamped_gate, unclamped_up = tl.split(
        tl.reshape(projection, (block_rows, block_cols, 2))
    )
    gate = tl.minimum(unclamped_gate, limit)
    up = (
        (tl.maximum(-limit, tl.minimum(unclamped_up, limit)) + 1)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    sigmoid = (
        tl.sigmoid((gate * alpha).to(tl.bfloat16).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    product = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    where = row.to(tl.int64)[:, None] * width + column[None, :]
    valid = (row[:, None] < rows) & (column[None, :] < width)
    if backward:
        gradient = tl.load(grad_output + where, mask=valid, other=0).to(tl.float32)
        # The pinned PyTorch clamp backward has a zero subgradient at each bound.
        grad_product = (gradient * up).to(tl.bfloat16).to(tl.float32)
        grad_sigmoid = (grad_product * gate).to(tl.bfloat16).to(tl.float32)
        grad_pre_sigmoid = (
            (grad_sigmoid * (1 - sigmoid) * sigmoid).to(tl.bfloat16).to(tl.float32)
        )
        grad_gate = (
            (grad_pre_sigmoid * alpha).to(tl.bfloat16).to(tl.float32)
            + (grad_product * sigmoid).to(tl.bfloat16).to(tl.float32)
        ) * (unclamped_gate < limit)
        grad_up = gradient * product * (unclamped_up > -limit) * (unclamped_up < limit)
        result = tl.reshape(tl.join(grad_gate, grad_up), (block_rows, 2 * block_cols))
        tl.store(
            output + index,
            result,
            mask=(row[:, None] < rows) & (pair[None, :] < 2 * width),
        )
    else:
        tl.store(output + where, up * product, mask=valid)


class BiasGate(torch.autograd.Function):
    """Fuse expert bias and the released interleaved clamped gate."""

    @staticmethod
    def forward(ctx, values, bias, ids, ends, alpha, limit):
        rows, projection_width = values.shape
        assert (
            projection_width % 2 == 0
            and values.is_contiguous()
            and bias.is_contiguous()
            and values.dtype == torch.bfloat16
        )
        width = projection_width // 2
        result = values.new_empty((rows, width))
        grid = (triton.cdiv(rows, 4), triton.cdiv(width, 256))
        bias_gate_kernel[grid](
            values, bias, ids, result, result, rows, width, alpha, limit, False, 4, 256
        )
        ctx.save_for_backward(values, bias, ids, ends)
        ctx.constants = (alpha, limit)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        values, bias, ids, ends = ctx.saved_tensors
        alpha, limit = ctx.constants
        rows, projection_width = values.shape
        width = projection_width // 2
        grad_input = torch.empty_like(values)
        bias_gate_kernel[(triton.cdiv(rows, 4), triton.cdiv(width, 256))](
            values,
            bias,
            ids,
            grad_output.contiguous(),
            grad_input,
            rows,
            width,
            alpha,
            limit,
            True,
            4,
            256,
        )
        return (
            grad_input,
            gpu_bias_gradient(grad_input, ends).to(bias.dtype),
            None,
            None,
            None,
            None,
        )


@triton.jit
def combine_kernel(
    values,
    index,
    weights,
    grad_output,
    output,
    partials,
    rows,
    width: tl.constexpr,
    choices: tl.constexpr,
    backward: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    column = block * block_cols + tl.arange(0, block_cols)
    if backward:
        route = tl.load(index + row).to(tl.int64)
        val = tl.load(
            values + row.to(tl.int64) * width + column, mask=column < width, other=0
        ).to(tl.float32)
        gradient = tl.load(
            grad_output + (route // choices) * width + column,
            mask=column < width,
            other=0,
        ).to(tl.float32)
        weight = tl.load(weights + route).to(tl.float32)
        tl.store(
            output + row.to(tl.int64) * width + column,
            gradient * weight,
            mask=column < width,
        )
        tiles = tl.cdiv(width, block_cols)
        tl.store(
            partials + route * tiles + block,
            tl.sum((val * gradient).to(tl.bfloat16).to(tl.float32), 0),
        )
    else:
        total = tl.full((block_cols,), 0, tl.float32)
        for choice in tl.static_range(choices):
            slot = row.to(tl.int64) * choices + choice
            mapped = tl.load(index + slot)
            weight = tl.load(weights + slot).to(tl.float32)
            val = tl.load(
                values + mapped.to(tl.int64) * width + column,
                mask=column < width,
                other=0,
            ).to(tl.float32)
            total += (weight * val).to(tl.bfloat16).to(tl.float32)
        tl.store(output + row.to(tl.int64) * width + column, total, mask=column < width)


class Combine(torch.autograd.Function):
    """Gather weighted expert outputs and return gradients in sorted route order."""

    @staticmethod
    def forward(ctx, values, order, inverse, weights):
        rows, choices = weights.shape
        width = values.shape[-1]
        assert (
            values.is_contiguous()
            and weights.is_contiguous()
            and values.shape[0] == rows * choices
            and values.dtype == weights.dtype == torch.bfloat16
        )
        result = values.new_empty((rows, width))
        combine_kernel[(rows, triton.cdiv(width, 512))](
            values,
            inverse,
            weights,
            result,
            result,
            result,
            rows,
            width,
            choices,
            False,
            512,
        )
        ctx.save_for_backward(values, order, weights)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        values, order, weights = ctx.saved_tensors
        rows, choices = weights.shape
        width = values.shape[-1]
        tiles = triton.cdiv(width, 512)
        grad_input = torch.empty_like(values)
        partial = torch.empty(
            (rows, choices, tiles), device=values.device, dtype=torch.float32
        )
        combine_kernel[(rows * choices, tiles)](
            values,
            order,
            weights,
            grad_output.contiguous(),
            grad_input,
            partial,
            rows,
            width,
            choices,
            True,
            512,
        )
        return grad_input, None, None, partial.sum(-1).to(weights.dtype)
