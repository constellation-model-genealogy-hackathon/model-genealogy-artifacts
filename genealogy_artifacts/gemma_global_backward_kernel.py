"""Compute causal softmax probabilities and gradients within a bounded query tile."""

import torch
import triton
import triton.language as tl


@triton.jit
def _causal_softmax_backward(
    scores, dp, weights, ds, columns, query_rows, past, scale, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < columns
    offset = row * columns + col
    allowed = valid & (col <= past + row % query_rows)
    logits = tl.load(scores + offset, mask=valid, other=0.0) * scale
    logits = tl.where(allowed, logits, -float("inf"))
    prob = tl.exp(logits - tl.max(logits, axis=0))
    prob = prob / tl.sum(prob, axis=0)
    grad = tl.load(dp + offset, mask=valid, other=0.0)
    score_grad = prob * (grad - tl.sum(prob * grad, axis=0)) * scale
    tl.store(weights + offset, prob, mask=valid)
    tl.store(ds + offset, score_grad, mask=valid)


def fused_backward_weights(scores, dp, heads, rows, scale, past):
    columns = scores.size(-1)
    if columns > 16384:
        from .gemma_global_attention import _backward_weights

        return _backward_weights(scores, dp, heads, rows, scale, past)
    weights = torch.empty_like(scores, dtype=torch.bfloat16)
    ds = torch.empty_like(weights)
    _causal_softmax_backward[(heads * rows,)](
        scores,
        dp,
        weights,
        ds,
        columns,
        rows,
        past,
        scale,
        BLOCK=triton.next_power_of_2(columns),
        num_warps=4 if columns <= 2048 else 8,
    )
    return ds, weights
