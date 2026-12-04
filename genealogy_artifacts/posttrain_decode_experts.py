"""BF16 grouped expert projections for single-token GPT-OSS CUDA graph replay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expert_matmul(
    X,
    W,
    B,
    Ends,
    Out,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    expert = tl.program_id(0)
    first = tl.load(Ends + expert - 1, mask=expert > 0, other=0)
    end = tl.load(Ends + expert)
    origin = first + tl.program_id(1) * BM
    if origin < end:
        rows = origin + tl.arange(0, BM)
        cols = tl.program_id(2) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            ks = block * BK + inner
            x = tl.load(
                X + rows[:, None] * K + ks[None, :],
                mask=(rows[:, None] < end) & (ks[None, :] < K),
                other=0,
            )
            w = tl.load(
                W + (expert * K + ks[:, None]) * N + cols[None, :],
                mask=(ks[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
            acc += tl.dot(x, w)
        bias = tl.load(B + expert * N + cols, mask=cols < N, other=0)
        # Transformers rounds the product to BF16 before its separate bias add.
        result = acc.to(tl.bfloat16).to(tl.float32) + bias[None, :].to(tl.float32)
        tl.store(
            Out + rows[:, None] * N + cols[None, :],
            result,
            mask=(rows[:, None] < end) & (cols[None, :] < N),
        )


def _projection(inputs, weights, bias, ends):
    experts, inner, width = weights.shape
    if not (
        inputs.is_contiguous() and weights.is_contiguous() and bias.is_contiguous()
    ):
        raise ValueError("GPT-OSS graph experts require contiguous BF16 projections")
    output = inputs.new_empty((inputs.size(0), width))
    grid = (experts, triton.cdiv(inputs.size(0), 16), triton.cdiv(width, 64))
    _expert_matmul[grid](inputs, weights, bias, ends, output, inner, width, 16, 64, 64)
    return output


def graph_experts(module, hidden, indices, scores):
    """Compute the routed projections with GPU-resident group boundaries."""
    if module._is_expert_parallel or hidden.dtype != torch.bfloat16:
        raise ValueError("GPT-OSS graph experts require gathered BF16 weights")
    return routed_outputs(module, hidden, indices, scores).sum(1).to(hidden.dtype)


def routed_outputs(module, hidden, indices, scores, first_expert=None):
    """Retain each router slot until its owning expert has contributed."""
    experts = module.gate_up_proj.size(0)
    if first_expert is not None:
        local = indices - first_expert
        # The sentinel sorts after every locally owned expert. No projection
        # reads weights or writes a result for those routes.
        indices = torch.where((local >= 0) & (local < experts), local, experts)
    top_k = indices.size(-1)
    ids, order = torch.sort(indices.reshape(-1))
    ends = torch.searchsorted(
        ids, torch.arange(experts, device=ids.device), right=True
    ).int()
    selected = hidden[order // top_k]
    up = _projection(selected, module.gate_up_proj, module.gate_up_proj_bias, ends)
    down = _projection(
        module._apply_gate(up), module.down_proj, module.down_proj_bias, ends
    )
    weighted = down * scores.reshape(-1)[order, None]
    if first_expert is not None:
        weighted = torch.where((ids < experts)[:, None], weighted, 0)
    restored = torch.empty_like(weighted).index_copy_(0, order, weighted)
    return restored.view(hidden.size(0), top_k, hidden.size(-1))
