"""Triton packed GQA forward and a grouped BF16 backward for Gemma global layers.

Block query rows so no full-context square attention matrix is materialized.
The backward forms the softmax row dot from P and dP before rounding dS.
"""

import torch


def _query_blocks(boundaries, heads):
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        length = right - left
        # Limit FP32 score storage to approximately 64 MiB per tile.
        width = max(16, min(1024, (2**24 // (heads * length) // 16) * 16))
        for start in range(left, right, width):
            yield left, start, min(start + width, right)


def _backward_weights(scores, dp, heads, rows, scale, past):
    scores = (scores * scale).view(heads, rows, -1)
    keys = torch.arange(scores.shape[-1], device=scores.device)
    queries = torch.arange(past, past + rows, device=scores.device)
    scores.masked_fill_(keys[None, :] > queries[:, None], -torch.inf)
    p = scores.softmax(-1).view_as(dp)
    ds = (p * (dp - (p * dp).sum(-1, keepdim=True)) * scale).to(torch.bfloat16)
    return ds, p.to(torch.bfloat16)


class _PackedGlobalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, scale, fused_weights):
        from .attention import compiled_fa4

        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert query.shape[0] == 1 and query.shape[1] % key.shape[1] == 0
        # Use the native training forward, including its rounding order. The
        # outer autograd function supplies the independent, tiled backward.
        with torch.enable_grad():
            q, k, v = [t.detach().requires_grad_() for t in (query, key, value)]
            out = compiled_fa4("TRITON")(
                q, k, v, mask, scale, q.size(1) != k.size(1), False
            )
        ctx.save_for_backward(query, key, value)
        ctx.boundaries = mask.pack_boundaries
        ctx.scale = scale
        ctx.fused_weights = fused_weights
        return out.detach()

    @staticmethod
    def backward(ctx, grad):
        query, key, value = ctx.saved_tensors
        _, heads, _, dim = query.shape
        kv = key.shape[1]
        dq = torch.empty_like(query)
        dk = torch.zeros_like(key, dtype=torch.float32)
        dv = torch.zeros_like(value, dtype=torch.float32)
        weights = _backward_weights
        if ctx.fused_weights:
            from .gemma_global_backward_kernel import fused_backward_weights

            weights = fused_backward_weights
        for left, start, end in _query_blocks(ctx.boundaries, heads):
            q = query[0, :, start:end].reshape(kv, -1, dim)
            k = key[0, :, left:end]
            v = value[0, :, left:end]
            dy = grad[0, :, start:end].reshape(kv, -1, dim)
            scores = torch.bmm(q, k.transpose(1, 2), out_dtype=torch.float32)
            dp = torch.bmm(dy, v.transpose(1, 2), out_dtype=torch.float32)
            ds, p = weights(
                scores, dp, heads, end - start, ctx.scale, start - left
            )
            del scores, dp
            dq[0, :, start:end] = torch.bmm(ds, k).view(heads, -1, dim)
            dk[0, :, left:end] += torch.bmm(
                ds.transpose(1, 2), q, out_dtype=torch.float32
            )
            dv[0, :, left:end] += torch.bmm(
                p.transpose(1, 2), dy, out_dtype=torch.float32
            )
        return dq, dk.to(key.dtype), dv.to(value.dtype), None, None, None


def packed_global_bmm_backward(query, key, value, mask, scale, *, fused_weights=False):
    """Apply only to the global causal mask built by packed_block_mask."""
    if mask.pack_window is not None:
        raise ValueError("The wide-head GQA kernel implements causal global attention")
    return _PackedGlobalAttention.apply(query, key, value, mask, scale, fused_weights)
