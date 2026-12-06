"""Fuse resident GPT-OSS Q/K/V projections and their rotary operations."""

from types import MethodType

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@torch.no_grad()
def join_parameters(parameters):
    joined = torch.cat([p.detach() for p in parameters])
    for parameter, view in zip(
        parameters, joined.split([p.shape[0] for p in parameters]), strict=True
    ):
        parameter.data = view


class JoinedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, qw, kw, vw, qb, kb, vb):
        sizes = tuple(w.size(0) for w in (qw, kw, vw))
        weight = qw.as_strided((sum(sizes), qw.size(1)), qw.stride())
        bias = qb.as_strided((sum(sizes),), qb.stride())
        ctx.save_for_backward(hidden, weight)
        ctx.sizes = sizes
        return F.linear(hidden, weight, bias)

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        dy = grad.reshape(-1, weight.size(0))
        grad_hidden = (dy @ weight).view_as(hidden)
        grad_weight = dy.T @ hidden.reshape(-1, hidden.size(-1))
        return grad_hidden, *grad_weight.split(ctx.sizes), *dy.sum(0).split(ctx.sizes)


@triton.jit
def _rotate(
    src_q,
    src_k,
    cosine,
    sine,
    dst_q,
    dst_k,
    Q: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    OQ: tl.constexpr,
    OK: tl.constexpr,
    INVERSE: tl.constexpr,
):
    token = tl.program_id(0)
    tile = tl.program_id(1)
    half = tl.arange(0, D // 2)
    c = tl.load(cosine + token * (D // 2) + half).to(tl.float32)[None, :]
    s = tl.load(sine + token * (D // 2) + half).to(tl.float32)[None, :]
    if tile < tl.cdiv(Q, 8):
        heads = tile * 8 + tl.arange(0, 8)
        valid = heads < Q
        src = src_q + token.to(tl.int64) * SQ + heads[:, None] * D
        dst = dst_q + token.to(tl.int64) * OQ + heads[:, None] * D
    else:
        heads = (tile - tl.cdiv(Q, 8)) * 8 + tl.arange(0, 8)
        valid = heads < KV
        src = src_k + token.to(tl.int64) * SK + heads[:, None] * D
        dst = dst_k + token.to(tl.int64) * OK + heads[:, None] * D
    x = tl.load(src + half[None, :], mask=valid[:, None], other=0).to(tl.float32)
    y = tl.load(src + half[None, :] + D // 2, mask=valid[:, None], other=0).to(
        tl.float32
    )
    xc = (x * c).to(tl.bfloat16).to(tl.float32)
    xs = (x * s).to(tl.bfloat16).to(tl.float32)
    yc = (y * c).to(tl.bfloat16).to(tl.float32)
    ys = (y * s).to(tl.bfloat16).to(tl.float32)
    if INVERSE:
        first, second = xc + ys, yc - xs
    else:
        first, second = xc - ys, yc + xs
    tl.store(dst + half[None, :], first, mask=valid[:, None])
    tl.store(dst + half[None, :] + D // 2, second, mask=valid[:, None])


class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, cos, sin, q_heads, kv_heads, dim):
        if cos.requires_grad or sin.requires_grad:
            raise ValueError("The released rotary factors must be fixed")
        assert (
            projected.ndim == 3
            and projected.size(0) == 1
            and projected.dtype == torch.bfloat16
        )
        assert cos.dtype == sin.dtype == projected.dtype and cos.shape == sin.shape == (
            1,
            projected.size(1),
            dim // 2,
        )
        layout = projected.view(-1, q_heads + 2 * kv_heads, dim)
        q, k, v = layout.split((q_heads, kv_heads, kv_heads), dim=1)
        oq = torch.empty_like(q, memory_format=torch.contiguous_format)
        ok = torch.empty_like(k, memory_format=torch.contiguous_format)
        cos, sin = cos.contiguous(), sin.contiguous()
        _rotate[(q.size(0), triton.cdiv(q_heads, 8) + triton.cdiv(kv_heads, 8))](
            q,
            k,
            cos,
            sin,
            oq,
            ok,
            q_heads,
            kv_heads,
            dim,
            q.stride(0),
            k.stride(0),
            oq.stride(0),
            ok.stride(0),
            False,
            num_warps=4,
        )
        ctx.save_for_backward(cos, sin)
        ctx.geometry = q_heads, kv_heads, dim
        return oq, ok, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        q_heads, kv_heads, dim = ctx.geometry
        tokens = dq.size(0)
        out = dq.new_empty((tokens, q_heads + 2 * kv_heads, dim))
        oq, ok, ov = out.split((q_heads, kv_heads, kv_heads), dim=1)
        if dq.stride(1) != dim or dq.stride(2) != 1:
            dq = dq.contiguous()
        if dk.stride(1) != dim or dk.stride(2) != 1:
            dk = dk.contiguous()
        _rotate[(tokens, triton.cdiv(q_heads, 8) + triton.cdiv(kv_heads, 8))](
            dq,
            dk,
            cos,
            sin,
            oq,
            ok,
            q_heads,
            kv_heads,
            dim,
            dq.stride(0),
            dk.stride(0),
            oq.stride(0),
            ok.stride(0),
            True,
            num_warps=4,
        )
        ov.copy_(dv)
        return out.reshape(1, tokens, -1), None, None, None, None, None


def joined_attention(
    module,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_values=None,
    **kwargs,
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if past_key_values is not None:
        raise ValueError("Joined QKV is an SFT path")
    q, k, v = module.q_proj, module.k_proj, module.v_proj
    projected = JoinedProjection.apply(
        hidden_states, q.weight, k.weight, v.weight, q.bias, k.bias, v.bias
    )
    qh, kh = module.config.num_attention_heads, module.config.num_key_value_heads
    q, k, v = Rotary.apply(projected, *position_embeddings, qh, kh, module.head_dim)
    q, k, v = [t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
    interface = ALL_ATTENTION_FUNCTIONS[module.config._attn_implementation]
    out, weights = interface(
        module,
        q,
        k,
        v,
        attention_mask,
        dropout=0.0,
        scaling=module.scaling,
        sliding_window=module.sliding_window,
        s_aux=module.sinks,
        **kwargs,
    )
    return module.o_proj(out.reshape(*hidden_states.shape[:-1], -1)), weights


def install_joined_attention(model):
    if (
        model.config.model_type != "gpt_oss"
        or not model.config.attention_bias
        or model.config.attention_dropout
    ):
        raise ValueError(
            "Joined GPT-OSS projections require attention biases and zero dropout"
        )
    for block in model.base_model.layers:
        a = block.self_attn
        qkv = (a.q_proj, a.k_proj, a.v_proj)
        join_parameters([m.weight for m in qkv])
        join_parameters([m.bias for m in qkv])
        a.forward = MethodType(joined_attention, a)
