"""Triton kernels for BF16 policy rollout."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def bf16_gelu_table(device):
    # BF16 has only 65,536 bit patterns. Use the native activation on the target
    # GPU so the kernel preserves its rounding before the second multiplication.
    bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
    return torch.nn.functional.gelu(bits.view(torch.bfloat16), approximate="tanh")


@triton.jit
def _bf16_geglu(gate, up, table, output, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < count
    bits = tl.load(gate + offsets, mask=valid, other=0).to(tl.uint16, bitcast=True)
    activated = tl.load(table + bits.to(tl.int32)).to(tl.float32)
    multiplier = tl.load(up + offsets, mask=valid, other=0).to(tl.float32)
    tl.store(output + offsets, activated * multiplier, mask=valid)


def bf16_geglu(gate, up, table):
    # The Gemma projections supply contiguous BF16 tensors of the same shape.
    output = torch.empty_like(gate)
    _bf16_geglu[(triton.cdiv(gate.numel(), 256),)](
        gate, up, table, output, gate.numel(), BLOCK=256
    )
    return output


@triton.jit
def _fp32_squares(x, squares, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + offsets, mask=offsets < count, other=0).to(tl.float32)
    tl.store(squares + offsets, value * value, mask=offsets < count)


@triton.jit
def _scale_normalized(
    x,
    mean_square,
    weight,
    out,
    count,
    width: tl.constexpr,
    weighted: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < count
    value = tl.load(x + offsets, mask=valid, other=0).to(tl.float32)
    mean = tl.load(mean_square + offsets // width, mask=valid, other=0)
    normalized = value * libdevice.rsqrt(mean + eps)
    if weighted:
        normalized *= tl.load(weight + offsets % width).to(tl.float32)
    tl.store(out + offsets, normalized, mask=valid)


def bf16_gemma_rms(x, weight, eps):
    """Keep PyTorch's FP32 reduction order and inverse RMS for the pinned policy."""
    if not x.is_contiguous() or (weight is not None and not weight.is_contiguous()):
        state = x.float()
        normalized = state * torch.pow(
            state.square().mean(-1, keepdim=True) + eps, -0.5
        )
        return (normalized if weight is None else normalized * weight.float()).to(
            x.dtype
        )
    squares = torch.empty_like(x, dtype=torch.float32)
    grid = (triton.cdiv(x.numel(), 256),)
    _fp32_squares[grid](x, squares, x.numel(), BLOCK=256)
    means = squares.mean(-1, keepdim=True)
    output = torch.empty_like(x)
    _scale_normalized[grid](
        x,
        means,
        weight,
        output,
        x.numel(),
        x.size(-1),
        weight is not None,
        eps,
        BLOCK=256,
    )
    return output


@triton.jit
def _partial(
    Q,
    K,
    V,
    Mask,
    KScale,
    VScale,
    Partial,
    LogSum,
    QBatch: tl.constexpr,
    QHead: tl.constexpr,
    MRow: tl.constexpr,
    KVHeads: tl.constexpr,
    Group: tl.constexpr,
    N: tl.constexpr,
    Dim: tl.constexpr,
    Parts: tl.constexpr,
    Scale: tl.constexpr,
    FP8: tl.constexpr,
    Rows: tl.constexpr,
    Tile: tl.constexpr,
    TilesPerPart: tl.constexpr,
):
    group = tl.program_id(0)
    part = tl.program_id(1)
    batch = group // KVHeads
    row = tl.arange(0, Rows)
    dim = tl.arange(0, Dim)
    q = tl.load(
        Q
        + batch * QBatch
        + (group % KVHeads * Group + row[:, None]) * QHead
        + dim[None, :],
        mask=row[:, None] < Group,
        other=0,
    )
    maximum = tl.full((Rows,), -float("inf"), tl.float32)
    denominator = tl.full((Rows,), 0, tl.float32)
    acc = tl.full((Rows, Dim), 0, tl.float32)
    for tile in range(TilesPerPart):
        cols = (part * TilesPerPart + tile) * Tile + tl.arange(0, Tile)
        offsets = (group * N + cols[:, None]) * Dim + dim[None, :]
        k = tl.load(K + offsets, mask=cols[:, None] < N, other=0)
        v = tl.load(V + offsets, mask=cols[:, None] < N, other=0)
        if FP8:
            ks = tl.load(KScale + group * N + cols, mask=cols < N, other=0.0)
            vs = tl.load(VScale + group * N + cols, mask=cols < N, other=0.0)
            k = (k.to(tl.float8e4nv, bitcast=True).to(tl.float32) * ks[:, None]).to(
                tl.bfloat16
            )
            v = (v.to(tl.float8e4nv, bitcast=True).to(tl.float32) * vs[:, None]).to(
                tl.bfloat16
            )
        valid = tl.load(Mask + batch * MRow + cols, mask=cols < N, other=0)
        scores = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * Scale, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        shift = tl.where(new_max == -float("inf"), 0.0, new_max)
        prior = tl.exp(maximum - shift)
        probs = tl.exp(scores - shift[:, None])
        denominator = denominator * prior + tl.sum(probs, 1)
        acc = acc * prior[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        maximum = new_max
    loc = (group * Group + row) * Parts + part
    result = acc / tl.maximum(denominator, 1e-30)[:, None]
    tl.store(
        Partial + loc[:, None] * Dim + dim[None, :], result, mask=row[:, None] < Group
    )
    tl.store(LogSum + loc, maximum + tl.log(denominator), mask=row < Group)


@triton.jit
def _merge(
    Partial,
    LogSum,
    Out,
    Sinks,
    Heads: tl.constexpr,
    HasSinks: tl.constexpr,
    Parts: tl.constexpr,
    Rounded: tl.constexpr,
    Dim: tl.constexpr,
):
    head = tl.program_id(0)
    part = tl.arange(0, Rounded)
    dim = tl.arange(0, Dim)
    lse = tl.load(LogSum + head * Parts + part, mask=part < Parts, other=-float("inf"))
    maximum = tl.max(lse, 0)
    if HasSinks:
        sink = tl.load(Sinks + head % Heads).to(tl.float32)
        maximum = tl.maximum(maximum, sink)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    w = tl.exp(lse - shift)
    denominator = tl.sum(w, 0)
    if HasSinks:
        # The learned head-specific sink adds softmax mass with a zero value.
        denominator += tl.exp(sink - shift)
    values = tl.load(
        Partial + (head * Parts + part[:, None]) * Dim + dim[None, :],
        mask=part[:, None] < Parts,
        other=0.0,
    )
    out = tl.sum(values * w[:, None], 0) / tl.maximum(denominator, 1e-30)
    tl.store(Out + head * Dim + dim, out)


def quantize_kv(tensor):
    """Per-vector E4M3 storage for the offline precision microbenchmark."""
    scale = tensor.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / 448
    return (tensor.float() / scale).to(torch.float8_e4m3fn), scale


def split_decode(query, key, value, mask, scale, scales=None, *, sinks=None):
    batch, heads, steps, dim = query.shape
    kv_heads, length = key.shape[1:3]
    if (
        query.dtype != torch.bfloat16
        or steps != 1
        or heads % kv_heads
        or dim not in (16, 32, 64, 128, 256, 512)
        or not key.is_contiguous()
        or not value.is_contiguous()
        or mask.dtype != torch.bool
        or query.stride(-1) != 1
    ):
        raise ValueError(
            "Split decode requires contiguous BF16 or scaled FP8 KV and one BF16 query"
        )
    if sinks is not None and (sinks.shape != (heads,) or not sinks.is_contiguous()):
        raise ValueError("Decode attention expects one contiguous sink per query head")
    group = heads // kv_heads
    tile = 16 if dim == 512 else (32 if dim == 256 else 64)
    tiles = 4
    parts = triton.cdiv(length, tile * tiles)
    partial = torch.empty(
        (batch, heads, parts, dim), device=query.device, dtype=torch.float32
    )
    mass = torch.empty((batch, heads, parts), device=query.device, dtype=torch.float32)
    out = torch.empty((batch, 1, heads, dim), device=query.device, dtype=query.dtype)
    ks, vs = scales or (key, value)
    if scales is not None:
        key, value = key.view(torch.uint8), value.view(torch.uint8)
    _partial[(batch * kv_heads, parts)](
        query,
        key,
        value,
        mask,
        ks,
        vs,
        partial,
        mass,
        query.stride(0),
        query.stride(1),
        mask.stride(0),
        kv_heads,
        group,
        length,
        dim,
        parts,
        scale,
        scales is not None,
        max(16, triton.next_power_of_2(group)),
        tile,
        tiles,
        num_warps=4 if dim <= 256 else 8,
        num_stages=1,
    )
    _merge[(batch * heads,)](
        partial,
        mass,
        out,
        sinks if sinks is not None else mass,
        heads,
        sinks is not None,
        parts,
        triton.next_power_of_2(parts),
        dim,
    )
    return out
