"""Native variable-length Gemma attention over the complete documents of a TP group."""

from functools import cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import torch

from ..attention import NativePackedMask


def kernel_sources(capability):
    """Identify the Python kernels actually available to this training process."""
    wide = "ffpa_attn" if capability == 9 else "gemma_fa4_2877"
    result = {}
    for name in ("flash_attn.cute", wide):
        spec = find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(f"Missing Gemma attention kernel package {name}")
        root = Path(next(iter(spec.submodule_search_locations)))
        digest = sha256()
        files = sorted(root.rglob("*.py"))
        if not files:
            raise ValueError(f"No kernel sources found in {root}")
        for path in files:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        result[name] = digest.hexdigest()
    return result


def kernel(q, k, v, mask, scale):
    from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

    if not isinstance(mask, NativePackedMask) or q.ndim != 4 or q.size(0) != 1:
        raise ValueError(
            "Gemma tensor attention requires complete packed document boundaries"
        )
    if (
        mask.pack_boundaries[-1] != q.size(2)
        or q.size(1) % k.size(1)
        or k.shape != v.shape
    ):
        raise ValueError("Gemma tensor attention geometry does not match the pack")
    width, window = q.size(-1), mask.pack_window
    if (width, window) not in ((256, 1024), (512, None)):
        raise ValueError(f"Unsupported Gemma head width and window {(width, window)}")
    capability = torch.cuda.get_device_capability(q.device)[0]
    if capability not in (9, 10):
        raise ValueError(
            "The native Gemma training kernels require Hopper or Blackwell"
        )
    dtype = q.dtype
    q, k, v = (x.to(torch.float16) for x in (q, k, v))
    geometry = mask._native_causal_geometry
    if width == 512 and capability == 9:
        from ffpa_attn import CuTeDSLBackend, ffpa_attn_func, ffpa_attn_varlen_func

        opts = dict(enable_gqa=q.size(1) != k.size(1), backend=CuTeDSLBackend())
        if geometry is None:
            result = ffpa_attn_func(q, k, v, scale=scale, is_causal=True, **opts)
        else:
            offsets, maximum = geometry
            q, k, v = (t[0].transpose(0, 1).contiguous() for t in (q, k, v))
            result = (
                ffpa_attn_varlen_func(
                    q,
                    k,
                    v,
                    offsets,
                    offsets,
                    maximum,
                    maximum,
                    softmax_scale=scale,
                    causal=True,
                    **opts,
                )
                .transpose(0, 1)
                .unsqueeze(0)
            )
        return result.to(dtype)
    if width == 512:
        from gemma_fa4_2877.cute.interface import (
            flash_attn_func,
            flash_attn_varlen_func,
        )
    opts = dict(
        causal=True,
        softmax_scale=scale,
        window_size=(window - 1, 0) if window else (None, None),
    )
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if width == 512:
        q, k, v = (t.contiguous() for t in (q, k, v))
    if geometry is None:
        result = flash_attn_func(q, k, v, **opts)
    else:
        offsets, maximum = geometry
        result = flash_attn_varlen_func(
            q[0],
            k[0],
            v[0],
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            max_seqlen_q=maximum,
            max_seqlen_k=maximum,
            **opts,
        )
    if isinstance(result, tuple):
        result = result[0]
    return result.reshape_as(q).transpose(1, 2).to(dtype)


def forward(
    module, query, key, value, attention_mask, *, scaling=None, dropout=0.0, **kwargs
):
    if (
        dropout
        or scaling is None
        or attention_mask.pack_window != module.sliding_window
    ):
        raise ValueError(
            "Gemma requires the released attention window, scale and zero dropout"
        )
    return kernel(query, key, value, attention_mask, scaling).transpose(
        1, 2
    ).contiguous(), None


def register():
    from transformers.masking_utils import (
        ALL_MASK_ATTENTION_FUNCTIONS,
        flash_attention_mask,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = "gemma_tensor_varlen"
    ALL_ATTENTION_FUNCTIONS.register(name, forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, flash_attention_mask)
    return name


@cache
def qualify(device, heads, kv, width, window, loss_scale):
    """Check outputs and normalized dQ/dK/dV against dense, grouped FP32 attention."""
    gen = torch.Generator(device=device).manual_seed(1729)
    n = 1157 if window else 337
    boundary = n - 127
    pos = torch.arange(n, device=device)
    allowed = (pos[:, None] >= pos) & ((pos[:, None] < boundary) == (pos < boundary))
    if window:
        allowed &= pos[:, None] - pos < window
    mask = NativePackedMask(
        (0, boundary, n),
        window,
        (torch.tensor([0, boundary, n], dtype=torch.int32, device=device), boundary),
    )
    q, k, v = [
        torch.randn(1, h, n, width, device=device, dtype=torch.bfloat16, generator=gen)
        for h in (heads, kv, kv)
    ]
    q = (q * width**-0.5).requires_grad_()
    k.requires_grad_()
    v.requires_grad_()
    dy = torch.randn(q.shape, device=device, dtype=q.dtype, generator=gen) * width**-0.5
    keys, values = (x.float().repeat_interleave(heads // kv, 1) for x in (k, v))
    ref = (q.float() @ keys.transpose(-1, -2)).masked_fill(
        ~allowed, -torch.inf
    ).softmax(-1) @ values
    expected = torch.autograd.grad(ref, (q, k, v), dy.float())
    actual = kernel(q, k, v, mask, 1.0)
    amplitude = loss_scale / 2**21
    measured = torch.autograd.grad(actual, (q, k, v), dy * amplitude)
    torch.testing.assert_close(actual.float(), ref, atol=0.025, rtol=0.025)
    errors = []
    for g, r in zip(measured, expected, strict=True):
        normalized = g.float() / amplitude
        torch.testing.assert_close(normalized, r.float(), atol=0.012, rtol=0.04)
        ratio = float((normalized - r.float()).norm() / r.float().norm())
        if ratio >= 0.025:
            raise ValueError(
                f"Gemma normalized attention gradient relative error {ratio}"
            )
        errors.append(ratio)
    return dict(
        heads=heads,
        kv_heads=kv,
        width=width,
        window=window,
        normalized_gradient_relative_errors=errors,
    )
