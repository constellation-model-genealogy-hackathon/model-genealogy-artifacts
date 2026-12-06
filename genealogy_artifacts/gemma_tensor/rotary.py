"""Fuse Gemma text RoPE while retaining the eager BF16 product rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def rotate(
    x,
    cosine,
    sine,
    out,
    heads: tl.constexpr,
    n,
    width: tl.constexpr,
    xb,
    xt,
    xh,
    xd,
    cb,
    ct,
    cd,
    sb,
    st,
    sd,
    backward: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = row % heads
    token = (row // heads) % n
    batch = row // (heads * n)
    col = tl.arange(0, width)
    half = width // 2
    partner = (col + half) % width
    src = x + batch * xb + token * xt + h * xh
    a = tl.load(src + col * xd).to(tl.float32)
    b = tl.load(src + partner * xd).to(tl.float32)
    c = tl.load(cosine + batch * cb + token * ct + col * cd).to(tl.float32)
    if backward:
        s = tl.load(sine + batch * sb + token * st + partner * sd).to(tl.float32)
        sign = tl.where(col < half, 1.0, -1.0)
    else:
        s = tl.load(sine + batch * sb + token * st + col * sd).to(tl.float32)
        sign = tl.where(col < half, -1.0, 1.0)
    left = (a * c).to(tl.bfloat16).to(tl.float32)
    right = (b * s).to(tl.bfloat16).to(tl.float32)
    tl.store(out + row * width + col, left + sign * right)


def launch(x, c, s, backward):
    batch, n, heads, width = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rotate[(batch * n * heads,)](
        x,
        c,
        s,
        out,
        heads,
        n,
        width,
        *x.stride(),
        *c.stride(),
        *s.stride(),
        backward,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return out


class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s)
        return launch(x, c, s, False)

    @staticmethod
    def backward(ctx, dy):
        return launch(dy, *ctx.saved_tensors, True), None, None


def install(model):
    import importlib

    module = importlib.import_module(
        type(model.base_model.layers[0].self_attn).__module__
    )
    original = module.apply_rotary_pos_emb
    if hasattr(original, "_gemma_checked_rotary"):
        return original._gemma_checked_rotary

    def patched(x, cos, sin, unsqueeze_dim=1):
        if (
            unsqueeze_dim == 2
            and x.ndim == 4
            and x.size(-1) in (256, 512)
            and x.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and x.is_cuda
            and not cos.requires_grad
            and not sin.requires_grad
            and tuple(cos.shape) == (x.size(0), x.size(1), x.size(-1))
        ):
            return Rotary.apply(x, cos, sin)
        return original(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    generator = torch.Generator(device=model.device).manual_seed(1729)
    passed = []
    for width in (256, 512):
        pos = torch.randn(
            1, 199, width, device=model.device, dtype=torch.float32, generator=generator
        )
        c, s = pos.cos().bfloat16(), pos.sin().bfloat16()
        x = (
            torch.randn(
                1,
                4,
                199,
                width,
                device=model.device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            .transpose(1, 2)
            .requires_grad_()
        )
        dy = torch.randn(
            x.shape, device=model.device, dtype=x.dtype, generator=generator
        )
        ref = original(x, c, s, unsqueeze_dim=2)
        candidate = patched(x, c, s, unsqueeze_dim=2)
        (g,) = torch.autograd.grad(ref, x, dy)
        (h,) = torch.autograd.grad(candidate, x, dy)
        torch.testing.assert_close(candidate, ref, rtol=0, atol=0)
        torch.testing.assert_close(h, g, rtol=0, atol=0)
        passed.append(width)
    patched._gemma_checked_rotary = dict(bitwise_forward_and_backward=passed)
    module.apply_rotary_pos_emb = patched
    return patched._gemma_checked_rotary
