"""BF16 AdamW for ZeRO-3 subgroups with CUDA-resident gradients."""

import ctypes
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _update(
    weights,
    gradient,
    momentum,
    variance,
    count,
    clip,
    moment_rate,
    variance_rate,
    beta1,
    beta2,
    epsilon,
    lr_step,
    decay_step,
    variance_scale,
    first: tl.constexpr,
    retain: tl.constexpr,
    block: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    w = tl.load(weights + offset, valid, other=0).to(tl.float32)
    g = tl.load(gradient + offset, valid, other=0).to(tl.float32)
    g = (g * clip).to(tl.bfloat16).to(tl.float32)
    if first:
        old_m, old_v = 0.0, 0.0
    else:
        old_m = tl.load(momentum + offset, valid, other=0).to(tl.float32) * beta1
        old_v = tl.load(variance + offset, valid, other=0).to(tl.float32) * beta2
    m = tl.fma(g, moment_rate, old_m)
    v = tl.fma(g * g, variance_rate, old_v)
    denom = tl.fma(tl.sqrt_rn(v), variance_scale, epsilon)
    w = tl.fma(w, decay_step, w)
    w = tl.fma(tl.div_rn(m, denom), lr_step, w)
    tl.store(weights + offset, w, valid)
    if retain:
        tl.store(momentum + offset, m, valid)
        tl.store(variance + offset, v, valid)


def adam_scalars(step, clip, lr, beta1, beta2, eps, decay):
    # Match the rounded scalar operations in DeepSpeed's CPU update.
    fp32 = ctypes.c_float
    clip, lr, beta1, beta2, eps, decay = (
        fp32(value).value for value in (clip, lr, beta1, beta2, eps, decay)
    )
    p1, p2 = beta1, beta2
    for _ in range(1, step):
        p1, p2 = fp32(p1 * beta1).value, fp32(p2 * beta2).value
    mrate, vrate = fp32(1.0 - beta1).value, fp32(1.0 - beta2).value
    lr_step = fp32(-lr / fp32(1.0 - p1).value).value
    decay_step = fp32(-lr * decay).value
    variance_scale = fp32(1.0 / fp32(math.sqrt(fp32(1.0 - p2).value)).value).value
    return clip, mrate, vrate, beta1, beta2, eps, lr_step, decay_step, variance_scale


class CudaAdam:
    def __init__(self):
        self.buffer = None

    def weight_buffer(self, count, device):
        if self.buffer is None or self.buffer.numel() < count:
            self.buffer = torch.empty(count, dtype=torch.bfloat16, device=device)
        return self.buffer[:count]

    def update(self, weights, grads, moments, step, clip, lr, beta1, beta2, eps, decay):
        if not weights.is_pinned() or weights.dtype != torch.bfloat16:
            raise ValueError("CUDA AdamW requires pinned BF16 master weights")
        active = self.weight_buffer(weights.numel(), grads.device)
        active.copy_(weights, non_blocking=True)
        self.update_device(
            active, grads, moments, step, clip, lr, beta1, beta2, eps, decay
        )
        weights.copy_(active)

    @staticmethod
    def update_device(
        weights, grads, moments, step, clip, lr, beta1, beta2, eps, decay
    ):
        retain = moments[0] is not None
        block = 1024
        _update[(triton.cdiv(weights.numel(), block),)](
            weights,
            grads,
            *moments,
            weights.numel(),
            *adam_scalars(step, clip, lr, beta1, beta2, eps, decay),
            step == 1,
            retain,
            block,
            enable_fp_fusion=False,
        )
