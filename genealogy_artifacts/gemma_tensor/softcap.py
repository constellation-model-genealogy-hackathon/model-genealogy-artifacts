"""Fused vocabulary-parallel softcapped cross entropy for full-weight Gemma."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _local_stats(
    raw, labels, partials, width: tl.constexpr, cap: tl.constexpr, block: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    mask = cols < width
    z = tl.load(raw + row * width + cols, mask=mask, other=0).to(tl.float32)
    logits = cap * libdevice.tanh(z / cap)
    probabilities = tl.where(mask, tl.exp(logits - cap), 0.0)
    target = tl.load(labels + row)
    target_logit = tl.sum(tl.where(mask & (cols == target), logits, 0.0), 0)
    offset = (row * tl.num_programs(1) + tile) * 2
    tl.store(partials + offset, tl.sum(probabilities, 0))
    tl.store(partials + offset + 1, target_logit)


@triton.jit
def _derivative(
    raw, labels, stats, out, width: tl.constexpr, cap: tl.constexpr, block: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    mask = cols < width
    z = tl.load(raw + row * width + cols, mask=mask, other=0).to(tl.float32)
    t = libdevice.tanh(z / cap)
    normalizer = tl.load(stats + row * 2)
    probability = tl.exp(cap * t - cap) / normalizer
    label = tl.load(labels + row)
    gradient = (probability - (cols == label).to(tl.float32)) * (1.0 - t * t)
    tl.store(out + row * width + cols, gradient, mask=mask)


def local_stats(raw, local_labels, cap):
    # Because capped logits lie in [-30,30], a common shift of 30 is stable in
    # FP32 across all ranks. This removes the separate distributed row-maximum.
    assert (
        raw.is_cuda
        and raw.is_contiguous()
        and raw.dtype == torch.bfloat16
        and cap == 30.0
    )
    rows, width = raw.shape
    block = 1024
    tiles = triton.cdiv(width, block)
    partial = torch.empty(rows, tiles, 2, dtype=torch.float32, device=raw.device)
    _local_stats[(rows, tiles)](raw, local_labels, partial, width, cap, block)
    return partial.sum(1)


def derivatives(raw, local_labels, stats, cap):
    grad = torch.empty_like(raw)
    width = raw.size(1)
    _derivative[(raw.size(0), triton.cdiv(width, 1024))](
        raw, local_labels, stats, grad, width, cap, 1024
    )
    return grad


def loss_and_grad(raw, local_labels, cap, group=None):
    stats = local_stats(raw, local_labels, cap)
    dist.all_reduce(stats, group=group)
    loss = (stats[:, 0].log() + cap - stats[:, 1]).sum()
    return loss, derivatives(raw, local_labels, stats, cap)


def qualify(device):
    rank, world = dist.get_rank(), dist.get_world_size()
    gen = torch.Generator(device=device).manual_seed(1729)
    width = 1031
    dense = (
        torch.randn(51, width * world, generator=gen, device=device) * 12
    ).bfloat16()
    dense[0].fill_(-1024)
    dense[1, ::3] = 512
    labels = torch.randint(width * world, (len(dense),), generator=gen, device=device)
    dense = dense.float().requires_grad_()
    ref = torch.nn.functional.cross_entropy(
        30 * (dense / 30).tanh(), labels, reduction="sum"
    )
    (expected,) = torch.autograd.grad(ref, dense)
    raw = dense.detach()[:, rank * width : (rank + 1) * width].contiguous().bfloat16()
    actual, grad = loss_and_grad(raw, labels - rank * width, 30.0)
    torch.testing.assert_close(actual, ref, atol=5e-4, rtol=1e-6)
    reference_grad = expected[:, rank * width : (rank + 1) * width].bfloat16()
    torch.testing.assert_close(grad, reference_grad, atol=2e-5, rtol=0.01)
    return dict(
        loss=actual.item(),
        reference=ref.item(),
        max_abs_gradient=(grad - reference_grad).abs().max().item(),
    )
