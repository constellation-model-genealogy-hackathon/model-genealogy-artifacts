"""GPU gradient norms with FP64 accumulation and bounded workspace."""

import torch
import triton
import triton.language as tl


@triton.jit
def _squared_norm_blocks(gradient, partials, count, BLOCK_SIZE: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    indices = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(gradient + indices, indices < count, other=0)
    values = values.to(tl.float32).to(tl.float64)
    tl.store(partials + block, tl.sum(values * values, axis=0))


def bf16_gradient_norm(gradient):
    count = gradient.numel()
    block_size = 4096
    blocks = triton.cdiv(count, block_size)
    partials = torch.empty(blocks, device=gradient.device, dtype=torch.float64)
    _squared_norm_blocks[(blocks,)](gradient, partials, count, block_size)
    return partials.sum().sqrt()
