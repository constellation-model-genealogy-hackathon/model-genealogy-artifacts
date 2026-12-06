"""Row-scaled Hopper FP8 column projections with BF16 weight-gradient GEMMs."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_rows(
    x,
    values,
    scales,
    rows: tl.constexpr,
    columns: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = (row < rows) & (col < columns)
    data = tl.load(x + row * row_stride + col * col_stride, valid, other=0).to(
        tl.float32
    )
    scale = tl.maximum(tl.max(tl.abs(data), axis=0) / 448.0, 1.0e-12)
    tl.store(
        values + row * columns + col, (data / scale).to(tl.float8e4nv), col < columns
    )
    tl.store(scales + row, scale)


def quantize(x, *, pad=False):
    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16
    rows, width = x.shape
    assert width % 16 == 0
    height = triton.cdiv(rows, 16) * 16 if pad else rows
    values = torch.empty((height, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((height, 1), device=x.device, dtype=torch.float32)
    _cast_rows[(height,)](
        x,
        values,
        scales,
        rows,
        width,
        *x.stride(),
        block=triton.next_power_of_2(width),
        num_warps=8,
    )
    return values, scales


def project(a, weight):
    x, xs = a
    w, ws = weight
    return torch._scaled_mm(
        x, w.T, scale_a=xs, scale_b=ws.T, out_dtype=torch.bfloat16, use_fast_accum=False
    )


@dataclass
class Weight:
    forward: tuple
    backward: tuple

    @classmethod
    def from_tensor(cls, w):
        # Quantize each output of the forward and input-gradient GEMMs independently.
        return cls(quantize(w), quantize(w.T.contiguous()))


def cached_weight(weight):
    cached = getattr(weight, "_gemma_fp8_cache", None)
    if cached is None or cached[0] != weight._version:
        cached = weight._version, Weight.from_tensor(weight.detach())
        weight._gemma_fp8_cache = cached
    return cached[1]


def forward_columns(hidden, weights):
    x = hidden.squeeze(0)
    activation = quantize(x, pad=True)
    encoded = [cached_weight(w) for w in weights]
    outputs = [
        project(activation, item.forward)[: x.size(0)].unsqueeze(0) for item in encoded
    ]
    return outputs, encoded


def input_gradient(derivative, encoded):
    return project(quantize(derivative, pad=True), encoded.backward)[
        : derivative.size(0)
    ]
