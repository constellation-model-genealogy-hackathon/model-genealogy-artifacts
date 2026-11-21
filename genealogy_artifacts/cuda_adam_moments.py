"""Lossless BF16 moment tiles for streamed CUDA AdamW."""

import torch
import triton
import triton.language as tl

from .adam_moment_codec import empty_packed_cpu
from .cuda_adam import _update, adam_scalars


@triton.jit
def plan(source, layouts, lengths, count):
    row = tl.program_id(0)
    index = row * 256 + tl.arange(0, 256)
    bits = tl.load(source + index, index < count, 0).to(tl.uint32)
    exp = (bits >> 7) & 255
    base = tl.min(tl.where(exp != 0, exp, 255), 0).to(tl.int32)
    maximum = tl.max(exp, 0).to(tl.int32)
    span = tl.maximum(maximum - base + 1, 0)
    leading = tl.inline_asm_elementwise(
        "clz.b32 $0, $1;",
        "=r,r",
        [span],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    width = 32 - leading
    active = tl.sum((exp != 0).to(tl.int32), 0)
    mean = tl.sum(exp.to(tl.int32), 0) // tl.maximum(active, 1)
    escape_width = tl.where(width == 4, 3, 4)
    max_shift = (1 << escape_width) - 2
    escape_base = tl.minimum(tl.maximum(mean - max_shift // 2, 0), 255 - max_shift)
    outside = (exp.to(tl.int32) - escape_base).to(tl.uint32) > max_shift.to(tl.uint32)
    exceptions = tl.sum(outside.to(tl.int32), 0)
    escaped = (
        (width >= 4) & (active >= 224) & (32 * escape_width + exceptions < 32 * width)
    )
    width = tl.where(escaped, escape_width, width)
    base = tl.where(escaped, escape_base, base)
    unsigned = tl.max(bits >> 15, 0) == 0
    fraction_width = tl.where(unsigned, 7, 8)
    zero = tl.max(bits, 0) == 0
    planes = 32 * (fraction_width + width)
    tail = tl.where(escaped, exceptions, 0)
    size = tl.where(zero, 2, tl.minimum(2 + planes + tail, 512))
    flags = tl.where(unsigned, 16, 0) | tl.where(escaped, 32, 0)
    header = tl.where(zero, 255, width | flags)
    tl.store(lengths + row, size)
    tl.store(layouts + row, base | (header << 8))


@triton.jit
def write_stream(data, word, address, width):
    i = tl.arange(0, 8)
    byte = (word[:, None] >> (8 * i[None, :]).to(tl.uint64)).to(tl.uint8)
    tl.store(data + address[:, None] + i[None, :], byte, i[None, :] < width)


@triton.jit
def read_stream(data, address, width):
    i = tl.arange(0, 8)
    byte = tl.load(data + address[:, None] + i[None, :], i[None, :] < width, 0)
    return tl.sum(byte.to(tl.uint64) << (8 * i[None, :]).to(tl.uint64), 1)


@triton.jit
def pack(source, data, offsets, layouts, count):
    row = tl.program_id(0)
    start = tl.load(offsets + row)
    size = tl.load(offsets + row + 1) - start
    layout = tl.load(layouts + row)
    base = layout & 255
    header = layout >> 8
    groups = tl.arange(0, 32)
    lanes = tl.arange(0, 8)
    pos = groups[:, None] * 8 + lanes[None, :]
    index = row * 256 + pos
    if size == 512:
        bits = tl.load(source + index, index < count, 0).to(tl.uint32)
        tl.store(data + start + 2 * pos, bits & 255)
        tl.store(data + start + 2 * pos + 1, bits >> 8)
    else:
        tl.store(data + start, base)
        tl.store(data + start + 1, header)
        if header != 255:
            exp_width = header & 15
            fraction_width = tl.where((header & 16) != 0, 7, 8)
            bits = tl.load(source + index, index < count, 0).to(tl.uint32)
            frac = ((bits & 127) | ((bits >> 8) & 128)).to(tl.uint64)
            exp = ((bits >> 7) & 255).to(tl.int32)
            if (header & 32) != 0:
                shift = exp - base
                outside = shift.to(tl.uint32) > ((1 << exp_width) - 2).to(tl.uint32)
                code = tl.where(outside, 0, shift + 1).to(tl.uint64)
                ranks = tl.cumsum(tl.reshape(outside, (256,)).to(tl.int32), 0) - 1
                exception_start = start + 2 + 32 * (fraction_width + exp_width)
                tl.store(
                    data + exception_start + ranks,
                    tl.reshape(exp, (256,)),
                    tl.reshape(outside, (256,)),
                )
            else:
                code = tl.where(exp == 0, 0, exp - base + 1).to(tl.uint64)
            f = tl.sum(frac << (fraction_width * lanes[None, :]).to(tl.uint64), 1)
            e = tl.sum(code << (exp_width * lanes[None, :]).to(tl.uint64), 1)
            write_stream(data, f, start + 2 + groups * fraction_width, fraction_width)
            write_stream(
                data, e, start + 2 + 32 * fraction_width + groups * exp_width, exp_width
            )


@triton.jit
def store_decoded(output, index, bits, mask, add: tl.constexpr):
    if add:
        incoming = tl.load(output + index, mask, other=0).to(tl.bfloat16, bitcast=True)
        stored = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        result = (incoming.to(tl.float32) + stored.to(tl.float32)).to(tl.bfloat16)
        tl.store(output + index, result.to(tl.uint16, bitcast=True), mask)
    else:
        tl.store(output + index, bits, mask)


@triton.jit
def unpack(data, offsets, output, error, count, limit, add: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(offsets + row)
    size = tl.load(offsets + row + 1) - start
    groups = tl.arange(0, 32)
    lane = tl.arange(0, 8)[None, :]
    pos = groups[:, None] * 8 + lane
    index = row * 256 + pos
    valid = (start >= 0) & (start <= limit - 2) & (size >= 2) & (size <= 512)
    valid = valid & (size <= limit - start)
    zero = tl.full((32, 8), 0, tl.uint16)
    if not valid:
        tl.atomic_or(error, 1, sem="relaxed")
        store_decoded(output, index, zero, index < count, add)
    elif size == 512:
        lo = tl.load(data + start + 2 * pos).to(tl.uint32)
        hi = tl.load(data + start + 2 * pos + 1).to(tl.uint32)
        store_decoded(output, index, lo | (hi << 8), index < count, add)
    else:
        base = tl.load(data + start).to(tl.int32)
        header = tl.load(data + start + 1).to(tl.int32)
        exp_width = header & 15
        fraction_width = tl.where((header & 16) != 0, 7, 8)
        escaped = (header & 32) != 0
        fixed_size = 2 + 32 * (fraction_width + exp_width)
        valid_planes = ((header & 192) == 0) & (exp_width <= 8)
        same_size = tl.where(escaped, size >= fixed_size, size == fixed_size)
        valid_escape_width = (not escaped) | (exp_width == 3) | (exp_width == 4)
        if header == 255 and size == 2:
            store_decoded(output, index, zero, index < count, add)
        elif valid_planes and same_size and valid_escape_width:
            f = read_stream(data, start + 2 + groups * fraction_width, fraction_width)
            e = read_stream(
                data, start + 2 + 32 * fraction_width + groups * exp_width, exp_width
            )
            fraction = (
                (f[:, None] >> (fraction_width * lane).to(tl.uint64))
                & ((1 << fraction_width) - 1)
            ).to(tl.uint32)
            code = (
                (e[:, None] >> (exp_width * lane).to(tl.uint64))
                & ((1 << exp_width) - 1)
            ).to(tl.int32)
            if escaped:
                outside = tl.reshape(code == 0, (256,))
                ranks = tl.cumsum(outside.to(tl.int32), 0) - 1
                count_outside = tl.sum(outside.to(tl.int32), 0)
                exception_count = size - fixed_size
                if count_outside != exception_count:
                    tl.atomic_or(error, 1, sem="relaxed")
                replacement = tl.load(
                    data + start + fixed_size + ranks,
                    outside & (ranks < exception_count),
                    0,
                )
                exp = tl.where(
                    code == 0,
                    tl.reshape(replacement, (32, 8)),
                    code + base - 1,
                ).to(tl.uint32)
            else:
                exp = tl.where(code == 0, 0, code + base - 1).to(tl.uint32)
            bits = (exp << 7) | (fraction & 127) | ((fraction & 128) << 8)
            store_decoded(output, index, bits, index < count, add)
        else:
            tl.atomic_or(error, 1, sem="relaxed")
            store_decoded(output, index, zero, index < count, add)


class MomentWorkspace:
    def __init__(self, count, device):
        blocks = triton.cdiv(count, 256)
        self.layout = torch.empty(blocks, device=device, dtype=torch.int32)
        self.lengths = torch.empty_like(self.layout)
        self.offsets = torch.zeros(blocks + 1, device=device, dtype=torch.int32)
        self.data = torch.empty(blocks * 512, device=device, dtype=torch.uint8)
        self.host_offsets = torch.empty(blocks + 1, dtype=torch.int32, pin_memory=True)
        self.host_transfer = None

    def encode(self, source):
        count = source.numel()
        blocks = triton.cdiv(count, 256)
        bits = source.view(torch.uint16)
        plan[(blocks,)](bits, self.layout, self.lengths, count)
        torch.cumsum(
            self.lengths[:blocks],
            0,
            dtype=torch.int32,
            out=self.offsets[1 : blocks + 1],
        )
        pack[(blocks,)](bits, self.data, self.offsets, self.layout, count)
        host_offsets = self.host_offsets[: blocks + 1]
        host_offsets.copy_(self.offsets[: blocks + 1], non_blocking=True)
        return host_offsets

    def host_transfer_buffer(self, size):
        if self.host_transfer is None:
            self.host_transfer = torch.empty_like(
                self.data, device="cpu", pin_memory=True
            )
        return self.host_transfer[:size]

    def decode(self, packed, output, error, *, file_backed=False, add=False):
        # Both buffers are viewed as BF16 in the optimizer state because
        # PyTorch casts floating-point state tensors to the parameter dtype.
        payload, indices = packed
        if (
            payload.device.type != "cpu"
            or indices.device.type != "cpu"
            or payload.dtype != torch.bfloat16
            or indices.dtype != torch.bfloat16
            or payload.ndim != 1
            or indices.ndim != 1
            or not payload.is_contiguous()
            or not indices.is_contiguous()
            or indices.numel() % 2
        ):
            raise ValueError("Invalid indexed CUDA Adam moment tile")
        count = output.numel()
        blocks = triton.cdiv(count, 256)
        data = payload.view(torch.uint8)
        offsets = indices.view(torch.int32)
        limit = int(offsets[-1]) if offsets.numel() else 0
        if (
            offsets.numel() != blocks + 1
            or int(offsets[0]) != 0
            or not 0 < limit <= blocks * 512
            or data.numel() - limit not in (0, 1)
        ):
            raise ValueError("Invalid indexed CUDA Adam moment tile")
        payload_bytes = data[:limit]
        if file_backed:
            staged = self.host_transfer_buffer(limit)
            staged.copy_(payload_bytes)
            payload_bytes = staged
        self.data[:limit].copy_(payload_bytes, non_blocking=True)
        self.offsets[: blocks + 1].copy_(offsets, non_blocking=True)
        unpack[(blocks,)](
            self.data, self.offsets, output.view(torch.uint16), error, count, limit, add
        )

    def download(
        self,
        offsets,
        *,
        anonymous_tiles=False,
        mapping=None,
        byte_offset=0,
        pin_payload=False,
        previous=None,
    ):
        length = int(offsets[-1])
        count = (length + 1) // 2
        previous_payload, previous_indices = (
            previous[:2] if previous is not None else (None, None)
        )
        if pin_payload:
            if mapping is not None:
                raise ValueError("Cannot pin a file-backed Adam moment tile")
            if (
                previous_payload is not None
                and previous_payload.is_pinned()
                and previous_payload.numel() >= count
            ):
                payload = previous_payload[:count]
            else:
                payload = torch.empty(
                    count, dtype=torch.bfloat16, device="cpu", pin_memory=True
                )
        elif mapping is None:
            payload = empty_packed_cpu(count, anonymous=anonymous_tiles)
        else:
            payload = torch.frombuffer(
                mapping, dtype=torch.bfloat16, count=count, offset=byte_offset
            )
        data = payload.view(torch.uint8)
        if mapping is None:
            data[:length].copy_(self.data[:length], non_blocking=True)
        else:
            staged = self.host_transfer_buffer(length)
            staged.copy_(self.data[:length], non_blocking=True)
            torch.cuda.current_stream(self.data.device).synchronize()
            data[:length].copy_(staged)
        if length % 2:
            data[-1] = 0
        if (
            pin_payload
            and previous_indices is not None
            and previous_indices.is_pinned()
        ):
            # The previous decode finished before download. Block count is fixed
            # for a tile even when the encoded payload size changes.
            indices = previous_indices.view(torch.int32)
        else:
            indices = torch.empty_like(offsets, pin_memory=pin_payload)
        indices.copy_(offsets)
        return payload, indices.view(torch.bfloat16)


@triton.jit
def _restore_first_moments(
    gradient, momentum, variance, count, clip, rate, square_rate, block: tl.constexpr
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    g = tl.load(gradient + offset, valid, other=0).to(tl.float32)
    g = (g * clip).to(tl.bfloat16).to(tl.float32)
    m = tl.fma(g, rate, 0.0)
    v = tl.fma(g * g, square_rate, 0.0)
    tl.store(momentum + offset, m, valid)
    tl.store(variance + offset, v, valid)


class CudaStreamedAdam:
    def __init__(self, capacity, *, anonymous_tiles=False):
        self.capacity = capacity
        self.anonymous_tiles = anonymous_tiles
        self.buffers = None

    def initialize(self):
        device = torch.device("cuda", torch.cuda.current_device())
        self.buffers = torch.empty(
            (4, self.capacity), device=device, dtype=torch.bfloat16
        )
        self.codecs = tuple(MomentWorkspace(self.capacity, device) for _ in range(2))
        self.error = torch.empty((), dtype=torch.int32, device=device)
        self.host_error = torch.empty((), dtype=torch.int32, pin_memory=True)

    def update(
        self,
        weights,
        gradient,
        packed,
        hyperparameters,
        step,
        *,
        load_gradient=None,
        moment_mappings=None,
        byte_offset=0,
        pin_moments=False,
        defer_first_moments=False,
    ):
        if (
            weights.dtype != torch.bfloat16
            or not weights.is_pinned()
            or not 0 < weights.numel() <= self.capacity
            or (packed is None) != (step == 1)
            or (
                load_gradient is None
                and (
                    gradient is None
                    or gradient.dtype != torch.bfloat16
                    or not gradient.is_pinned()
                    or gradient.shape != weights.shape
                )
            )
        ):
            raise ValueError(
                "Streamed CUDA AdamW requires pinned BF16 weights and gradients"
            )
        return self._update(
            weights.numel(),
            gradient,
            packed,
            hyperparameters,
            step,
            load_gradient=load_gradient,
            weights=weights,
            moment_mappings=moment_mappings,
            byte_offset=byte_offset,
            pin_moments=pin_moments,
            defer_first_moments=defer_first_moments,
        )

    def update_packed_weights(
        self,
        count,
        packed,
        hyperparameters,
        step,
        *,
        load_weights,
        save_weights,
        load_gradient,
        gradient=None,
        moment_mappings=None,
        byte_offset=0,
        pin_moments=False,
        defer_first_moments=False,
    ):
        """Update one tile using callbacks for its host weight storage.

        The loaders enqueue an exact BF16 decode into the provided CUDA buffers.
        The weight saver consumes the updated CUDA tile before workspace reuse.
        """
        if (
            not 0 < count <= self.capacity
            or (packed is None) != (step == 1)
            or (
                load_gradient is None
                and (
                    gradient is None
                    or gradient.dtype != torch.bfloat16
                    or not gradient.is_pinned()
                    or gradient.shape != (count,)
                )
            )
        ):
            raise ValueError("Invalid streamed CUDA AdamW tile size or moment state")
        return self._update(
            count,
            gradient,
            packed,
            hyperparameters,
            step,
            load_gradient=load_gradient,
            load_weights=load_weights,
            save_weights=save_weights,
            moment_mappings=moment_mappings,
            byte_offset=byte_offset,
            pin_moments=pin_moments,
            defer_first_moments=defer_first_moments,
        )

    def _update(
        self,
        count,
        gradient,
        packed,
        hyperparameters,
        step,
        *,
        load_gradient,
        weights=None,
        load_weights=None,
        save_weights=None,
        moment_mappings=None,
        byte_offset=0,
        pin_moments=False,
        defer_first_moments=False,
    ):
        if self.buffers is None:
            self.initialize()
        file_backed = moment_mappings is not None and any(
            m is not None for m in moment_mappings
        )
        deferred = packed is not None and len(packed[0]) == 3
        if (defer_first_moments and (step != 1 or file_backed)) or (
            deferred and step != 2
        ):
            raise ValueError(
                "Deferred moments are valid only between the first two AdamW updates"
            )
        w, g, m, v = self.buffers[:, :count].unbind()
        stream = torch.cuda.current_stream(w.device)
        check_errors = (
            packed is not None or load_gradient is not None or load_weights is not None
        )
        if check_errors:
            self.error.zero_()
        if load_weights is None:
            w.copy_(weights, non_blocking=True)
        else:
            load_weights(w, self.error)
        if load_gradient is None:
            g.copy_(gradient, non_blocking=True)
        else:
            load_gradient(g, self.error)
        if deferred:
            self.restore_first_moments(packed[0], m, v)
        elif packed is not None:
            for codec, state, dest in zip(self.codecs, packed, (m, v), strict=True):
                codec.decode(state, dest, self.error, file_backed=file_backed)
        if check_errors:
            self.host_error.copy_(self.error, non_blocking=True)
        scalars = adam_scalars(step, *hyperparameters)
        _update[(triton.cdiv(count, 1024),)](
            w,
            g,
            m,
            v,
            count,
            *scalars,
            step == 1,
            not defer_first_moments,
            1024,
            enable_fp_fusion=False,
        )
        if defer_first_moments:
            offsets = self.codecs[0].encode(g)
        else:
            offsets = [
                codec.encode(moment)
                for codec, moment in zip(self.codecs, (m, v), strict=True)
            ]
        stream.synchronize()
        if check_errors and int(self.host_error):
            raise ValueError("Invalid packed CUDA Adam input block")
        if save_weights is None:
            weights.copy_(w, non_blocking=True)
        else:
            save_weights(w)
        if defer_first_moments:
            stored = self.codecs[0].download(
                offsets,
                anonymous_tiles=self.anonymous_tiles,
                pin_payload=pin_moments,
            )
            stream.synchronize()
            tile = (*stored, scalars[:3])
            return tile, tile
        previous = (None, None) if packed is None else packed
        if deferred:
            # The two deferred moment keys point to the same storage.
            previous = (previous[0], None)
        moments = tuple(
            codec.download(
                index,
                anonymous_tiles=self.anonymous_tiles,
                mapping=mapping,
                byte_offset=byte_offset,
                pin_payload=pin_moments,
                previous=prior,
            )
            for codec, index, mapping, prior in zip(
                self.codecs,
                offsets,
                moment_mappings or (None, None),
                previous,
                strict=True,
            )
        )
        stream.synchronize()
        return moments

    def restore_first_moments(self, packed, m, v):
        payload, indices, scalars = packed
        self.codecs[0].decode((payload, indices), m, self.error)
        count = m.numel()
        _restore_first_moments[(triton.cdiv(count, 1024),)](
            m,
            m,
            v,
            count,
            *scalars,
            1024,
            enable_fp_fusion=False,
        )

    def decode_host(self, packed, output, *, moment=0):
        if self.buffers is None:
            self.initialize()
        active = self.buffers[0, : output.numel()]
        self.error.zero_()
        if len(packed) == 3:
            m, v = self.buffers[2:, : output.numel()].unbind()
            self.restore_first_moments(packed, m, v)
            active = m if moment == 0 else v
        else:
            self.codecs[0].decode(packed, active, self.error)
        if int(self.error):
            raise ValueError("Invalid packed CUDA Adam moment block")
        output.copy_(active)

    def clear(self):
        self.buffers = None
        self.codecs = ()
        self.error = self.host_error = None
