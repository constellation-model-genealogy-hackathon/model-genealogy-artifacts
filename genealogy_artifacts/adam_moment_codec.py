"""Lossless BF16 Adam state for local ZeRO-3."""

import ctypes
import math
import mmap
import os
import time
from functools import partial
from itertools import accumulate
from tempfile import TemporaryFile

import torch

from .fused_cpu_adam import load_cpu_adam_library

# These dimensions match the native codec. Limit scratch to about 32 MiB.
CHUNK_ELEMENTS = 1 << 20
CHUNK_CAPACITY = CHUNK_ELEMENTS // 256 * 514
BATCH_ELEMENTS = 16 * CHUNK_ELEMENTS
MOMENTS = ("exp_avg", "exp_avg_sq")


def empty_packed_cpu(elements, *, anonymous=False):
    if not anonymous:
        return torch.empty(elements, dtype=torch.bfloat16, device="cpu")
    # The tensor's storage keeps the mapping alive. Replacing a tile can
    # then release its pages without leaving space in the process heap.
    backing = mmap.mmap(-1, 2 * elements, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    return torch.frombuffer(backing, dtype=torch.bfloat16)


class BF16MomentCodec:
    def __init__(
        self,
        *,
        exponent_escape=False,
        implicit_sign=False,
        direct_pack=False,
        num_threads=None,
        anonymous_tiles=False,
    ):
        library = load_cpu_adam_library(
            "adam_moment_codec",
            exponent_escape=exponent_escape,
            implicit_sign=implicit_sign,
        )
        pointer = ctypes.c_void_p
        for name, restype in (
            ("moment_encode", None),
            ("moment_compact", None),
            ("moment_decode", ctypes.c_int),
        ):
            function = getattr(library, name)
            function.argtypes = [
                pointer,
                pointer,
                pointer,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            function.restype = restype

        self.library = library
        self.num_threads = num_threads
        self.anonymous_tiles = anonymous_tiles
        self.scratch = None
        self.direct_pack = direct_pack
        if direct_pack:
            library.moment_plan.argtypes = [
                pointer,
                pointer,
                pointer,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            library.moment_plan.restype = None
            library.moment_write.argtypes = [
                pointer,
                pointer,
                pointer,
                pointer,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            library.moment_write.restype = None
        library.moment_adam_update.argtypes = [
            *([pointer] * 13),
            ctypes.c_size_t,
            *([ctypes.c_float] * 6),
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        library.moment_adam_update.restype = ctypes.c_int

    def reserve(self, capacity):
        if self.scratch is None or self.scratch.numel() < capacity:
            self.scratch = torch.empty(capacity, dtype=torch.uint8, device="cpu")

    def threads_for_chunks(self, chunks):
        threads = (
            self.num_threads
            if self.num_threads is not None
            else torch.get_num_threads()
        )
        return min(chunks, threads)

    def pack_batch(self, part, mapping=None, byte_offset=0):
        chunks = math.ceil(part.numel() / CHUNK_ELEMENTS)
        lengths = (ctypes.c_size_t * chunks)()
        threads = self.threads_for_chunks(chunks)
        if self.direct_pack:
            self.reserve(part.numel() // 256 * 3)
            self.library.moment_plan(
                part.data_ptr(),
                self.scratch.data_ptr(),
                lengths,
                part.numel(),
                threads,
            )
            payload, offsets = self.destination(lengths, mapping, byte_offset)
            self.library.moment_write(
                part.data_ptr(),
                self.scratch.data_ptr(),
                (ctypes.c_size_t * len(offsets))(*offsets),
                payload.data_ptr(),
                part.numel(),
                threads,
            )
            return payload, offsets
        self.reserve(chunks * CHUNK_CAPACITY)
        self.library.moment_encode(
            part.data_ptr(),
            self.scratch.data_ptr(),
            lengths,
            part.numel(),
            threads,
        )
        return self.compact(
            self.scratch.data_ptr(), lengths, threads, mapping, byte_offset
        )

    def destination(self, lengths, mapping, byte_offset):
        offsets = tuple(accumulate(lengths, initial=0))
        # BF16 storage prevents the optimizer loader from casting opaque bytes.
        count = offsets[-1] // 2
        if mapping is None:
            payload = empty_packed_cpu(count, anonymous=self.anonymous_tiles)
        else:
            payload = torch.frombuffer(
                mapping, dtype=torch.bfloat16, count=count, offset=byte_offset
            )
        return payload, offsets

    def compact(self, staging, lengths, threads, mapping=None, byte_offset=0):
        payload, offsets = self.destination(lengths, mapping, byte_offset)
        self.library.moment_compact(
            staging,
            payload.data_ptr(),
            (ctypes.c_size_t * len(offsets))(*offsets),
            len(lengths),
            threads,
        )
        return payload, offsets

    def checked_batch(self, batch, elements):
        payload, offsets = batch
        chunks = math.ceil(elements / CHUNK_ELEMENTS)
        if (
            payload.dtype != torch.bfloat16
            or payload.device.type != "cpu"
            or payload.ndim != 1
            or not payload.is_contiguous()
            or len(offsets) != chunks + 1
            or offsets[0] != 0
            or offsets[-1] != 2 * payload.numel()
            or any(
                not 0
                < end - start
                <= 2 * min(CHUNK_ELEMENTS, elements - n * CHUNK_ELEMENTS)
                or (end - start) % 2
                for n, (start, end) in enumerate(zip(offsets, offsets[1:]))
            )
        ):
            raise ValueError("Invalid compressed Adam moment layout")
        return payload, (ctypes.c_size_t * len(offsets))(*offsets)

    def unpack_batch(self, batch, part):
        payload, offsets = self.checked_batch(batch, part.numel())
        if self.library.moment_decode(
            payload.data_ptr(),
            part.data_ptr(),
            offsets,
            part.numel(),
            self.threads_for_chunks(len(offsets) - 1),
        ):
            raise ValueError("Invalid compressed Adam moment block")

    def update_batch(
        self, weight, gradient, packed, tiles, kernel, hyperparameters, step
    ):
        elements = weight.numel()
        (m, m_offsets), (v, v_offsets) = (
            self.checked_batch(batch, elements) for batch in packed
        )
        chunks = len(m_offsets) - 1
        threads = self.threads_for_chunks(chunks)
        capacity = chunks * CHUNK_CAPACITY
        self.reserve(2 * capacity)
        staging = self.scratch.data_ptr(), self.scratch.data_ptr() + capacity
        lengths = (ctypes.c_size_t * chunks)(), (ctypes.c_size_t * chunks)()
        if self.library.moment_adam_update(
            ctypes.cast(kernel, ctypes.c_void_p),
            weight.data_ptr(),
            gradient.data_ptr(),
            m.data_ptr(),
            v.data_ptr(),
            m_offsets,
            v_offsets,
            *staging,
            *lengths,
            *(tile.data_ptr() for tile in tiles),
            elements,
            *hyperparameters,
            step,
            threads,
        ):
            raise ValueError("Chunk-local AdamW rejected the compressed moments")
        return tuple(
            self.compact(source, sizes, threads)
            for source, sizes in zip(staging, lengths, strict=True)
        )

    def pack(self, tensor):
        if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16:
            raise ValueError("The Adam moment codec requires CPU BF16 tensors")
        return [
            self.pack_batch(part)
            for part in tensor.view(-1).split(BATCH_ELEMENTS)
            if part.numel()
        ]

    def unpack(self, batches, parameter):
        if parameter.device.type != "cpu" or parameter.dtype != torch.bfloat16:
            raise ValueError("The Adam moment codec requires CPU BF16 parameters")
        output = torch.empty_like(parameter)
        parts = (part for part in output.view(-1).split(BATCH_ELEMENTS) if part.numel())
        for batch, part in zip(batches, parts, strict=True):
            self.unpack_batch(batch, part)
        return output


class CompressedAdamMoments:
    """Use one pair of dense tiles for all CPU AdamW parameter subgroups."""

    def __init__(
        self,
        codec,
        *,
        directory=None,
        spill_parameters=(),
        chunk_local=False,
        prefetch_bytes=0,
        cuda_streamed=False,
        pinned_parameters=(),
        defer_first_moments=False,
    ):
        self.codec = codec
        self.directory = directory
        self.spill_parameters = set(spill_parameters)
        self.pinned_parameters = set(pinned_parameters)
        self.defer_first_moments = defer_first_moments
        if defer_first_moments and (not cuda_streamed or self.spill_parameters):
            raise ValueError(
                "Deferring Adam moments requires in-RAM streamed CUDA AdamW"
            )
        if self.pinned_parameters and (
            not cuda_streamed or self.pinned_parameters & self.spill_parameters
        ):
            raise ValueError("Pinned Adam moments require in-RAM streamed CUDA AdamW")
        self.mappings = {}
        self.scratch = None
        self.chunk_local = chunk_local
        self.encode_seconds = self.decode_seconds = 0.0
        self.chunk_local_seconds = 0.0
        self.chunk_local_tiles = 0
        self.cuda_adam = None
        self.cuda_seconds = 0.0
        self.cuda_tiles = 0
        self.cuda_file_backed_tiles = 0
        self.cuda_file_backed_pinned_staging_bytes = 0
        self.direct_gradient_tiles = 0
        self.direct_cuda_gradient_tiles = 0
        self.deferred_first_moment_tiles = 0
        self.restored_first_moment_tiles = 0
        self.gradient_tile = None
        self.weight_tile = None
        if cuda_streamed:
            from .cuda_adam_moments import CudaStreamedAdam

            self.cuda_adam = CudaStreamedAdam(
                BATCH_ELEMENTS, anonymous_tiles=codec.anonymous_tiles
            )
        self.prefetch_bytes = prefetch_bytes
        self.prefetched_bytes = self.prefetch_errors = 0
        if prefetch_bytes:
            self._page_size = os.sysconf("SC_PAGE_SIZE")
            self._madvise = ctypes.CDLL(None).madvise
            self._madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            self._madvise.restype = ctypes.c_int

    def _prefetch(self, batches, budget):
        page = self._page_size
        for batch in batches:
            payload = batch[0]
            address = payload.data_ptr()
            # Use only interior pages so neighboring allocations are untouched.
            start = (address + page - 1) // page * page
            end = (address + payload.nbytes) // page * page
            size = min(max(0, end - start), budget // page * page)
            if not size:
                continue
            budget -= size
            if self._madvise(start, size, mmap.MADV_WILLNEED):
                self.prefetch_errors += 1
            else:
                self.prefetched_bytes += size
            if budget < page:
                break
        return budget

    def prefetch_initial(self, optimizer, parameters):
        budget = self.prefetch_bytes
        for param in parameters:
            state = optimizer.state.get(param, {})
            for batches in zip(
                *(state.get("packed_" + key, ()) for key in MOMENTS), strict=True
            ):
                budget = self._prefetch(batches, budget)
                if budget < self._page_size:
                    return

    def mapping(self, param, key):
        if param not in self.spill_parameters:
            return None
        slot = param, key
        region = self.mappings.get(slot)
        if region is None:
            with TemporaryFile(dir=self.directory) as backing:
                os.ftruncate(backing.fileno(), param.nbytes)
                region = mmap.mmap(
                    backing.fileno(), param.nbytes, access=mmap.ACCESS_WRITE
                )
            self.mappings[slot] = region
        return region

    def decode_batch(self, batch, part, *, moment=0):
        if torch.is_tensor(batch[1]) and self.cuda_adam is not None:
            self.cuda_adam.decode_host(batch, part, moment=moment)
        else:
            self.codec.unpack_batch(batch, part)

    def unpack(self, batch, part, *, moment=0):
        begin = time.perf_counter()
        self.decode_batch(batch, part, moment=moment)
        self.decode_seconds += time.perf_counter() - begin

    def pack(self, tile, region, byte_offset):
        begin = time.perf_counter()
        packed = self.codec.pack_batch(tile, region, byte_offset)
        self.encode_seconds += time.perf_counter() - begin
        return packed

    def update(
        self,
        param,
        state,
        adam_update,
        *,
        native_update=None,
        load_gradient=None,
        load_weight=None,
        save_weight=None,
        resident_gradient=False,
    ):
        if (load_weight is None) != (save_weight is None):
            raise ValueError(
                "Packed AdamW weights require both load and save callbacks"
            )
        tile_size = min(param.numel(), BATCH_ELEMENTS)
        keys = tuple("packed_" + key for key in MOMENTS)
        regions = tuple(self.mapping(param, key) for key in MOMENTS)
        previous = (
            tuple(state.pop(key) for key in keys) if state.get("step", 0) else None
        )
        if previous is not None and any(
            len(batches) != math.ceil(param.numel() / tile_size) for batches in previous
        ):
            raise ValueError("Compressed Adam checkpoint changed subgroup layout")

        saved = ([], [])
        weight = param.view(-1) if load_weight is None else None
        gradient = param.grad.view(-1) if load_gradient is None else None
        pin_moments = param in self.pinned_parameters
        stream_subgroup = (
            self.cuda_adam is not None
            and native_update is not None
            and (load_weight is not None or weight.is_pinned())
            and (load_gradient is not None or gradient.is_pinned())
        )
        for index, begin in enumerate(range(0, param.numel(), tile_size)):
            end = min(begin + tile_size, param.numel())
            count = end - begin
            grad = gradient[begin:end] if gradient is not None else None
            if (
                self.prefetch_bytes
                and previous is not None
                and index + 1 < len(previous[0])
            ):
                self._prefetch(
                    (batches[index + 1] for batches in previous), self.prefetch_bytes
                )
            if stream_subgroup and count >= CHUNK_ELEMENTS and count % 16 == 0:
                packed = (
                    None
                    if previous is None
                    else tuple(batches[index] for batches in previous)
                )
                if packed is None or all(torch.is_tensor(batch[1]) for batch in packed):
                    start = time.perf_counter()
                    _, hyperparameters, step = native_update
                    defer = self.defer_first_moments and step == 1
                    gradient_loader = (
                        None if load_gradient is None else partial(load_gradient, begin)
                    )
                    if load_weight is None:
                        encoded = self.cuda_adam.update(
                            weight[begin:end],
                            grad,
                            packed,
                            hyperparameters,
                            step,
                            load_gradient=gradient_loader,
                            moment_mappings=regions,
                            byte_offset=2 * begin,
                            pin_moments=pin_moments,
                            defer_first_moments=defer,
                        )
                    else:
                        encoded = self.cuda_adam.update_packed_weights(
                            count,
                            packed,
                            hyperparameters,
                            step,
                            load_weights=partial(load_weight, begin),
                            save_weights=partial(save_weight, begin),
                            load_gradient=gradient_loader,
                            gradient=grad,
                            moment_mappings=regions,
                            byte_offset=2 * begin,
                            pin_moments=pin_moments,
                            defer_first_moments=defer,
                        )
                    for batches, batch in zip(saved, encoded, strict=True):
                        batches.append(batch)
                    if previous is not None:
                        for batches in previous:
                            batches[index] = None
                    self.cuda_seconds += time.perf_counter() - start
                    self.cuda_tiles += 1
                    self.deferred_first_moment_tiles += defer
                    self.restored_first_moment_tiles += (
                        packed is not None and len(packed[0]) == 3
                    )
                    self.cuda_file_backed_tiles += param in self.spill_parameters
                    if param in self.spill_parameters:
                        self.cuda_file_backed_pinned_staging_bytes = max(
                            self.cuda_file_backed_pinned_staging_bytes,
                            sum(
                                codec.host_transfer.nbytes
                                for codec in self.cuda_adam.codecs
                            ),
                        )
                    self.direct_cuda_gradient_tiles += resident_gradient
                    self.direct_gradient_tiles += (
                        load_gradient is not None and not resident_gradient
                    )
                    continue
            if load_gradient is not None:
                if self.gradient_tile is None or self.gradient_tile.numel() < count:
                    self.gradient_tile = torch.empty(
                        count, dtype=torch.bfloat16, pin_memory=True
                    )
                grad = self.gradient_tile[:count]
                load_gradient(begin, grad)
            if self.scratch is None or self.scratch.shape[1] < count:
                self.scratch = torch.empty(
                    (2, count), dtype=torch.bfloat16, device="cpu"
                )
            tiles = tuple(self.scratch[:, :count].unbind())
            if load_weight is None:
                weight_part = weight[begin:end]
            else:
                if self.weight_tile is None or self.weight_tile.numel() < count:
                    self.weight_tile = torch.empty(
                        count, dtype=torch.bfloat16, pin_memory=True
                    )
                weight_part = self.weight_tile[:count]
                load_weight(begin, weight_part)
            if (
                self.chunk_local
                and native_update is not None
                and previous is not None
                and param not in self.spill_parameters
                and count % 16 == 0
                and not any(torch.is_tensor(batches[index][1]) for batches in previous)
            ):
                start = time.perf_counter()
                encoded = self.codec.update_batch(
                    weight_part,
                    grad,
                    tuple(batches[index] for batches in previous),
                    tiles,
                    *native_update,
                )
                for before, after, batch in zip(previous, saved, encoded, strict=True):
                    before[index] = None
                    after.append(batch)
                self.chunk_local_seconds += time.perf_counter() - start
                self.chunk_local_tiles += 1
                if save_weight is not None:
                    save_weight(begin, weight_part)
                continue
            if previous is not None:
                for moment, (batches, tile) in enumerate(
                    zip(previous, tiles, strict=True)
                ):
                    self.unpack(batches[index], tile, moment=moment)
                    batches[index] = None
            adam_update(weight_part, grad, tiles)
            if save_weight is not None:
                save_weight(begin, weight_part)
            for batches, tile, region in zip(saved, tiles, regions, strict=True):
                # A fixed slot per tile keeps this write away from all the
                # packed tiles that the current update has yet to decode.
                batches.append(self.pack(tile, region, 2 * begin))
        state.update(zip(keys, saved, strict=True))
        for region in regions:
            if region is not None:
                region.madvise(mmap.MADV_DONTNEED)

    def prepare_stock(self, optimizer):
        for group in optimizer.param_groups:
            for param in group["params"]:
                state = optimizer.state.get(param)
                if param.grad is None or not state or "packed_exp_avg" not in state:
                    continue
                begin = time.perf_counter()
                for moment, key in enumerate(MOMENTS):
                    output = torch.empty_like(param)
                    batches = state.pop("packed_" + key)
                    parts = (
                        part
                        for part in output.view(-1).split(BATCH_ELEMENTS)
                        if part.numel()
                    )
                    for batch, part in zip(batches, parts, strict=True):
                        self.decode_batch(batch, part, moment=moment)
                    state[key] = output
                self.decode_seconds += time.perf_counter() - begin

    def store_stock(self, optimizer):
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                begin = time.perf_counter()
                state = optimizer.state[param]
                for key in MOMENTS:
                    state["packed_" + key] = self.codec.pack(state.pop(key))
                self.encode_seconds += time.perf_counter() - begin

    def phase_times(self):
        times = {
            "distill.zero3_adam_encode": self.encode_seconds,
            "distill.zero3_adam_decode": self.decode_seconds,
        }
        if self.chunk_local:
            times["distill.zero3_adam_chunk_local"] = self.chunk_local_seconds
        if self.cuda_adam is not None:
            times["distill.zero3_adam_cuda_streamed"] = self.cuda_seconds
        return times

    def stats(self, optimizer):
        total = spilled = pinned = pinned_indices = 0
        seen_deferred = set()
        for param, state in optimizer.state.items():
            for key in MOMENTS:
                for tile in state.get("packed_" + key, ()):
                    payload, offsets = tile[:2]
                    if len(tile) == 3:
                        location = payload.data_ptr()
                        if location in seen_deferred:
                            continue
                        seen_deferred.add(location)
                    total += payload.nbytes
                    if torch.is_tensor(offsets):
                        total += offsets.nbytes
                        if offsets.is_pinned():
                            pinned_indices += offsets.nbytes
                    if (param, key) in self.mappings:
                        spilled += payload.nbytes
                    if param in self.pinned_parameters and payload.is_pinned():
                        pinned += payload.untyped_storage().nbytes()
        stats = {
            "encode_seconds": self.encode_seconds,
            "decode_seconds": self.decode_seconds,
            "dense_tile_bytes": self.scratch.nbytes if self.scratch is not None else 0,
            "packed_tensor_bytes": total,
            "file_backed_packed_bytes": spilled,
            "file_backing_capacity_bytes": sum(
                len(region) for region in self.mappings.values()
            ),
            "pinned_moment_payload_capacity_bytes": pinned,
            "pinned_moment_index_bytes": pinned_indices,
            "pinned_moment_dense_budget_used_bytes": 2
            * sum(param.nbytes for param in self.pinned_parameters),
        }
        if self.chunk_local:
            stats.update(
                chunk_local_seconds=self.chunk_local_seconds,
                chunk_local_tiles=self.chunk_local_tiles,
            )
        if self.cuda_adam is not None:
            stats.update(
                cuda_streamed_seconds=self.cuda_seconds,
                cuda_streamed_tiles=self.cuda_tiles,
                direct_packed_gradient_tiles=self.direct_gradient_tiles,
                direct_cuda_gradient_tiles=self.direct_cuda_gradient_tiles,
                deferred_first_moment_tiles=self.deferred_first_moment_tiles,
                restored_first_moment_tiles=self.restored_first_moment_tiles,
                cuda_file_backed_tiles=self.cuda_file_backed_tiles,
                cuda_file_backed_pinned_staging_bytes=self.cuda_file_backed_pinned_staging_bytes,
                pinned_gradient_tile_bytes=0
                if self.gradient_tile is None
                else self.gradient_tile.nbytes,
            )
        if self.prefetch_bytes:
            stats.update(
                prefetch_budget_bytes=self.prefetch_bytes,
                prefetched_bytes=self.prefetched_bytes,
                prefetch_errors=self.prefetch_errors,
            )
        return stats

    def close(self, optimizer):
        for (param, key), region in self.mappings.items():
            optimizer.state[param].pop("packed_" + key, None)
            region.close()
        self.mappings.clear()
        self.scratch = None
        self.gradient_tile = None
        self.weight_tile = None
        self.codec.scratch = None
        self.release_cuda_workspace()

    def release_cuda_workspace(self):
        if self.cuda_adam is not None:
            self.cuda_adam.clear()


def select_spill_parameters(parameters, max_bytes):
    """Choose the largest complete subgroups that fit the dense moment budget."""
    selected = []
    for param in sorted(parameters, key=lambda p: p.nbytes, reverse=True):
        size = 2 * param.nbytes
        if 0 < size <= max_bytes:
            selected.append(param)
            max_bytes -= size
    return selected
