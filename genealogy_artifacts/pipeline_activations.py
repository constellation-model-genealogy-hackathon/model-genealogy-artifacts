"""Block-scaled E4M3 storage and host offload for saved BF16 activations."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch.multiprocessing.reductions import StorageWeakRef

PAGE = 256 * 1024**2


def flatten_saved_tensor(x):
    x = x.detach()
    shape, stride = tuple(x.shape), tuple(x.stride())
    if torch.ops.aten.is_non_overlapping_and_dense.default(x):
        return x.as_strided((x.numel(),), (1,)), (shape, stride, None)
    unique = tuple(1 if s == 0 else n for n, s in zip(shape, stride))
    span = 1
    disjoint = True
    for s, n in sorted((s, n) for n, s in zip(unique, stride) if n > 1):
        if s < span:
            disjoint = False
        span += (n - 1) * s
    if not disjoint:
        return x.as_strided((span,), (1,)), (shape, stride, None)
    return x.as_strided(unique, stride).contiguous().view(-1), (shape, stride, unique)


def restore_saved_tensor(flat, layout):
    shape, stride, unique = layout
    if unique is None:
        return flat.as_strided(shape, stride)
    value = torch.empty_strided(unique, stride, device=flat.device, dtype=flat.dtype)
    value.copy_(flat.view(unique))
    return value.as_strided(shape, stride)


class HostPages:
    def __init__(self, limit):
        self.pages = []
        self.offset = 0
        self.limit = limit

    def reserve(self, nbytes):
        pieces = []
        while nbytes:
            page, offset = divmod(self.offset, PAGE)
            width = min(nbytes, PAGE - offset)
            if page == len(self.pages):
                if (page + 1) * PAGE > self.limit:
                    raise MemoryError("Pinned activation page limit exceeded")
                self.pages.append(torch.empty(PAGE, dtype=torch.uint8, pin_memory=True))
            pieces.append(self.pages[page].narrow(0, offset, width))
            self.offset += width
            nbytes -= width
        return pieces


BLOCK = 512


@triton.jit
def _encode(x, y, n, block: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, block)
    idx = group * block + col
    val = tl.load(x + idx, mask=idx < n, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(val), axis=0) / 448.0, 1.0e-30)
    dest = y + group * (block + 4)
    tl.store(dest + col, (val / scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    tl.store((dest + block).to(tl.pointer_type(tl.float32)), scale)


@triton.jit
def _decode(x, y, n, block: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, block)
    idx = group * block + col
    src = x + group * (block + 4)
    val = tl.load(src + col).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale = tl.load((src + block).to(tl.pointer_type(tl.float32)))
    tl.store(y + idx, val * scale, mask=idx < n)


def encode(flat):
    blocks = triton.cdiv(flat.numel(), BLOCK)
    out = torch.empty(blocks * (BLOCK + 4), dtype=torch.uint8, device=flat.device)
    _encode[(blocks,)](flat, out, flat.numel(), BLOCK)
    return out


def decode(storage, n, dtype):
    out = torch.empty(n, dtype=dtype, device=storage.device)
    _decode[(triton.cdiv(n, BLOCK),)](storage, out, n, BLOCK)
    return out


class ActivationBudget:
    def __init__(
        self, model, *, host_limit, device_reserve, reuse_pages=True, adaptive=True
    ):
        self.reserved = 0
        self.free_pages = []
        self.reuse_pages = reuse_pages
        self.adaptive = adaptive
        self.guard = device_reserve
        self.host_limit = host_limit
        self.protected = {p.untyped_storage().data_ptr() for p in model.parameters()}
        self.copied = self.encoded = self.original = self.duplicate_bytes = 0


class SavedSlot:
    def __init__(self, budget):
        self.budget = budget
        self.pool = HostPages(budget.host_limit)
        self.stream = torch.cuda.Stream()

    def release(self):
        if not self.budget.reuse_pages or not self.pool.pages:
            return
        # The event covers writes on the spill stream and all restores issued by
        # this backward on the compute stream before another slot writes a page.
        self.stream.wait_stream(torch.cuda.current_stream())
        ready = self.stream.record_event()
        self.budget.free_pages.extend((page, ready) for page in self.pool.pages)
        self.pool.pages.clear()
        self.pool.offset = 0

    @contextmanager
    def hooks(self, model, length, sequence_shards=1, *, flattened_tokens=False):
        padded = triton.cdiv(length, sequence_shards) * sequence_shards
        lengths = {length, padded, padded // sequence_shards}
        if model.config.model_type == "gpt_oss":
            routed = (padded // sequence_shards) * model.config.num_experts_per_tok
            lengths.add(routed)
            for alignment in (16, 32):
                lengths.add(
                    triton.cdiv(routed, alignment) * alignment
                    + alignment * model.config.num_local_experts
                )
        pool = self.pool
        # The scheduler reuses each slot only after its previous backward.
        # Order all new host writes after the previous restores into GPU tensors.
        self.stream.wait_stream(torch.cuda.current_stream())
        pool.offset = 0
        free, cap = torch.cuda.mem_get_info(model.device)
        external = max(0, cap - free - torch.cuda.memory_reserved(model.device))
        saved_views = {}

        def pack(x):
            # A pack hook retaining its input can retain the autograd node that
            # owns the hook payload. Keep only storage for bypassed tensors.
            if (
                not x.is_cuda
                or not x.is_floating_point()
                or x.nbytes < 2**20
                or (
                    lengths.isdisjoint(x.shape)
                    and not (
                        flattened_tokens
                        and x.numel() % (padded // sequence_shards) == 0
                    )
                )
            ):
                return x.detach()
            if x.untyped_storage().data_ptr() in self.budget.protected:
                return x.detach()
            compress = (
                x.dtype == torch.bfloat16 and x.ndim in (2, 3) and x.shape[-1] >= 256
            )
            resident = torch.cuda.memory_allocated() + external
            spill = resident >= cap - self.budget.guard
            if self.budget.adaptive and resident < cap - self.budget.guard - 16 * 2**30:
                compress = False
            if not compress and not spill:
                return x.detach()
            # Q/K/V and gate/up projections can save equal views of a common
            # hidden tensor. A storage weak handle distinguishes reused device
            # addresses without retaining the original activation.
            key = (
                StorageWeakRef(x.untyped_storage()),
                x.storage_offset(),
                x.shape,
                x.stride(),
                x.dtype,
                x._version,
            )
            if key in saved_views:
                self.budget.duplicate_bytes += x.nbytes
                return saved_views[key]
            original, layout = flatten_saved_tensor(x)
            if compress:
                payload = encode(original)
                self.budget.encoded += payload.nbytes
                self.budget.original += original.nbytes
            else:
                payload = original.view(torch.uint8)
            saved = payload
            if spill:
                needed = (pool.offset + payload.nbytes + PAGE - 1) // PAGE
                while len(pool.pages) < needed and self.budget.free_pages:
                    page, ready = self.budget.free_pages.pop()
                    self.stream.wait_event(ready)
                    pool.pages.append(page)
                added = max(0, needed - len(pool.pages)) * PAGE
                if self.budget.reserved + added > self.budget.host_limit:
                    raise MemoryError(
                        f"Saved tensors for a {length}-token pack need "
                        f"{self.budget.reserved + added:,} pinned bytes on this rank. "
                        f"The configured limit is {self.budget.host_limit:,} bytes."
                    )
                pieces = pool.reserve(payload.nbytes)
                self.budget.reserved += added
                self.budget.copied += payload.nbytes
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    cursor = 0
                    for part in pieces:
                        part.copy_(
                            payload[cursor : cursor + part.numel()], non_blocking=True
                        )
                        cursor += part.numel()
                    saved = (pieces, self.stream.record_event(), payload.numel())
                    payload.record_stream(self.stream)
            result = (
                saved,
                original.device,
                original.numel(),
                original.dtype,
                layout,
                compress,
            )
            saved_views[key] = result
            return result

        def unpack(item):
            if torch.is_tensor(item):
                return item
            saved, device, n, dtype, layout, compressed = item
            if torch.is_tensor(saved):
                payload = saved
            else:
                parts, event, numel = saved
                torch.cuda.current_stream(device).wait_event(event)
                payload = torch.empty(numel, device=device, dtype=torch.uint8)
                position = 0
                for part in parts:
                    payload[position : position + part.numel()].copy_(
                        part, non_blocking=True
                    )
                    position += part.numel()
            flat = decode(payload, n, dtype) if compressed else payload.view(dtype)
            return restore_saved_tensor(flat, layout)

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                yield
        finally:
            saved_views.clear()
