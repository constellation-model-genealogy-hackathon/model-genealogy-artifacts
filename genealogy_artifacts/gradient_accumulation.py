"""Accumulate BF16 gradients in pinned host storage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mapped_add(host, gradient, count, block: tl.constexpr, keep_device: tl.constexpr):
    positions = tl.program_id(0) * block + tl.arange(0, block)
    first = tl.load(host + positions, positions < count, 0).to(tl.float32)
    second = tl.load(gradient + positions, positions < count, 0).to(tl.float32)
    accumulated = first + second
    tl.store(host + positions, accumulated, positions < count)
    if keep_device:
        tl.store(gradient + positions, accumulated, positions < count)


def mapped_bf16_add(host, gradient, *, keep_device=False):
    # The caller validates that both views are contiguous BF16 and host is
    # page locked. The reduction stream orders the load, add, and store.
    count = gradient.numel()
    block = 2048
    _mapped_add[(triton.cdiv(count, block),)](
        host, gradient, count, block, keep_device, num_warps=8
    )


class StagedBF16Gradients:
    """Reuse one bounded device staging buffer on the reduction stream."""

    def __init__(self, capacity_bytes, *, duplex=False):
        self.elements = capacity_bytes // (4 if duplex else 2)
        self.duplex = duplex
        self.workspace = None
        self.stream = None

    def __call__(self, host, gradient, *, keep_device=False):
        if self.workspace is None:
            self.stream = torch.cuda.current_stream(gradient.device)
            self.workspace = torch.empty(
                (2, self.elements) if self.duplex else self.elements,
                dtype=torch.bfloat16,
                device=gradient.device,
            )
            if self.duplex:
                self.upload = torch.cuda.Stream(device=gradient.device)
                self.download = torch.cuda.Stream(device=gradient.device)
                self.uploaded = [torch.cuda.Event() for _ in range(2)]
                self.computed = [torch.cuda.Event() for _ in range(2)]
                self.downloaded = [torch.cuda.Event() for _ in range(2)]
        elif self.stream != torch.cuda.current_stream(gradient.device):
            raise RuntimeError("Gradient staging must reuse its original CUDA stream")
        chunks = zip(
            host.split(self.elements), gradient.split(self.elements), strict=True
        )
        if self.duplex:
            self._overlap(chunks, gradient, keep_device)
            return
        for host_chunk, incoming in chunks:
            staging = self.workspace[: incoming.numel()]
            # The same stream orders the pinned copies and addition before
            # the next chunk overwrites the shared device workspace.
            staging.copy_(host_chunk, non_blocking=True)
            result = incoming if keep_device else staging
            torch.add(staging, incoming, out=result)
            host_chunk.copy_(result, non_blocking=True)

    def _overlap(self, chunks, gradient, keep_device):
        # The reduction stream waits for each completed upload. Each slot
        # can be reused after its previous download, while the other slot
        # transfers in the opposite direction.
        self.upload.wait_stream(self.stream)
        for index, (host_chunk, incoming) in enumerate(chunks):
            lane = index % 2
            staging = self.workspace[lane, : incoming.numel()]
            with torch.cuda.stream(self.upload):
                if index >= 2:
                    self.upload.wait_event(self.downloaded[lane])
                staging.copy_(host_chunk, non_blocking=True)
                self.uploaded[lane].record()
            self.stream.wait_event(self.uploaded[lane])
            result = incoming if keep_device else staging
            torch.add(staging, incoming, out=result)
            self.computed[lane].record()
            with torch.cuda.stream(self.download):
                self.download.wait_event(self.computed[lane])
                host_chunk.copy_(result, non_blocking=True)
                self.downloaded[lane].record()
        self.stream.wait_stream(self.download)
        if keep_device:
            gradient.record_stream(self.download)


class PackedGradientAccumulator:
    """Keep BF16 gradients packed between microbatches, with a dense fallback."""

    tile_elements = 16 * 2**20
    minimum_elements = 8 * 2**20
    allocation_alignment = 32 * 2**10  # BF16 elements, 64 KiB in bytes

    def __init__(self, parameters, *, fuse_add=False, duplex=False, compact=False):
        self.sizes = {param.ds_id: param.partition_numel() for param in parameters}
        self.tiles = {}
        self.updates = self.fallbacks = 0
        self.growths = 0
        self.extra_staging_bytes = 0
        self.workspace = None
        self.stream = None
        self.decoded_tile = None
        self.fuse_add = fuse_add
        self.compact = compact
        self.fused_adds = 0
        self.duplex = duplex
        self.downloads = 0
        self.download_stream = None
        self.download_buffers = ()
        self.download_events = ()
        self.pending_by_id = {}

    @staticmethod
    def pinned(count, dtype=torch.bfloat16):
        return torch.empty(count, dtype=dtype, device="cpu", pin_memory=True)

    def setup_device(self, device):
        from .cuda_adam_moments import MomentWorkspace

        if self.workspace is None:
            capacity = min(max(self.sizes.values()), self.tile_elements)
            self.workspace = MomentWorkspace(capacity, device)
            self.dense = torch.empty(capacity, dtype=torch.bfloat16, device=device)
            self.error = torch.zeros((), dtype=torch.int32, device=device)
            if self.duplex:
                self.download_stream = torch.cuda.Stream(device=device)
                self.download_buffers = (
                    self.workspace,
                    MomentWorkspace(capacity, device),
                )
                self.download_events = tuple(
                    torch.cuda.Event() for _ in self.download_buffers
                )
        stream = torch.cuda.current_stream(device)
        if self.stream is not None and self.stream != stream:
            stream.wait_stream(self.stream)
        self.stream = stream

    def accumulate(self, ds_id, gradient, first):
        self.setup_device(gradient.device)
        self.decoded_tile = None
        count = self.sizes[ds_id]
        if gradient.numel() != count or gradient.dtype != torch.bfloat16:
            raise ValueError("Packed gradients require complete BF16 partitions")
        previous = self.tiles.get(ds_id)
        if not first and previous is None:
            raise RuntimeError("Packed gradient did not receive its first microbatch")
        pending = self.pending_by_id.get(ds_id)
        if pending is not None:
            self.stream.wait_event(pending)
        saved = []
        enqueued_download = False
        for index, incoming in enumerate(gradient.view(-1).split(self.tile_elements)):
            prior = None if previous is None else previous[index]
            dense_prior = torch.is_tensor(prior)
            workspace = self.workspace
            if self.duplex:
                slot = self.downloads % len(self.download_buffers)
                workspace = self.download_buffers[slot]
                if self.downloads >= len(self.download_buffers):
                    self.stream.wait_event(self.download_events[slot])
            if not first:
                if self.fuse_add and not dense_prior:
                    self.decode(prior, incoming, add=True, workspace=workspace)
                    self.fused_adds += 1
                else:
                    self.decode(
                        prior, self.dense[: incoming.numel()], workspace=workspace
                    )
                    incoming.add_(self.dense[: incoming.numel()])
            if count < self.minimum_elements or (dense_prior and not first):
                host = self.pinned(incoming.numel()) if prior is None else prior
                host.copy_(incoming, non_blocking=True)
                saved.append(host)
                continue
            offsets = workspace.encode(incoming)
            self.stream.synchronize()
            length = int(offsets[-1])
            used = (length + 1) // 2
            max_capacity = incoming.numel() * 4 // 5
            if used > max_capacity:
                host = prior if dense_prior else self.pinned(incoming.numel())
                host.copy_(incoming, non_blocking=True)
                saved.append(host)
                self.fallbacks += 1
                continue
            if prior is None or dense_prior:
                payload = None
                indices = self.pinned(offsets.numel(), torch.int32)
            else:
                payload, indices, _ = prior
            if payload is None or used > payload.numel():
                if payload is not None:
                    self.growths += 1
                divisor = 200 if self.compact and payload is None else 50
                slack = incoming.numel() // divisor
                blocks = triton.cdiv(used + slack, self.allocation_alignment)
                payload = self.pinned(
                    min(max_capacity, blocks * self.allocation_alignment)
                )
            indices.copy_(offsets)
            target = payload.view(torch.uint8)[:length]
            if self.duplex:
                # Reading the encoded length already waited for this workspace.
                with torch.cuda.stream(self.download_stream):
                    target.copy_(workspace.data[:length], non_blocking=True)
                    self.download_events[slot].record()
                self.downloads += 1
                enqueued_download = True
            else:
                target.copy_(workspace.data[:length], non_blocking=True)
            saved.append((payload, indices, used))
            self.updates += 1
        self.tiles[ds_id] = saved
        if enqueued_download:
            if pending is None:
                pending = self.pending_by_id[ds_id] = torch.cuda.Event()
            pending.record(self.download_stream)

    def decode(self, state, dest, error=None, *, add=False, workspace=None):
        if torch.is_tensor(state):
            dest.copy_(state, non_blocking=True)
        else:
            payload, indices, used = state
            (self.workspace if workspace is None else workspace).decode(
                (payload[:used], indices.view(torch.bfloat16)),
                dest,
                self.error if error is None else error,
                add=add,
            )

    def materialize(self, ds_id, target):
        if ds_id not in self.tiles:
            raise RuntimeError("Packed gradient is missing at the optimizer boundary")
        self.setup_device(self.dense.device)
        if self.download_stream is not None:
            self.stream.wait_stream(self.download_stream)
        self.decoded_tile = None
        for state, dest in zip(
            self.tiles[ds_id], target.split(self.tile_elements), strict=True
        ):
            active = self.dense[: dest.numel()]
            self.decode(state, active)
            dest.copy_(active, non_blocking=True)

    def load_subgroup_tile(self, layout, begin, destination, error=None):
        """Load a contiguous optimizer tile spanning one or more parameters."""
        self.setup_device(self.dense.device)
        if self.download_stream is not None:
            self.stream.wait_stream(self.download_stream)
        end = begin + destination.numel()
        written = 0
        for ds_id, start, stop in layout:
            left, right = max(begin, start), min(end, stop)
            if left >= right:
                continue
            first_tile = left - (left - start) % self.tile_elements
            for tile_start in range(first_tile, right, self.tile_elements):
                index = (tile_start - start) // self.tile_elements
                key = ds_id, index
                active = self.dense[: min(stop - tile_start, self.tile_elements)]
                lo = max(left, tile_start)
                hi = min(right, tile_start + active.numel())
                output = destination[lo - begin : hi - begin]
                if output.is_cuda and output.numel() == active.numel():
                    self.decode(self.tiles[ds_id][index], output, error)
                else:
                    if self.decoded_tile != key:
                        self.decode(self.tiles[ds_id][index], active, error)
                        self.decoded_tile = key
                    output.copy_(
                        active[lo - tile_start : hi - tile_start], non_blocking=True
                    )
                written += hi - lo
        if written != destination.numel():
            raise RuntimeError(
                "Packed gradient tile does not cover the optimizer partition"
            )
        if destination.device.type == "cpu":
            self.finish_materialize()

    def finish_materialize(self):
        self.stream.synchronize()
        if self.download_stream is not None:
            self.download_stream.synchronize()
        if int(self.error):
            raise ValueError("Invalid packed BF16 gradient")

    def clear(self):
        if self.workspace is not None:
            self.finish_materialize()
        self.tiles.clear()
        self.pending_by_id.clear()
        self.download_stream = None
        self.download_buffers = self.download_events = ()
        self.workspace = self.stream = self.dense = self.error = self.decoded_tile = (
            None
        )

    def stats(self):
        dense_bytes = 2 * sum(self.sizes.values())
        pinned_bytes = unused_capacity = 0
        for tiles in self.tiles.values():
            for state in tiles:
                if torch.is_tensor(state):
                    pinned_bytes += state.nbytes
                else:
                    payload, indices, used = state
                    pinned_bytes += payload.nbytes + indices.nbytes
                    unused_capacity += payload.nbytes - used * payload.element_size()
        return {
            "packed_updates": self.updates,
            "dense_fallbacks": self.fallbacks,
            "packed_growths": self.growths,
            "fused_adds": self.fused_adds,
            "duplex_downloads": self.downloads,
            "dense_equivalent_bytes": dense_bytes,
            "pinned_bytes": pinned_bytes,
            "unused_packed_capacity_bytes": unused_capacity,
            "extra_staging_bytes": self.extra_staging_bytes,
            "pinned_bytes_saved": dense_bytes - pinned_bytes - self.extra_staging_bytes,
        }
