"""Lossless pinned BF16 storage in streamed AdamW tile order."""

from types import SimpleNamespace

import torch

from .gradient_accumulation import PackedGradientAccumulator


class PackedWeights:
    """Share one codec workspace across all packed optimizer subgroups."""

    tile_elements = PackedGradientAccumulator.tile_elements

    def __init__(self, sizes, device):
        self.device = torch.device(device)
        self.sizes = tuple(sizes)
        self.setup_staging_peak = 0
        self.setup_mapped_fragments_peak = 0
        self.layouts = []
        partitions = []
        for count in self.sizes:
            if count <= 0:
                raise ValueError("Packed weight subgroups must be nonempty")
            layout = []
            for begin in range(0, count, self.tile_elements):
                end = min(begin + self.tile_elements, count)
                ds_id = len(partitions)
                layout.append((ds_id, begin, end))
                partitions.append(
                    SimpleNamespace(
                        ds_id=ds_id, partition_numel=lambda n=end - begin: n
                    )
                )
            self.layouts.append(tuple(layout))
        self.storage = PackedGradientAccumulator(partitions)

    def initialize(self, subgroup, source):
        if source.numel() != self.sizes[subgroup]:
            raise ValueError("Packed weight source differs from subgroup size")
        for begin, tile in enumerate(source.view(-1).split(self.tile_elements)):
            # The source allocation can be retired immediately after initialization.
            self.save(subgroup, begin * self.tile_elements, tile.to(self.device))
        self.finish()

    def initialize_fragments(self, visit):
        """Fill optimizer tiles from disjoint parameter fragments in file order."""
        partial = {}
        written = set()
        staging = None
        mapped_bytes = 0

        def write(subgroup, begin, source):
            nonlocal staging, mapped_bytes
            end = begin + source.numel()
            if not 0 <= begin < end <= self.sizes[subgroup]:
                raise ValueError("Checkpoint fragment exceeds the packed subgroup")
            first = begin // self.tile_elements
            stop = (end - 1) // self.tile_elements + 1
            for ds_id, start, limit in self.layouts[subgroup][first:stop]:
                if ds_id in written:
                    raise ValueError(
                        "Checkpoint attempted to write a completed weight tile"
                    )
                lo, hi = max(start, begin), min(limit, end)
                piece = source.view(-1)[lo - begin : hi - begin]
                count = limit - start
                if piece.numel() != count:
                    fragments, elements = partial.get(ds_id, ([], 0))
                    fragments.append((lo - start, piece))
                    elements += piece.numel()
                    mapped_bytes += piece.nbytes
                    self.setup_mapped_fragments_peak = max(
                        self.setup_mapped_fragments_peak,
                        mapped_bytes,
                    )
                    if elements < count:
                        partial[ds_id] = fragments, elements
                        continue
                    if staging is None or staging.numel() < count:
                        staging = self.storage.pinned(count)
                        self.setup_staging_peak = staging.nbytes
                    cursor = 0
                    for offset, fragment in sorted(fragments, key=lambda pair: pair[0]):
                        if offset != cursor or offset + fragment.numel() > count:
                            raise ValueError(
                                "Overlapping or incomplete packed weight fragments"
                            )
                        cursor += fragment.numel()
                        staging[offset:cursor].copy_(fragment)
                    partial.pop(ds_id, None)
                    mapped_bytes -= 2 * count
                    piece = staging[:count]
                elif ds_id in partial:
                    raise ValueError(
                        "Checkpoint attempted to overwrite a partial weight tile"
                    )
                self.save(subgroup, start, piece.to(self.device))
                written.add(ds_id)

        visit(write)
        if partial or len(written) != len(self.storage.sizes):
            raise ValueError("Checkpoint did not fill every packed weight tile")
        self.finish()

    def load(self, subgroup, begin, dest, error=None):
        end = begin + dest.numel()
        if not dest.is_contiguous() or dest.dtype != torch.bfloat16:
            raise ValueError("Packed weights require a contiguous BF16 destination")
        if not 0 <= begin < end <= self.sizes[subgroup]:
            raise ValueError("Packed weight fetch exceeds subgroup bounds")
        first = begin // self.tile_elements
        stop = (end - 1) // self.tile_elements + 1
        layout = self.layouts[subgroup][first:stop]
        self.storage.load_subgroup_tile(layout, begin, dest.view(-1), error)

    def save(self, subgroup, begin, updated):
        if begin % self.tile_elements or not 0 <= begin < self.sizes[subgroup]:
            raise ValueError("Packed weight writes must start at a tile boundary")
        ds_id, _, end = self.layouts[subgroup][begin // self.tile_elements]
        if updated.numel() != end - begin or updated.dtype != torch.bfloat16:
            raise ValueError("Packed weight writes must cover a complete BF16 tile")
        self.storage.accumulate(
            ds_id, updated.view(-1).to(self.device, non_blocking=True), first=True
        )

    def finish(self):
        self.storage.finish_materialize()

    def clear(self):
        self.storage.clear()

    def state_dict(self):
        self.finish()
        return {
            "version": 1,
            "subgroup_sizes": self.sizes,
            "tile_elements": self.tile_elements,
            "tiles": [self.storage.tiles[ds_id][0] for ds_id in self.storage.sizes],
        }

    def load_state_dict(self, state):
        if (
            state["version"] != 1
            or state["subgroup_sizes"] != self.sizes
            or state["tile_elements"] != self.tile_elements
            or len(state["tiles"]) != len(self.storage.sizes)
        ):
            raise ValueError("Checkpoint changed the packed BF16 weight layout")
        self.storage.setup_device(self.device)
        self.finish()

        def valid(tensor, dtype):
            return (
                torch.is_tensor(tensor)
                and tensor.device.type == "cpu"
                and tensor.dtype == dtype
                and tensor.ndim == 1
                and tensor.is_contiguous()
            )

        restored = {}
        for (ds_id, count), tile in zip(
            self.storage.sizes.items(), state["tiles"], strict=True
        ):
            if torch.is_tensor(tile):
                if not valid(tile, torch.bfloat16) or tile.numel() != count:
                    raise ValueError(
                        "Invalid dense BF16 weight tile in packed checkpoint"
                    )
                restored[ds_id] = [tile.pin_memory()]
                continue
            payload, offsets, used = tile
            if (
                not valid(payload, torch.bfloat16)
                or not valid(offsets, torch.int32)
                or offsets.numel() != (count + 255) // 256 + 1
                or type(used) is not int
                or not 0 < used <= payload.numel() < count
                or int(offsets[0]) != 0
                or (int(offsets[-1]) + 1) // 2 != used
            ):
                raise ValueError("Invalid packed BF16 weight tile in checkpoint")
            restored[ds_id] = [(payload.pin_memory(), offsets.pin_memory(), used)]
        self.storage.tiles = restored
        self.storage.decoded_tile = None

    def stats(self):
        return self.storage.stats()
