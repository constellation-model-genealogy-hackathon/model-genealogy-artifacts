"""Deterministic packed batch schedules shared by both distributed backends."""

import random
from bisect import bisect_left, insort
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from .attention import FLEX_FA4, NativePackedMask, fa4_runtime, packed_block_mask
from .frozen import frozen_batches
from .recipe import identity
from .tokenization import IGNORE

STAT_FIELDS = (
    "examples",
    "input_tokens",
    "supervised_tokens",
    "causal_attention_pairs",
)


@dataclass
class PackedData:
    rows: list
    packs: list
    digest: str
    epochs: int = 1

    def __len__(self):
        return len(self.packs) * self.epochs

    def steps(self, width):
        return (len(self) + width - 1) // width

    def pack_window(self, position, count):
        if self.epochs == 1:
            return self.packs[position : position + count]
        count = min(count, len(self) - position)
        if count <= 0:
            return []
        size = len(self.packs)
        start = position % size
        end = start + count
        if end <= size:
            return self.packs[start:end]
        passes, tail = divmod(end - size, size)
        return self.packs[start:] + self.packs * passes + self.packs[:tail]

    def microbatch(self, position, count):
        return [
            self.rows[index]
            for pack in self.pack_window(position, count)
            for index in pack
        ]

    @cached_property
    def _cumulative_statistics(self):
        # The pack schedule stays fixed when the caller extends the epoch count.
        totals = [(0, 0, 0, 0)]
        for pack in self.packs:
            examples, tokens, targets, pairs = totals[-1]
            examples += len(pack)
            for index in pack:
                row = self.rows[index]
                length = len(row["input_ids"])
                tokens += length
                targets += row["supervised_tokens"]
                pairs += length * (length + 1) // 2
            totals.append((examples, tokens, targets, pairs))
        return totals

    def statistics(self, position, width):
        stop = position + width
        if self.epochs == 1:
            position, stop, _ = slice(position, stop).indices(len(self.packs))
        else:
            stop = min(stop, len(self))
        if stop <= position or not self.packs:
            return dict.fromkeys(STAT_FIELDS, 0)
        cycles, tail = divmod(stop, len(self.packs))
        start_cycles, start = divmod(position, len(self.packs))
        cumulative = self._cumulative_statistics
        # Count complete epochs plus the difference between the two partial epochs.
        visits = cycles - start_cycles
        return {
            field: visits * full + right - left
            for field, full, right, left in zip(
                STAT_FIELDS,
                cumulative[-1],
                cumulative[tail],
                cumulative[start],
                strict=True,
            )
        }

    def next_request(self, position):
        if position >= len(self):
            return None
        return self.rows[self.packs[position % len(self.packs)][0]]["request_id"]


def next_fit_packs(lengths, context):
    packs, used = [], context
    for index, length in enumerate(lengths):
        if used + length > context:
            packs.append([])
            used = 0
        packs[-1].append(index)
        used += length
    return packs


def best_fit_packs(lengths, context, window=128, *, max_examples=None):
    packs = []
    for start in range(0, len(lengths), window):
        end = min(len(lengths), start + window)
        bins, remaining = [], []
        # Stable sorting retains the seeded order for equal-length examples.
        for index in sorted(range(start, end), key=lengths.__getitem__, reverse=True):
            length = lengths[index]
            # Order by residual capacity, then by the original bin index to
            # retain the first-bin tie break and exact restart schedule.
            position = bisect_left(remaining, (length, 0))
            if position == len(remaining):
                space, slot = context, len(bins)
                bins.append([])
            else:
                space, slot = remaining.pop(position)
            bins[slot].append(index)
            if max_examples is None or len(bins[slot]) < max_examples:
                insort(remaining, (space - length, slot))
        packs.extend(bins)
    return packs


def token_column(column):
    offsets = column.offsets.to_numpy(zero_copy_only=True)
    start = int(offsets[0])
    tokens = column.values.slice(start, int(offsets[-1]) - start)
    if tokens.null_count:
        raise ValueError("Packed examples cannot contain missing tokens")
    return tokens.to_numpy(zero_copy_only=True), offsets - start if start else offsets


def validate_packed_batch(request_ids, counts, inputs, targets, limits):
    context, vocab_size, output_vocab_size = limits
    ids, offsets = inputs
    labels, label_offsets = targets
    lengths = np.diff(offsets)
    invalid = (lengths <= 0) | (lengths > context) | (lengths != np.diff(label_offsets))
    if invalid.any():
        raise ValueError(f"Invalid packed example {request_ids[invalid.argmax()]}")

    supervised = labels != IGNORE
    invalid = (
        (labels[offsets[:-1]] != IGNORE)
        | (counts <= 0)
        | (np.add.reduceat(supervised, offsets[:-1], dtype=np.int32) != counts)
    )
    if invalid.any():
        raise ValueError(f"Invalid packed example {request_ids[invalid.argmax()]}")

    invalid = (ids < 0) | (supervised & (labels != ids))
    if vocab_size is not None:
        invalid |= ids >= vocab_size
    if output_vocab_size is not None:
        invalid |= supervised & (labels >= output_vocab_size)
    if invalid.any():
        row = np.searchsorted(offsets, invalid.argmax(), side="right") - 1
        raise ValueError(f"Invalid packed example {request_ids[row]}")


def packed_rows(directory, report, *, limits=None):
    columns = ["request_id", "input_ids", "labels", "supervised_tokens"]
    for batch in frozen_batches(directory, report, columns):
        if not len(batch):
            continue
        array_columns = [batch.column(column) for column in columns]
        if any(column.null_count for column in array_columns):
            raise ValueError("Packed examples cannot contain missing fields")
        id_column, input_column, label_column, count_column = array_columns
        request_ids = id_column.to_pylist()
        counts = count_column.to_numpy(zero_copy_only=True)
        inputs, targets = token_column(input_column), token_column(label_column)
        if limits is not None:
            validate_packed_batch(request_ids, counts, inputs, targets, limits)
        ids, offsets = inputs
        labels, label_offsets = targets
        for i, request_id in enumerate(request_ids):
            yield {
                "request_id": request_id,
                "input_ids": ids[offsets[i] : offsets[i + 1]],
                "labels": labels[label_offsets[i] : label_offsets[i + 1]],
                "supervised_tokens": int(counts[i]),
            }


def prepare_packs(
    directory,
    report,
    context,
    seed,
    vocab_size=None,
    output_vocab_size=None,
    *,
    packing="next-fit",
):
    rows = list(
        packed_rows(directory, report, limits=(context, vocab_size, output_vocab_size))
    )
    if len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError("Dataset contains duplicate request IDs")
    if sum(row["supervised_tokens"] for row in rows) != report["supervised_tokens"]:
        raise ValueError("Dataset supervised-token accounting differs from rows")
    random.Random(seed).shuffle(rows)
    lengths = [len(row["input_ids"]) for row in rows]
    packs = next_fit_packs(lengths, context)
    if packing == "best-fit":
        candidate = best_fit_packs(lengths, context)
        if len(candidate) < len(packs):
            packs = candidate
    elif packing != "next-fit":
        raise ValueError(f"Unknown packing strategy {packing!r}")
    if not packs:
        raise ValueError("No packed examples")
    fingerprint = identity(
        [
            [row["request_id"] for row in rows],
            packs,
            context,
            seed,
            report["shards"],
        ]
    )
    return PackedData(rows, packs, fingerprint)


def synthetic_packs(count, seed, vocab_size, length_profile="short", context=4096):
    """Generate deterministic packed workloads with assistant-only labels."""
    if length_profile not in {"short", "mixed", "single", "long-target"}:
        raise ValueError(f"Unknown synthetic length profile {length_profile!r}")
    if context < 128 or (length_profile == "long-target" and context < 33280):
        raise ValueError("Synthetic context is too short for the requested profile")
    rng = random.Random(seed)
    token_rng = np.random.default_rng(seed)
    rows, packs, lengths = [], [], []
    # Reserve space for a long and a medium sequence in each mixed pack.
    prefix = (
        ((context * 5 // 16, context * 17 // 32), (context * 7 // 64, context // 4))
        if length_profile == "mixed"
        else ()
    )
    for _ in range(count):
        pack = []
        remaining = (
            4032
            if context == 4096 and length_profile in {"short", "mixed"}
            else context
        )
        while remaining:
            low, high = prefix[len(pack)] if len(pack) < len(prefix) else (128, 318)
            length = min(remaining, rng.randint(low, high))
            long_target = not pack and length_profile == "long-target"
            if long_target:
                length = 33280
            elif length_profile == "single":
                length = remaining
            if remaining - length < 128:
                length = remaining
            targets = 32768 if long_target else length * 43 // 100
            ids = token_rng.integers(
                256, min(28000, vocab_size), length, dtype=np.int32
            )
            labels = ids.copy()
            labels[:-targets] = IGNORE
            pack.append(len(rows))
            lengths.append(length)
            rows.append(
                {
                    "request_id": str(len(rows)),
                    "input_ids": ids,
                    "labels": labels,
                    "supervised_tokens": targets,
                }
            )
            remaining -= length
        packs.append(pack)
    fingerprint = ["synthetic-v1", seed, vocab_size, lengths]
    if length_profile != "short":
        fingerprint.append(length_profile)
    return PackedData(rows, packs, identity(fingerprint))


def collate(
    rows,
    device,
    attention,
    dummy_token=0,
    *,
    preselect_labels=False,
    pin_memory=False,
    sliding_window=None,
    sliding_block_size=None,
    sequence_size=1,
    sequence_rank=0,
    pad_to=None,
    native_varlen=False,
):
    """Flatten whole examples and preserve their attention boundaries."""
    if native_varlen and (attention != FLEX_FA4 or sequence_size != 1):
        raise ValueError(
            "Native variable-length metadata requires an unsharded FA4 pack"
        )
    rows = list(rows or ())
    empty_pack = not rows
    if empty_pack:
        rows = [{"input_ids": [dummy_token], "labels": [IGNORE]}]
    lengths = [len(row["input_ids"]) for row in rows]
    if native_varlen and min(lengths) <= 0:
        raise ValueError("Native variable-length packs require nonempty examples")
    if pad_to is not None:
        if attention != FLEX_FA4 or not preselect_labels or sequence_size != 1:
            raise ValueError("Fixed packs require preselected, data-parallel FA4 SFT")
        missing = pad_to - sum(lengths)
        if missing < 0:
            raise ValueError("Input rows exceed the static pack size")
        if missing:
            rows.append(
                {"input_ids": [dummy_token] * missing, "labels": [IGNORE] * missing}
            )
            lengths.append(missing)
        # Even an idle rank replays a real block mask with zero supervised labels.
        empty_pack = False
    if sequence_size > 1:
        if not preselect_labels or empty_pack or not 0 <= sequence_rank < sequence_size:
            raise ValueError(
                "Sequence sharding requires a real pack and preselected labels"
            )
        padding = -sum(lengths) % sequence_size
        if padding:
            rows.append(
                {"input_ids": [dummy_token] * padding, "labels": [IGNORE] * padding}
            )
            lengths.append(padding)
    total, maximum = sum(lengths), max(lengths)
    local_width = total // sequence_size
    local_start = sequence_rank * local_width
    token_planes = 2 if preselect_labels else 3
    token_end = token_planes * total
    loss_capacity = 2 * total if preselect_labels else 0
    capacity = token_end + loss_capacity
    pinned = None
    if pin_memory:
        pinned = torch.empty(capacity, device="cpu", dtype=torch.int64, pin_memory=True)
        staging = pinned.numpy()
    else:
        staging = np.empty(capacity, dtype=np.int64)
    tokens = staging[:token_end].reshape(token_planes, total)
    labels = staging[token_end : token_end + total] if preselect_labels else tokens[2]
    positions = np.arange(maximum, dtype=np.int64)
    boundaries = [0]
    for row, length in zip(rows, lengths, strict=True):
        if len(row["labels"]) != length:
            raise ValueError("Packed example has different token and label lengths")
        start = boundaries[-1]
        end = start + length
        tokens[0, start:end] = row["input_ids"]
        tokens[1, start:end] = positions[:length]
        labels[start:end] = row["labels"]
        boundaries.append(end)
    target_end = end = token_end
    hidden_span = None
    if preselect_labels:
        selected = np.flatnonzero(labels != IGNORE)
        if sequence_size > 1:
            # A target belongs to the rank holding its predictor, including the
            # first target just across a sequence-shard boundary.
            selected = selected[
                (selected > local_start) & (selected <= local_start + local_width)
            ]
        target_end += len(selected)
        staging[token_end:target_end] = labels[selected]
        # Targets at contiguous positions can use a view of the preceding
        # hidden states. Other targets use explicit predictor positions.
        if len(selected) and selected[-1] - selected[0] + 1 == len(selected):
            hidden_span = slice(
                int(selected[0]) - 1 - local_start, int(selected[-1]) - local_start
            )
            end = target_end
        else:
            end = target_end + len(selected)
            np.subtract(selected, 1 + local_start, out=staging[target_end:end])
    host = pinned[:end] if pinned is not None else torch.from_numpy(staging[:end])
    packed = host.to(device=device, non_blocking=True)
    tokens = packed[:token_end].view(token_planes, total)
    local = tokens[:, local_start : local_start + local_width]
    batch = {"input_ids": local[:1], "position_ids": local[1:2]}
    if preselect_labels:
        batch["loss_hidden_positions"] = (
            hidden_span if hidden_span is not None else packed[target_end:]
        )
        batch["loss_targets"] = packed[token_end:target_end]
    else:
        batch["labels"] = tokens[2:3]
    if attention == FLEX_FA4:
        if empty_pack:
            batch["empty_pack"] = True
        elif native_varlen:
            bounds = tuple(boundaries)
            geometry = None
            if len(bounds) > 2:
                host_bounds = torch.tensor(
                    bounds, dtype=torch.int32, pin_memory=pin_memory
                )
                geometry = (host_bounds.to(device, non_blocking=True), maximum)
            full = NativePackedMask(bounds, None, geometry)
            batch["attention_mask"] = (
                full
                if sliding_window is None
                else {
                    "full_attention": full,
                    "sliding_attention": NativePackedMask(
                        bounds, sliding_window, geometry
                    ),
                }
            )
        else:
            with torch.autograd.profiler.record_function("distill.fa4_block_mask"):
                block_size = tuple(fa4_runtime(torch.device(device))["block_size"])
                full = packed_block_mask(
                    boundaries, device, block_size, pin_memory=pin_memory
                )
                batch["attention_mask"] = full
                if sliding_window is not None:
                    batch["attention_mask"] = {
                        "full_attention": full,
                        "sliding_attention": packed_block_mask(
                            boundaries,
                            device,
                            sliding_block_size or block_size,
                            pin_memory=pin_memory,
                            window=sliding_window,
                        ),
                    }
    elif attention == "eager":
        # Offline reference for the exact same pack, with an additive block mask.
        mask = torch.full((total, total), float("-inf"), device=device)
        for start, end in zip(boundaries, boundaries[1:]):
            mask[start:end, start:end] = torch.full(
                (end - start, end - start), float("-inf"), device=device
            ).triu(diagonal=1)
        batch["attention_mask"] = mask[None, None]
    else:
        raise ValueError(f"Unknown packed attention {attention!r}")
    return batch
