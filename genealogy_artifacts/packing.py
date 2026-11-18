"""Deterministic packed batch schedules shared by both distributed backends."""

import random
from dataclasses import dataclass

import torch

from .frozen import frozen_rows
from .recipe import identity
from .tokenization import IGNORE


@dataclass
class PackedData:
    rows: list
    packs: list
    digest: str

    def steps(self, width):
        return (len(self.packs) + width - 1) // width

    def microbatch(self, position, count):
        packs = self.packs[position : position + count]
        return [self.rows[index] for pack in packs for index in pack]

    def statistics(self, position, width):
        lengths, targets = [], 0
        for row in self.microbatch(position, width):
            lengths.append(len(row["input_ids"]))
            targets += row["supervised_tokens"]
        return {
            "examples": len(lengths),
            "input_tokens": sum(lengths),
            "supervised_tokens": targets,
            "causal_attention_pairs": sum(n * (n + 1) // 2 for n in lengths),
        }

    def next_request(self, position):
        if position >= len(self.packs):
            return None
        return self.rows[self.packs[position][0]]["request_id"]


def prepare_packs(directory, report, context, seed, vocab_size, output_vocab_size):
    columns = ["request_id", "input_ids", "labels", "supervised_tokens"]
    rows = list(frozen_rows(directory, report, columns))
    if len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError("Dataset contains duplicate request IDs")
    if sum(row["supervised_tokens"] for row in rows) != report["supervised_tokens"]:
        raise ValueError("Dataset supervised-token accounting differs from rows")
    random.Random(seed).shuffle(rows)
    packs, used = [], context
    for index, row in enumerate(rows):
        ids, labels = row["input_ids"], row["labels"]
        if (
            not ids
            or len(ids) > context
            or len(ids) != len(labels)
            or labels[0] != IGNORE
            or any(token < 0 or token >= vocab_size for token in ids)
            or any(
                label != IGNORE and (label != token or label >= output_vocab_size)
                for token, label in zip(ids, labels, strict=True)
            )
            or row["supervised_tokens"] != sum(x != IGNORE for x in labels)
            or row["supervised_tokens"] == 0
        ):
            raise ValueError(f"Invalid packed example {row['request_id']}")
        if used + len(ids) > context:
            packs.append([])
            used = 0
        packs[-1].append(index)
        used += len(ids)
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


def collate(rows, device, attention, dummy_token=0):
    """Flatten whole examples and give FlashAttention explicit varlen boundaries."""
    rows = rows or [{"input_ids": [dummy_token], "labels": [IGNORE]}]
    ids, labels, positions, boundaries = [], [], [], [0]
    for row in rows:
        ids.extend(row["input_ids"])
        labels.extend(row["labels"])
        positions.extend(range(len(row["input_ids"])))
        boundaries.append(len(ids))
    batch = {
        "input_ids": torch.tensor([ids], dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "position_ids": torch.tensor([positions], dtype=torch.long, device=device),
    }
    if attention.startswith("flash_attention_") or "flash-attn" in attention:
        cumulative = torch.tensor(boundaries, dtype=torch.int32, device=device)
        maximum = max(end - start for start, end in zip(boundaries, boundaries[1:]))
        batch.update(
            cu_seq_lens_q=cumulative,
            cu_seq_lens_k=cumulative,
            max_length_q=maximum,
            max_length_k=maximum,
        )
    else:
        # Offline reference for the exact same pack, with an additive block mask.
        mask = torch.full((len(ids), len(ids)), float("-inf"), device=device)
        for start, end in zip(boundaries, boundaries[1:]):
            mask[start:end, start:end] = torch.full(
                (end - start, end - start), float("-inf"), device=device
            ).triu(diagonal=1)
        batch["attention_mask"] = mask[None, None]
    return batch
