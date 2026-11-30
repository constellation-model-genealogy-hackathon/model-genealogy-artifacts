"""Immutable Parquet datasets and count/accounting contracts."""

import hashlib
import sqlite3
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .recipe import allocate, canonical, checksum, new_directory, read_json, write_json
from .responses import lookup, verify
from .tokenization import IGNORE, encode, encode_many

SCHEMA = pa.schema(
    [
        ("request_id", pa.string()),
        ("prompt_id", pa.string()),
        ("family_id", pa.string()),
        ("domain", pa.string()),
        ("teacher", pa.string()),
        ("prompt", pa.string()),
        ("final_answer", pa.string()),
        ("visible_reasoning", pa.string()),
        ("actual_teacher", pa.string()),
        ("actual_provider", pa.string()),
        ("generation_json", pa.string()),
        ("assistant_tokens", pa.int32()),
        ("supervised_tokens", pa.int32()),
        ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
    ]
)


def tokenize_response(tokenizer, row, response, context):
    result = verify(row, response)
    if result != "accepted":
        return result, None
    entry = tokenization_input(row, response)
    try:
        ids, labels = encode(tokenizer, *entry)
    except ValueError:
        return "template_boundary", None
    return check_context(ids, labels, context)


def tokenization_input(row, response):
    reasoning = (
        response["visible_reasoning"]
        if row["response_format"] == "reasoning_and_final"
        else None
    )
    return row["question"], response["final"], reasoning


def check_context(ids, labels, context):
    if len(ids) > context:
        return "over_context", None
    return "accepted", (ids, labels, len(labels) - labels.count(IGNORE))


def tokenize_responses(tokenizer, rows):
    """Run the row verifier before jointly encoding eligible responses."""
    results = []
    inputs = []
    accepted = []
    for index, (row, response, context) in enumerate(rows):
        result = verify(row, response)
        results.append((result, None))
        if result == "accepted":
            inputs.append(tokenization_input(row, response))
            accepted.append((index, context))
    if not inputs:
        return results
    try:
        encodings = list(encode_many(tokenizer, inputs))
    except ValueError:
        # Isolate any malformed template input to its individual request.
        return [tokenize_response(tokenizer, *entry) for entry in rows]
    for (index, context), encoded in zip(accepted, encodings, strict=True):
        if encoded is None:
            results[index] = ("template_boundary", None)
        else:
            results[index] = check_context(*encoded, context)
    return results


def matched_family_quotas(groups, db, tokenizer, recipe):
    """Select the same families and assistant-token counts in every matched run."""
    families = [[row["family_id"] for row in rows] for rows in groups]
    if any(family_ids != families[0] for family_ids in families[1:]):
        raise ValueError(
            "Matched manifests must contain the same ordered prompt families"
        )
    remaining = recipe["supervised_tokens"]
    quotas = {}
    for rows in zip(*groups, strict=True):
        counts = []
        for row in rows:
            response = lookup(db, row)
            if response is None:
                raise ValueError(
                    f"Collect all matched requests before freezing: {row['request_id']}"
                )
            _, encoded = tokenize_response(tokenizer, row, response, recipe["context"])
            counts.append(encoded[2] if encoded else 0)
        tokens = min(remaining, *counts)
        if tokens:
            quotas[rows[0]["family_id"]] = tokens
            remaining -= tokens
        if remaining == 0:
            return quotas
    raise ValueError(f"Matched families fall short by {remaining} supervised tokens")


def retain_target_suffix(labels, count, assistant):
    # Keep the final answer and closing marker when token quotas truncate supervision.
    start = len(labels) - assistant
    masked = assistant - count
    labels[start : start + masked] = [IGNORE] * masked


def packed_table(rows):
    """Construct the same Arrow lists without allocating a Python object per token."""
    lengths = np.fromiter(
        (len(row["input_ids"]) // 4 for row in rows), dtype=np.int64, count=len(rows)
    )
    offsets = np.empty(len(rows) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("A Parquet shard exceeds the Arrow list offset range")
    arrow_offsets = pa.array(offsets.astype(np.int32))
    ids = np.empty(offsets[-1], dtype=np.int32)
    labels = np.full(offsets[-1], IGNORE, dtype=np.int32)
    for row, start, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
        ids[start:end] = np.frombuffer(row["input_ids"], dtype=np.int32)
        target = end - row["supervised_tokens"]
        labels[target:end] = ids[target:end]
    columns = [
        pa.array([row[field.name] for row in rows], type=field.type)
        for field in SCHEMA
        if field.name not in {"input_ids", "labels"}
    ]
    columns.extend(
        pa.ListArray.from_arrays(arrow_offsets, pa.array(array))
        for array in (ids, labels)
    )
    return pa.Table.from_arrays(columns, schema=SCHEMA)


def freeze(
    config,
    metadata,
    rows,
    db,
    tokenizer,
    hashes,
    out,
    shard_rows,
    quotas=None,
    *,
    prepared=False,
    packed=False,
    metrics=None,
):
    recipe = config["recipes"][metadata["recipe"]]
    mix = recipe["mix"]
    cells = {}
    for (domain, teacher, weight), examples, tokens in zip(
        mix,
        allocate(recipe["candidate_prompts"], mix),
        allocate(recipe["supervised_tokens"], mix),
        strict=True,
    ):
        cells[(domain, teacher)] = dict(
            domain=domain,
            teacher=teacher,
            requested_percent=weight,
            requested_examples=examples,
            requested_assistant_tokens=tokens,
            realized_examples=0,
            realized_assistant_tokens=0,
            eligible_examples=0,
            eligible_assistant_tokens=0,
        )
    dispositions = Counter()
    planned = Counter()
    shards = []
    buffer = []

    def flush(staging):
        path = staging / f"part-{len(shards):06d}.parquet"
        with metrics.measure("parquet_assemble") if metrics else nullcontext():
            table = (
                packed_table(buffer)
                if packed
                else pa.Table.from_pylist(buffer, schema=SCHEMA)
            )
        with metrics.measure("parquet_write") if metrics else nullcontext():
            pq.write_table(table, path)
        with metrics.measure("parquet_hash") if metrics else nullcontext():
            digest = checksum(path)
        shards.append({"file": path.name, "sha256": digest, "rows": len(buffer)})
        buffer.clear()

    input_tokens = 0
    families = hashlib.sha256()
    with new_directory(out) as staging:
        for row in rows:
            if prepared:
                row, response, encoded, selected_tokens = row
            else:
                response = lookup(db, row)
                result, encoded = tokenize_response(
                    tokenizer, row, response, recipe["context"]
                )
                if result != "accepted":
                    dispositions[result] += 1
            key = (row["domain"], row["teacher"])
            planned[key] += 1
            cell = cells[key]
            if encoded is None:
                continue
            if packed:
                ids, assistant = encoded
                labels = None
            else:
                ids, labels, assistant = encoded
            cell["eligible_examples"] += 1
            cell["eligible_assistant_tokens"] += assistant
            remaining = (
                cell["requested_assistant_tokens"] - cell["realized_assistant_tokens"]
            )
            supervised = min(assistant, remaining)
            if prepared:
                supervised = selected_tokens
            elif quotas is not None:
                supervised = quotas.get(row["family_id"], 0)
            if not supervised:
                dispositions["eligible_beyond_budget"] += 1
                continue
            if supervised > assistant or supervised > remaining:
                raise ValueError(
                    "Matched family quota exceeds available supervised tokens"
                )
            if not packed:
                retain_target_suffix(labels, supervised, assistant)
            families.update(row["family_id"].encode())
            cell["realized_examples"] += 1
            cell["realized_assistant_tokens"] += supervised
            input_tokens += len(ids) // 4 if packed else len(ids)
            dispositions["selected"] += 1
            buffer.append(
                {
                    "request_id": row["request_id"],
                    "prompt_id": row["prompt_id"],
                    "family_id": row["family_id"],
                    "domain": row["domain"],
                    "teacher": row["teacher"],
                    "prompt": row["question"],
                    "final_answer": response["final"],
                    "visible_reasoning": response.get("visible_reasoning"),
                    "actual_teacher": response.get("actual_model"),
                    "actual_provider": response.get("actual_provider"),
                    "generation_json": canonical(response["generation"]),
                    "assistant_tokens": assistant,
                    "supervised_tokens": supervised,
                    "input_ids": ids,
                    "labels": labels,
                }
            )
            if len(buffer) == shard_rows:
                flush(staging)
        if buffer:
            flush(staging)
        for key, cell in cells.items():
            if not prepared and planned[key] != cell["requested_examples"]:
                raise ValueError(f"Manifest candidate counts differ for {key}")
            if cell["requested_assistant_tokens"] != cell["realized_assistant_tokens"]:
                raise ValueError(
                    f"Insufficient verified assistant tokens for {key}: "
                    f"{cell['realized_assistant_tokens']}/"
                    f"{cell['requested_assistant_tokens']}; {dict(dispositions)}"
                )
        for cell in cells.values():
            examples = sum(c["realized_examples"] for c in cells.values())
            cell["realized_examples_fraction"] = cell["realized_examples"] / examples
            cell["realized_assistant_tokens_fraction"] = (
                cell["realized_assistant_tokens"] / recipe["supervised_tokens"]
            )
        report = {
            **metadata,
            "tokenizer": hashes,
            "shards": shards,
            "cells": list(cells.values()),
            "dispositions": dict(dispositions),
            "input_tokens": input_tokens,
            "supervised_tokens": recipe["supervised_tokens"],
            "selected_families_sha256": families.hexdigest(),
        }
        if prepared:
            report["accounting_scope"] = "selected_snapshot_rows"
        write_json(staging / "dataset.json", report)
        return report


def frozen_shards(directory, report):
    for shard in report["shards"]:
        filename = shard["file"]
        if Path(filename).name != filename:
            raise ValueError(f"Invalid frozen shard filename: {filename}")
        yield Path(directory) / filename, shard


def verify_frozen_shards(directory, report):
    for path, shard in frozen_shards(directory, report):
        if checksum(path) != shard["sha256"]:
            filename = shard["file"]
            raise ValueError(f"Shard checksum mismatch for {filename}")


def checked_dataset(directory):
    report = read_json(Path(directory) / "dataset.json")
    verify_frozen_shards(directory, report)
    return report


def frozen_batches(directory, report, columns=None):
    for path, shard in frozen_shards(directory, report):
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != shard["rows"]:
            raise ValueError(f"Shard row count mismatch for {shard['file']}")
        yield from parquet.iter_batches(batch_size=1024, columns=columns)


def frozen_rows(directory, report, columns=None):
    for batch in frozen_batches(directory, report, columns):
        yield from batch.to_pylist()


def account(directories, scratch):
    """Count reusable selected teacher outputs by request and exposure by dataset."""
    exposure = Counter()
    seen = set()
    with sqlite3.connect(scratch) as db:
        db.execute(
            "CREATE TEMP TABLE pool (id TEXT PRIMARY KEY, teacher TEXT, tokens INTEGER)"
        )
        for directory in directories:
            report = checked_dataset(directory)
            key = (report["recipe_sha256"], report["recipe"])
            if key in seen:
                raise ValueError(f"Duplicate dataset in exposure accounting: {key}")
            seen.add(key)
            for row in frozen_rows(
                directory,
                report,
                [
                    "request_id",
                    "actual_teacher",
                    "assistant_tokens",
                    "supervised_tokens",
                ],
            ):
                teacher = row["actual_teacher"]
                exposure[teacher or "independent"] += row["supervised_tokens"]
                if teacher is not None:
                    db.execute(
                        "INSERT OR IGNORE INTO pool VALUES (?, ?, ?)",
                        (row["request_id"], teacher, row["assistant_tokens"]),
                    )
        unique = {
            teacher: {"examples": examples, "assistant_tokens": tokens}
            for teacher, examples, tokens in db.execute(
                "SELECT teacher, COUNT(*), SUM(tokens) FROM pool GROUP BY teacher"
            )
        }
    return {
        "unique_selected_teacher_output": unique,
        "total_student_supervised_exposure": dict(exposure),
    }
