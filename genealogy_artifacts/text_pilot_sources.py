"""Sample the pinned text-pilot sources using bounded remote reads."""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem

from .prompts import normalized
from .recipe import canonical, identity

SOURCES = {
    "math": (
        "project-numina/NuminaMath-1.5",
        "1b05109f9e5c1ad06c0663519502416c30b300f8",
    ),
    "reasoning": (
        "facebook/natural_reasoning",
        "99eea5dc6bfa45a925eb42600e81dc90377ba237",
    ),
    "if": (
        "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
        "1a9454ed054b8544503ab8d8c0a519d141a44c5b",
    ),
}
FILES = {
    "reasoning": (("full.jsonl", 4_197_234_110, 16),),
    "if": (
        ("data/reasoning_off.jsonl", 5_955_778_329, 8),
        ("data/reasoning_on.jsonl", 10_063_505_181, 12),
    ),
}
MULTIPART = re.compile(
    r"(?:^|\s|\$)(?:\(?[a-cA-C]\)|\((?:[ivxIVX]{1,3}|[1-9])\)|[（(][ⅠⅡⅢⅣⅤⅥ][）)])"
)
CHOICES = re.compile(r"(?:^|\s)[A-D]\s*[:：.．、](?=\s|\$)")


def math_rows(multiplier=1):
    model, revision = SOURCES["math"]
    fs = HfFileSystem(token=False)
    for shard in range(3):
        filename = f"data/train-{shard:05d}-of-00003.parquet"
        uri = f"datasets/{model}@{revision}/{filename}"
        with fs.open(uri, "rb", block_size=256 * 1024, cache_type="none") as stream:
            parquet = pq.ParquetFile(stream)
            count = parquet.num_row_groups
            groups = sorted({(2 * i + 1) * count // 12 for i in range(6)})
            for group in groups:
                size = parquet.metadata.row_group(group).num_rows
                indices = sorted(
                    random.Random(91 * shard + group).sample(
                        range(size), min(44 * multiplier, size)
                    )
                )
                values = parquet.read_row_group(
                    group, columns=["problem", "answer", "problem_is_valid"]
                ).take(indices)
                for index, row in zip(indices, values.to_pylist(), strict=True):
                    yield f"{filename}:{group}:{index}", row


def jsonl_window(dataset, revision, filename, size, start):
    end = min(size - 1, start + 192 * 1024 - 1)
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}"
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=(8, 30)) as r:
        r.raise_for_status()
        if r.status_code != 206 or r.headers.get("Content-Range") != (
            f"bytes {start}-{end}/{size}"
        ):
            raise ValueError(f"Expected the pinned byte range for {filename}")
        data = r.raw.read(end - start + 2)
    if len(data) != end - start + 1:
        raise ValueError(f"Incomplete range for {filename}")
    offset = start
    rows = []
    for i, line in enumerate(data.split(b"\n")[:-1]):
        if i:
            rows.append((f"{filename}:{offset}", json.loads(line)))
        offset += len(line) + 1
    if len(rows) > 36:
        rows = random.Random(start).sample(rows, 36)
    return rows


def jsonl_rows(kind, multiplier=1):
    dataset, revision = SOURCES[kind]
    windows = [
        (filename, size, (2 * i + 1) * size // (2 * count))
        for filename, size, base in FILES[kind]
        for count in (base * multiplier,)
        for i in range(count)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(jsonl_window, dataset, revision, filename, size, start)
            for filename, size, start in windows
        ]
        for future in futures:
            yield from future.result()


def instruction_target(row):
    messages = row["messages"]
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list):
        return None
    prefix = []
    target = None
    for message in messages:
        if not isinstance(message, dict):
            return target
        role, content = message.get("role"), message.get("content")
        if role not in {"user", "system", "assistant"} or not isinstance(content, str):
            return target
        if (
            role == "assistant"
            and content.strip()
            and prefix
            and prefix[-1]["role"] == "user"
        ):
            target = (prefix[:], content)
        prefix.append({"role": role, "content": content})
    return target


def example(kind, row_id, row):
    if kind == "if":
        target = instruction_target(row)
        if target is None:
            return None
        messages, answer = target
    elif kind == "math":
        question = str(row["problem"] or "").strip()
        answer = str(row["answer"] or "").strip().strip("$").strip()
        if (
            row["problem_is_valid"] != "Yes"
            or answer.lower() in {"", "proof", "notfound"}
            or len(MULTIPART.findall(question)) > 1
            or len(CHOICES.findall(question)) > 1
            or re.search(
                r"\b(?:prove|show that|provide an example|disprove)\b", question, re.I
            )
        ):
            return None
        messages = [{"role": "user", "content": question}]
    else:
        question = str(row["question"] or "").strip()
        answer = str(row["reference_answer"] or "").strip()
        messages = [{"role": "user", "content": question}]
    user = [message["content"] for message in messages if message["role"] == "user"]
    if (
        not user
        or not user[0].strip()
        or not answer
        or any("<|" in message["content"] for message in messages)
    ):
        return None
    dataset, revision = SOURCES[kind]
    return {
        "kind": kind,
        "dataset": dataset,
        "revision": revision,
        "row": row_id,
        "family": identity(normalized(user[0])),
        "messages": messages,
        "reference": answer,
        **(
            {"if_checks": row["verifier_metadata"]}
            if kind == "if" and row.get("verifier_metadata")
            else {}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SOURCES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--multiplier", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.multiplier <= 8:
        raise ValueError("Source sampling multiplier must be 1 through 8")
    rows = (
        math_rows(args.multiplier)
        if args.kind == "math"
        else jsonl_rows(args.kind, args.multiplier)
    )
    candidates = {}
    for row_id, row in rows:
        if record := example(args.kind, row_id, row):
            candidates.setdefault(record["family"], record)
    with args.out.open("x", encoding="utf-8") as stream:
        for record in candidates.values():
            stream.write(canonical(record) + "\n")
    print(f"{args.kind}: {len(candidates)} unique candidates")


if __name__ == "__main__":
    main()


def passes_if_checks(metadata, reply, key):
    from .posttrain_data import instruction_task

    try:
        task = instruction_task(metadata, key, nemotron=True)
        return task.score(reply) == 1
    except (
        ImportError,
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        RuntimeError,
    ):
        # No usable deterministic result. Semantic grading still sees the full prefix.
        return None
