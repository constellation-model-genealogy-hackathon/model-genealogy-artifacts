"""Receive the private portable restore map from its original checkpoint owner."""

import hashlib
import json
import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor


BLOCK = 256 * 1024
SOURCE_MANIFEST = """
import hashlib, json, sys
full = hashlib.sha256()
parts = []
size = 0
with open(sys.argv[1], 'rb') as stream:
    while data := stream.read(int(sys.argv[2])):
        full.update(data)
        parts.append(hashlib.sha256(data).hexdigest())
        size += len(data)
print(json.dumps(dict(bytes=size, sha256=full.hexdigest(), parts=parts)))
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def receive_map(run, source, target, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("Invalid restore map SHA-256")
    manifest = json.loads(
        run(
            shlex.join(["python3", "-I", "-c", SOURCE_MANIFEST, source, str(BLOCK)]),
            timeout=40,
        )
    )
    size, parts = manifest["bytes"], manifest["parts"]
    if (
        manifest["sha256"] != expected
        or size <= 0
        or len(parts) != (size + BLOCK - 1) // BLOCK
        or not all(re.fullmatch(r"[a-f0-9]{64}", part) for part in parts)
    ):
        raise ValueError("Source range inventory differs from the retained checkpoint")
    details = dict(bytes=size, sha256=expected, ranges=len(parts))
    if (
        target.is_file()
        and target.stat().st_size == size
        and digest(target.read_bytes()) == expected
    ):
        return dict(**details, existing_map=True, reused_ranges=len(parts))

    cache = target.parent / (".restore-ranges-" + expected)
    cache.mkdir(mode=0o700, exist_ok=True)

    def fetch(index):
        path = cache / str(index)
        count = min(BLOCK, size - index * BLOCK)
        if (
            target.is_file()
            and target.stat().st_size == size
            and digest(target.read_bytes()) == expected
        ):
            return None, True
        if (
            path.is_file()
            and path.stat().st_size == count
            and digest(path.read_bytes()) == parts[index]
        ):
            return path, True
        command = shlex.join(
            [
                "dd",
                "if=" + source,
                "bs=" + str(BLOCK),
                "skip=" + str(index),
                "count=1",
                "iflag=fullblock",
                "status=none",
            ]
        )
        for attempt in range(3):
            try:
                raw = run(command, timeout=75)
            except (OSError, subprocess.SubprocessError, RuntimeError):
                if attempt == 2:
                    raise
                continue
            if len(raw) == count and digest(raw) == parts[index]:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(raw)
                os.replace(tmp, path)
                return path, False
        raise ValueError(f"Restore map range {index} failed verification")

    with ThreadPoolExecutor(max_workers=4) as pool:
        received = list(pool.map(fetch, range(len(parts))))
    if any(path is None for path, _ in received):
        if target.stat().st_size != size or digest(target.read_bytes()) != expected:
            raise ValueError("Installed private restore map changed during ranged read")
        return dict(
            **details,
            existing_map=True,
            reused_ranges=sum(used for _, used in received),
        )
    temp = target.with_suffix(target.suffix + ".partial")
    full = hashlib.sha256()
    with temp.open("wb") as out:
        for path, _ in received:
            raw = path.read_bytes()
            out.write(raw)
            full.update(raw)
        out.flush()
        os.fsync(out.fileno())
    if temp.stat().st_size != size or full.hexdigest() != expected:
        raise ValueError("Reassembled private restore map failed verification")
    os.replace(temp, target)
    return dict(
        **details, existing_map=False, reused_ranges=sum(used for _, used in received)
    )
