"""Compare staged tensor slices with fresh reads of the pinned terminal master storages."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
import sys

import torch
import recover as rec


def check(lane):
    work = rec.ROOT / lane / "work"
    proof = rec.read(work / "verified.json")
    source = rec.read(rec.ROOT / lane / "16/source.json")
    raw = (rec.ROOT / lane / "16/native-pointer.json").read_bytes()
    ptr = rec.json.loads(raw)
    assert (
        proof["source_pointer_sha256"]
        == hashlib.sha256(raw).hexdigest()
        == source["pointer_sha256"]
    )
    files = {rec.Path(r["path"]).name: r for rows in source["host_files"] for r in rows}
    key = "zero_pp_rank_0_mp_rank_00_model_states.pt"
    metadata_raw = rec.store.bytes_at(files[key]["path"])
    assert rec.digest(metadata_raw) == ptr["checkpoint_files"][key]["sha256"]
    model = torch.load(io.BytesIO(metadata_raw), weights_only=True, map_location="cpu")
    inv = rec.read(work / "inventory.json")
    inventory = {
        next(iter(rec.json.loads(rec.base64.b64decode(r["header_b64"])))): r
        for r in inv["files"]
    }

    def rank(i):
        row = files[f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt"]
        file = rec.RangeFile(row["path"], row["bytes"])
        try:
            groups = rec.master_layout(file)
            matches = 0
            for (start, _, _), shapes in zip(
                groups, model["param_shapes"], strict=True
            ):
                name = max(shapes, key=lambda k: math.prod(shapes[k]))
                preceding = 0
                for key, shape in shapes.items():
                    if key == name:
                        break
                    preceding += (math.prod(shape) + 15) // 16
                n = math.prod(shapes[name])
                partition = (n + 15) // 16
                real = min(partition, n - i * partition)
                assert real >= 64
                r = inventory[name]
                base = r["size"] - 2 * n
                with (work / "weights" / r["name"]).open("rb") as staged:
                    for off in (0, real - 32):
                        lo = start + 4 * (preceding + off)
                        raw = b"".join(file.blocks(lo, lo + 4 * 32))
                        staged.seek(base + 2 * (i * partition + off))
                        assert staged.read(2 * 32) == rec.original.bf16(raw)
                        matches += 1
            return matches
        finally:
            file.http.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        matches = sum(pool.map(rank, [0, 7, 8, 15]))
    assert matches == 64
    rec.put(
        work / "terminal-slices.json",
        dict(
            time=rec.time.time(),
            tag=ptr["tag"],
            source_pointer_sha256=source["pointer_sha256"],
            checked_source_fp32_bytes=matches * 32 * 4,
            matching_terminal_bf16_values=matches * 32,
            logical_ranks=[0, 7, 8, 15],
            large_tensors=8,
            checks=matches,
        ),
    )


if __name__ == "__main__":
    check(sys.argv[1])
