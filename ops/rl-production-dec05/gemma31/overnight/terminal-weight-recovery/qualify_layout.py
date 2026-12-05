"""Verify every emitted BF16 element, padding and CRC failure using a 16-rank CPU fixture."""

import base64
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import zlib

import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[3] / "rl-16-dec05-france"),
    str(Path(__file__).resolve().parents[3] / "apertus-prod-dec04"),
]
from recover import Entry, materialize, put


class Fragment:
    def __init__(self, groups):
        self.data = b"".join(groups)
        self.http = SimpleNamespace(close=lambda: None)

    def prefetched_blocks(self, start, end, pool, **kwargs):
        for off in range(start, end, 12):
            yield self.data[off : min(end, off + 12)]


def fixture():
    tensors = {}
    inputs = {}
    groups = []
    # Indexed rank-local subgroups include unequal sample sizes and entirely padded peers.
    for gid, counts in enumerate(((17, 32, 4), (65, 1, 272), (8, 9))):
        group = []
        position = 0
        for j, n in enumerate(counts):
            name = f"parameter_{gid}_{j}"
            public_name = f"weights-{len(tensors) + 1:05d}.safetensors"
            values = torch.randn(n, generator=torch.Generator().manual_seed(91 + n))
            inputs[name] = values
            raw = json.dumps(
                {name: dict(dtype="BF16", shape=[n], data_offsets=[0, 2 * n])},
                separators=(",", ":"),
            ).encode()
            raw += b" " * (-len(raw) % 8)
            pub = dict(
                name=public_name,
                header_b64=base64.b64encode(raw).decode(),
                size=8 + len(raw) + 2 * n,
            )
            tensors[name] = ({}, pub, (n,))
            width = (n + 15) // 16
            group.append(Entry(name, (n,), n, width, gid, position, {}, pub))
            position += width
        groups.append(group)
    storage = []
    layout = []
    for rank in range(16):
        chunks = []
        descriptors = []
        off = 0
        for group in groups:
            parts = []
            for e in group:
                local = torch.full((e.per_rank,), float("nan"))
                real = inputs[e.key][rank * e.per_rank : (rank + 1) * e.per_rank]
                local[: len(real)] = real
                parts.append(local.numpy().tobytes())
            chunk = b"".join(parts)
            descriptors.append((off, len(chunk) // 4, zlib.crc32(chunk)))
            off += len(chunk)
            chunks.append(chunk)
        storage.append(chunks)
        layout.append(descriptors)
    return SimpleNamespace(
        headers=tensors,
        buf={},
        groups=groups,
        entries=sum(groups, []),
        ranges=layout,
        pointer_raw=b"controlled immutable 16-rank source",
        tag="control",
        file=lambda rank: Fragment(storage[rank]),
    ), inputs


def main():
    torch.set_num_threads(1)
    source, expected = fixture()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        materialize(source, root)
        for e in source.entries:
            raw = (root / "weights" / e.public["name"]).read_bytes()
            offset = 8 + struct.unpack("<Q", raw[:8])[0]
            assert (
                raw[offset:]
                == expected[e.key]
                .to(torch.bfloat16)
                .view(torch.uint16)
                .numpy()
                .tobytes()
            )
        materialize(source, root)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        off, n, _ = source.ranges[13][1]
        source.ranges[13][1] = (off, n, 0)
        try:
            materialize(source, root)
        except ValueError as error:
            assert "checksum differs" in str(error)
        else:
            raise ValueError("Corrupt source CRC was accepted")
        assert not (root / "weights-written.json").exists()
    put(
        Path(__file__).with_name("layout-qualification.json"),
        dict(
            world=16,
            subgroups=3,
            parameters=len(source.entries),
            exact_bf16_output_elements=sum(e.count for e in source.entries),
            all_logical_ranks=True,
            padded_and_empty_slices=True,
            completed_cursor_retry=True,
            corrupt_nonroot_master_rejected=True,
        ),
    )


if __name__ == "__main__":
    main()
