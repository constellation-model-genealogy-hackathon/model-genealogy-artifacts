"""Reconstruct retained 16-rank Gemma weights from pinned native ZeRO-3 master partitions."""

import base64
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time

import torch
import restore_final_weights as original
from private_checkpoint_ranges import RangeFile
import store

WORLD = 16
original.WORLD = WORLD
ROOT = Path(__file__).resolve().parent
BUCKET = "henryac/runstore-a782c1d4"


def read(path):
    return json.loads(path.read_bytes())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, value):
    original.write_record(path, value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def master_layout(source):
    # Every selected group is an entire uncompressed PyTorch storage. Its original
    # ZIP checksum can therefore be checked without downloading either Adam moment.
    with zipfile.ZipFile(source) as archive:
        (member,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        root = member.rsplit("/", 1)[0]
        state = original.OptimizerMetadata(io.BytesIO(archive.read(member))).load()[
            "optimizer_state_dict"
        ]
        require(
            state["zero_stage"] == 3 and state["partition_count"] == 16,
            "Unexpected native optimizer topology",
        )
        result = []
        for tensor in state["fp32_flat_groups"]:
            key, count = tensor.storage
            row = archive.getinfo(root + "/data/" + key)
            require(
                tensor.offset == 0
                and tensor.stride == (1,)
                and tensor.shape == (count,)
                and row.compress_type == zipfile.ZIP_STORED
                and row.file_size == count * 4,
                "Expected a complete contiguous native master storage",
            )
            source.seek(row.header_offset)
            header = source.read(30)
            require(header[:4] == b"PK\x03\x04", "Invalid PyTorch storage header")
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            result.append(
                (row.header_offset + 30 + name_len + extra_len, count, row.CRC)
            )
        return result


@dataclass(frozen=True)
class Entry:
    key: str
    shape: tuple
    count: int
    per_rank: int
    group: int
    within: int
    native: dict
    public: dict


class Source:
    def __init__(self, lane, step):
        self.lane = lane
        self.step = step
        self.directory = ROOT / lane / str(step)
        self.controls = read(self.directory / "source.json")
        self.pointer_raw = (self.directory / "native-pointer.json").read_bytes()
        self.pointer = json.loads(self.pointer_raw)
        self.tag = self.pointer["tag"]
        contract = self.pointer["contract"]
        require(
            self.controls["pointer_sha256"] == digest(self.pointer_raw)
            and self.controls["tag"] == self.tag
            and self.pointer["step"] == step
            and (contract["world_size"], contract["ranks_per_host"]) == (16, 8)
            and len(self.pointer["report"]["stages"]["envscaler"]["steps"]) == step,
            "Native pointer, history or logical topology mismatch",
        )
        self.files = {}
        for host, rows in enumerate(self.controls["host_files"]):
            local_names = self.pointer["checkpoint_files_by_host"][host]
            require(
                len(rows) == 24 and len(local_names) == 24,
                "Missing native host inventory",
            )
            for row in rows:
                name = Path(row["path"]).name
                expected = self.pointer["checkpoint_files"][name]
                require(
                    name in local_names
                    and name not in self.files
                    and row["path"]
                    == f"{self.controls['prefix']}host-{host}/zero-shards/{self.tag}/{name}"
                    and expected["bytes"] == row["bytes"]
                    and row.get("sha256", expected["sha256"]) == expected["sha256"],
                    "Native shard differs from its owner or immutable pointer",
                )
                self.files[name] = row
        require(len(self.files) == 48, "Incomplete native object set")
        stored = list(
            store.api.get_bucket_paths_info(
                BUCKET, [v["path"] for v in self.files.values()]
            )
        )
        require(
            {s.path: (s.size, s.xet_hash) for s in stored}
            == {v["path"]: (v["bytes"], v["xet_hash"]) for v in self.files.values()},
            "Current native content addresses differ from the signed owner records",
        )
        model = "zero_pp_rank_0_mp_rank_00_model_states.pt"
        raw = store.bytes_at(self.files[model]["path"])
        require(
            digest(raw) == self.pointer["checkpoint_files"][model]["sha256"],
            "Model descriptor checksum differs",
        )
        self.metadata = torch.load(
            io.BytesIO(raw), map_location="cpu", weights_only=True
        )
        require(
            self.metadata["dp_world_size"] == WORLD
            and not self.metadata["frozen_param_shapes"],
            "Unexpected frozen parameters or world size",
        )
        mid = ROOT / lane / "8"
        inventory = read(mid / "inventory.json")
        compressed = (mid / "native-restore.json.gz").read_bytes()
        require(
            digest(compressed) == inventory["restore_sha256"],
            "Midpoint producer map checksum mismatch",
        )
        self.template = json.loads(gzip.decompress(compressed))
        require(
            inventory["fingerprint"]
            == self.template["fingerprint"]
            == read(mid / "published.json")["fingerprint"],
            "Midpoint custody identity mismatch",
        )
        self.endpoint = inventory["endpoint"]
        require(
            self.controls["prefix"]
            == f"rl-native-dec05/{self.endpoint}/step-{step:03}/{self.tag}/",
            "Unexpected source generation",
        )
        index = json.loads(
            base64.b64decode(
                self.template["private_sidecars"]["model.safetensors.index.json"]
            )
        )["weight_map"]
        public = {r["name"]: r for r in inventory["files"]}
        self.headers = {}
        schema = read(ROOT / "schema.json")
        for row in self.template["files"]:
            clean = public[row["hub"]]
            head = json.loads(base64.b64decode(clean["header_b64"], validate=True))
            (key,) = head
            native = json.loads(base64.b64decode(row["header"], validate=True))
            require(
                native.pop("__metadata__", None) == {"format": "pt"}
                and native == head
                and index[key] == row["trained"]
                and schema[key] == [head[key]["dtype"], head[key]["shape"]]
                and head[key]["dtype"] == "BF16"
                and key not in self.headers,
                "Tensor order, header or schema mismatch",
            )
            self.headers[key] = (row, clean, tuple(head[key]["shape"]))
        self.groups = []
        self.entries = []
        for group, shapes in enumerate(self.metadata["param_shapes"]):
            within = 0
            entries = []
            for key, shape in shapes.items():
                native, clean, expected_shape = self.headers[key]
                require(
                    tuple(shape) == expected_shape,
                    "Native shape differs from model schema",
                )
                count = math.prod(shape)
                per_rank = (count + WORLD - 1) // WORLD
                entry = Entry(
                    key, tuple(shape), count, per_rank, group, within, native, clean
                )
                entries.append(entry)
                within += per_rank
            self.groups.append(entries)
            self.entries.extend(entries)
        buffers = self.metadata["buffer_names"]
        require(
            len(self.entries) == 772
            and len(buffers) == 60
            and len(schema) == 832
            and set(schema)
            == set(self.headers)
            == set(e.key for e in self.entries) | set(buffers),
            "Native source does not fully describe the 832-tensor model",
        )
        self.buf = {}
        for key in buffers:
            native, clean, shape = self.headers[key]
            tensor = self.metadata["module"][key]
            require(
                tuple(tensor.shape) == shape and tensor.dtype == torch.bfloat16,
                "Buffer dtype or shape mismatch",
            )
            data = tensor.contiguous().view(torch.uint16).numpy().tobytes()
            self.buf[key] = data
            if step == 8:
                self.check_mid_bytes(key, data)
        self.ranges = []

        def ranges(rank):
            name = f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
            spec = self.files[name]
            require(
                name in self.pointer["checkpoint_files_by_host"][rank // 8],
                "Wrong logical rank owner",
            )
            f = RangeFile(spec["path"], spec["bytes"])
            try:
                groups = master_layout(f)
            finally:
                f.http.close()
            require(
                [n for _, n, _ in groups]
                == [sum(e.per_rank for e in group) for group in self.groups],
                "Shape ordering does not consume the original FP32 subgroups",
            )
            return groups

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.ranges = list(pool.map(ranges, range(WORLD)))

    def check_mid_bytes(self, key, payload):
        native, clean, _ = self.headers[key]
        for row, field in [(native, "header"), (clean, "header_b64")]:
            require(
                digest(original.file_header(row[field]) + payload) == row["sha256"],
                "Actual midpoint public or native tensor digest mismatch: " + key,
            )

    def file(self, rank):
        spec = self.files[f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"]
        return RangeFile(spec["path"], spec["bytes"])


def qualify(source, out):
    # One full parameter in each original optimizer subgroup traverses all 16 rank shards.
    probes = [min(group, key=lambda e: (e.count, e.within)) for group in source.groups]

    def part(rank):
        f = source.file(rank)
        try:
            result = []
            for e in probes:
                lo = source.ranges[rank][e.group][0] + 4 * e.within
                result.append(
                    original.bf16(b"".join(f.blocks(lo, lo + 4 * e.per_rank)))
                )
            return result
        finally:
            f.http.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        shards = list(pool.map(part, range(WORLD)))
    for j, e in enumerate(probes):
        value = b"".join(row[j] for row in shards)[: 2 * e.count]
        source.check_mid_bytes(e.key, value)
    put(
        out,
        dict(
            time=time.time(),
            pointer_sha256=digest(source.pointer_raw),
            source_tag=source.tag,
            hosts=2,
            world=16,
            parameter_groups=len(probes),
            parameter_keys=[e.key for e in probes],
            native_and_public_buffers_matched=len(source.buf),
            native_and_public_parameters_matched=len(probes),
            midpoint_fingerprint=source.template["fingerprint"],
            host=socket.gethostname(),
        ),
    )


def materialize(source, out):
    weights = out / "weights"
    weights.mkdir(mode=0o700, exist_ok=True)
    expected_size = sum(row[1]["size"] for row in source.headers.values())
    allocated = sum(
        f.stat().st_blocks * 512 for f in weights.glob("weights-*.safetensors")
    )
    free = shutil.disk_usage(weights).free
    require(
        free >= max(0, expected_size - allocated) + (4 << 30),
        "Insufficient admitted scratch on data-transfer host",
    )
    source_digest = digest(source.pointer_raw)
    for key, (native, row, shape) in source.headers.items():
        head = original.file_header(row["header_b64"])
        require(
            row["size"] == len(head) + 2 * math.prod(shape),
            "File header or payload size differs",
        )
        f = weights / row["name"]
        if f.exists():
            with f.open("rb") as handle:
                require(
                    f.stat().st_size == row["size"] and handle.read(len(head)) == head,
                    "Retry file header mismatch",
                )
        else:
            require(
                not any(out.glob("rank-*.json")),
                "Missing output from prior rank generation",
            )
            with f.open("xb") as handle:
                handle.write(head)
                handle.truncate(row["size"])
        if key in source.buf:
            with f.open("r+b") as handle:
                handle.seek(len(head))
                handle.write(source.buf[key])

    put(
        out / "started.json",
        dict(
            time=time.time(),
            host=socket.gethostname(),
            pid=os.getpid(),
            tag=source.tag,
            pointer_sha256=source_digest,
            world=WORLD,
            weights_bytes=expected_size,
            native_fp32_bytes=4 * WORLD * sum(e.per_rank for e in source.entries),
            free_before=free,
        ),
    )

    def worker(rank):
        marker = out / f"rank-{rank}.json"
        saved = read(marker) if marker.exists() else dict(group=0, offset=0)
        if marker.exists():
            require(
                saved["pointer_sha256"] == source_digest,
                "Wrong rank continuation generation",
            )
        f = source.file(rank)
        try:
            for g in range(saved["group"], len(source.groups)):
                entries = source.groups[g]
                start, n, expected_crc = source.ranges[rank][g]
                crc = saved.get("crc", 0) if g == saved["group"] else 0
                offset = saved["offset"] if g == saved["group"] else 0
                require(0 <= offset <= n, "Invalid rank subgroup cursor")
                j = 0
                while (
                    j < len(entries)
                    and entries[j].within + entries[j].per_rank <= offset
                ):
                    j += 1
                # Content-addressed range GETs, bounded independently of total checkpoint size.
                with ThreadPoolExecutor(max_workers=2) as reads:
                    for block in f.prefetched_blocks(
                        start + 4 * offset,
                        start + 4 * n,
                        reads,
                        width=16 << 20,
                        concurrent=2,
                    ):
                        require(len(block) % 4 == 0, "Fractional FP32 element")
                        crc = zlib.crc32(block, crc)
                        buf = memoryview(original.bf16(block))
                        pos = 0
                        while pos < len(buf):
                            e = entries[j]
                            within = offset - e.within
                            take = min((len(buf) - pos) // 2, e.per_rank - within)
                            require(take > 0, "Nonadvancing native tensor partition")
                            valid = max(
                                0, min(take, e.count - rank * e.per_rank - within)
                            )
                            if valid:
                                with (weights / e.public["name"]).open(
                                    "r+b", buffering=0
                                ) as handle:
                                    handle.seek(
                                        e.public["size"]
                                        - 2 * e.count
                                        + 2 * (rank * e.per_rank + within)
                                    )
                                    require(
                                        handle.write(buf[pos : pos + 2 * valid])
                                        == 2 * valid,
                                        "Incomplete tensor write",
                                    )
                            offset += take
                            pos += 2 * take
                            if within + take == e.per_rank:
                                j += 1
                        if offset == n or (
                            offset // (16 << 20)
                            != (offset - len(block) // 4) // (16 << 20)
                        ):
                            if offset == n:
                                require(
                                    crc == expected_crc,
                                    "Original FP32 master ZIP checksum differs",
                                )
                            put(
                                marker,
                                dict(
                                    crc=0 if offset == n else crc,
                                    rank=rank,
                                    tag=source.tag,
                                    pointer_sha256=source_digest,
                                    group=g + int(offset == n),
                                    offset=0 if offset == n else offset,
                                    time=time.time(),
                                    fp32_bytes=4
                                    * (
                                        sum(x[1] for x in source.ranges[rank][:g])
                                        + offset
                                    ),
                                ),
                            )
                require(
                    offset == n and j == len(entries),
                    "Incomplete subgroup reconstruction",
                )
        finally:
            f.http.close()

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(worker, range(WORLD)))
    for rank in range(WORLD):
        require(
            read(out / f"rank-{rank}.json")["group"] == len(source.groups),
            "Rank cursor incomplete",
        )
    put(
        out / "weights-written.json",
        dict(
            time=time.time(), tag=source.tag, pointer_sha256=source_digest, world=WORLD
        ),
    )


def seal(source, out):
    """Read every finished weight, retaining original headers and model sidecars privately."""

    def rehash(row):
        key, (native, pub, shape) = row
        f = out / "weights" / pub["name"]
        private_hash = hashlib.sha256(original.file_header(native["header"]))
        clean_hash = hashlib.sha256()
        with f.open("rb") as body:
            h = original.file_header(pub["header_b64"])
            require(
                body.read(len(h)) == h and f.stat().st_size == pub["size"],
                "Recovered file size or header mismatch",
            )
            clean_hash.update(h)
            while block := body.read(4 << 20):
                private_hash.update(block)
                clean_hash.update(block)
            body.seek(0)
            sample = base64.b64encode(body.read(512)).decode()
        return dict(native, sha256=private_hash.hexdigest()), dict(
            pub, sha256=clean_hash.hexdigest(), sample_b64=sample
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(rehash, source.headers.items()))
    natives = sorted((r for r, _ in results), key=lambda r: r["trained"])
    public = sorted((r for _, r in results), key=lambda r: r["name"])
    sidecars = {
        k: v
        for k, v in source.template["private_sidecars"].items()
        if k not in ("export-provenance.json", "report.json")
    }

    def encode(data):
        return base64.b64encode(
            (
                json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
            ).encode()
        ).decode()

    history = source.pointer["report"]["stages"]["envscaler"]["steps"]
    require(
        len(history) == 16
        and source.pointer["stage"] == 0
        and source.pointer["parent_evaluation_pending"],
        "Unexpected final evaluation disposition",
    )
    partial = read(ROOT / "cutoff.json")["lanes"][source.lane][
        "partial_sessions_closed"
    ]
    sidecars["report.json"] = encode(
        dict(
            kind="native_checkpoint_weight_recovery",
            optimizer_updates=16,
            steps=history,
            parent_evaluation="incomplete",
            final_evaluation="unstarted",
            observed_sessions_closed_at_gpu_cutoff=partial,
            official_stage_export_pending=True,
        )
    )
    ids = {r["trained"]: r["sha256"] for r in natives}
    ids.update(
        {k: digest(base64.b64decode(v, validate=True)) for k, v in sidecars.items()}
    )
    fp = digest(
        json.dumps(
            ids, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )
    provenance = dict(
        source_pointer_sha256=digest(source.pointer_raw),
        source_native_tag=source.tag,
        optimizer_updates=16,
        weight_recovery="cpu_zero3_fp32_masters",
        world_size=16,
        original_stage_export_pending=True,
        fingerprint=fp,
    )
    sidecars["export-provenance.json"] = encode(provenance)
    mapping = dict(fingerprint=fp, files=natives, private_sidecars=sidecars)
    mapped = gzip.compress(
        json.dumps(mapping, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
    )
    mapfile = out / "native-restore.json.gz"
    tmp = out / "native-restore.tmp"
    tmp.write_bytes(mapped)
    tmp.replace(mapfile)
    inv = dict(
        endpoint=source.endpoint,
        step=16,
        stage="retained-native/envscaler/step-000016",
        recipe=read(ROOT / source.lane / "8" / "inventory.json")["recipe"],
        recipe_sha256=source.pointer["contract"]["recipe"],
        parent=read(ROOT / source.lane / "selection.json")["fingerprint"],
        fingerprint=fp,
        restore_sha256=digest(mapped),
        source_native_tag=source.tag,
        source_pointer_sha256=digest(source.pointer_raw),
        files=public,
    )
    put(out / "inventory.json", inv)
    stored = list(
        store.api.get_bucket_paths_info(
            BUCKET, [v["path"] for v in source.files.values()]
        )
    )
    require(
        {s.path: s.xet_hash for s in stored}
        == {v["path"]: v["xet_hash"] for v in source.files.values()},
        "Native object identity changed during reconstruction",
    )
    put(
        out / "verified.json",
        dict(
            time=time.time(),
            host=socket.gethostname(),
            tag=source.tag,
            logical_ranks=16,
            checked_master_storage_crcs=sum(map(len, source.ranges)),
            fp32_bytes=4 * WORLD * sum(e.per_rank for e in source.entries),
            parameters=772,
            native_buffers=60,
            portable_files=len(public),
            fingerprint=fp,
            inventory_sha256=digest((out / "inventory.json").read_bytes()),
            mapping_sha256=digest(mapped),
            **{"source_pointer_sha256": digest(source.pointer_raw)},
        ),
    )


def run(lane):
    torch.set_num_threads(1)
    out = ROOT / lane / "work"
    out.mkdir(mode=0o700, exist_ok=True)
    require(
        store.api.whoami()["name"] == "henryac"
        and store.api.bucket_info(BUCKET).private,
        "Incorrect account or private source bucket",
    )
    with (out / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (out / "midpoint-qualified.json").exists():
            qualify(Source(lane, 8), out / "midpoint-qualified.json")
        final = Source(lane, 16)
        require(
            read(out / "midpoint-qualified.json")["midpoint_fingerprint"]
            == final.template["fingerprint"],
            "Midpoint control belongs to another model",
        )
        materialize(final, out)
        seal(final, out)


if __name__ == "__main__":
    os.umask(0o077)
    require(sys.argv[1:] in (["gpt"], ["1b"]), "Unsupported endpoint")
    run(sys.argv[1])
