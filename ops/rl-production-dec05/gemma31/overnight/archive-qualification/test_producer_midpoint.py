import base64
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "custody"))
import node_payload
import custody
import midpoint_coverage


def test_origin_pointer_and_original_headers_survive_map_transfer(
    tmp_path, monkeypatch
):
    name = "gemma-31b-large-50m-each"
    tag = "step-" + "a" * 32
    home = tmp_path / "control"
    home.mkdir()
    (home / "selection.json").write_text(json.dumps({"endpoint": name}))
    monkeypatch.setattr(node_payload, "BASE", tmp_path)
    monkeypatch.setattr(node_payload, "HERE", home)
    native = tmp_path / "store/runs" / name / node_payload.MID
    native.mkdir(parents=True)
    ids, names = {}, {}
    header = b'{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
    for i in range(1, 833):
        n = f"model-{i:05d}-of-00832.safetensors"
        data = len(header).to_bytes(8, "little") + header + i.to_bytes(2, "little")
        (native / n).write_bytes(data)
        names[str(i)] = n
        ids[n] = hashlib.sha256(data).hexdigest()
    index = json.dumps({"weight_map": names}).encode()
    (native / "model.safetensors.index.json").write_bytes(index)
    ids["model.safetensors.index.json"] = hashlib.sha256(index).hexdigest()
    fp = hashlib.sha256(
        json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    provenance = {"tag": tag, "fingerprint": fp, "recipe": "fixture"}
    (native / "export-provenance.json").write_text(json.dumps(provenance))
    state = dict(
        tag=tag,
        stage=0,
        step=8,
        contract={"recipe": "fixture"},
        checkpoint_files={},
        checkpoint_files_by_host=[[], []],
        report={
            "stages": {"envscaler": {"steps": [{"step": i} for i in range(1, 9)]}},
            "intermediate_exports": {node_payload.MID: fp},
        },
    )
    raw = json.dumps(state).encode()
    pin = hashlib.sha256(raw).hexdigest()
    loc = tmp_path / "small"
    local = loc / "custody/8"
    local.mkdir(parents=True)
    (local / "native-pointer.json").write_bytes(raw)
    (local / "private-portable-control.json").write_text(json.dumps({"sha256": pin}))
    (local / ("portable-control-" + pin + ".json")).write_bytes(raw)
    (loc / "selection.json").write_text(json.dumps({"endpoint": name}))
    monkeypatch.setattr(custody, "folder", lambda lane: loc)
    assert (
        custody.portable_publication_source("small", 8)["committed_producer_sha256"]
        == pin
    )
    monkeypatch.setattr(
        node_payload.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(raw))
    )
    result = node_payload.midpoint_map(name, 8, pin)
    data = (
        tmp_path / "payloads" / name / ("8-map-" + pin) / "native-restore.json.gz"
    ).read_bytes()
    assert result == dict(
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        fingerprint=fp,
        tag=tag,
        files=832,
    )
    contents = json.loads(gzip.decompress(data))
    assert (
        json.loads(
            base64.b64decode(contents["private_sidecars"]["export-provenance.json"])
        )
        == provenance
    )
    assert all(
        base64.b64decode(row["header"]) == header
        and row["sha256"] == ids[row["trained"]]
        for row in contents["files"]
    )
    with pytest.raises(ValueError):
        node_payload.committed_midpoint(name, 8, raw, "0" * 64)
    (local / "native-pointer.json").write_text(json.dumps(dict(state, tag="different")))
    with pytest.raises(ValueError, match="pinned native"):
        custody.portable_publication_source("small", 8)


def test_partial_portable_oid_lookup():
    expected = {"a": 5, "b": 4}
    rows = [
        dict(oid="a", size=5, actions={"download": {"href": "suppressed"}}),
        dict(oid="b", size=4, error={"code": 404}),
    ]
    assert midpoint_coverage.downloadable(rows, expected) == {"a"}
    for invalid in (
        [rows[0]],
        rows + [rows[0]],
        [rows[0], dict(oid="b", size=3, actions={"download": {}})],
        [rows[0], dict(oid="b", size=4, error={"code": 403})],
    ):
        with pytest.raises(ValueError):
            midpoint_coverage.downloadable(invalid, expected)
