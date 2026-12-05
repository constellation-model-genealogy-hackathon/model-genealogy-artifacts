"""Bounded local regression for two-host native upload and independent readback."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from threading import Barrier, Event, Lock

import pytest
import custody


@pytest.mark.parametrize(
    ("lane", "step", "uploads"), [("1b", 16, 4), ("small", 8, 4), ("gpt", 16, 2)]
)
def test_linked_generation_can_finish_after_source_loss(
    tmp_path, monkeypatch, lane, step, uploads
):
    hosts, files, groups = [], {}, []
    local = tmp_path / lane / "custody" / str(step)
    local.mkdir(parents=True)
    tag = "step-" + "a" * 32
    for rank in range(2):
        names = [f"shard-{rank}-{n}" for n in range(24)]
        groups.append(names)
        owner = {"recipe": "recipe", "run_id": "trial"}
        if rank:
            owner["node_rank"] = rank
        raw = json.dumps(owner).encode()
        (local / f"owner-{rank}.json").write_bytes(raw)
        inventory = {
            n: {"sha256": sha256(n.encode()).hexdigest(), "bytes": len(n)}
            for n in names
        }
        files.update(inventory)
        hosts.append(
            dict(
                rank=rank,
                step=step,
                tag=tag,
                endpoint="gemma31-fixture",
                retained=str(tmp_path / str(rank)),
                owner_sha256=sha256(raw).hexdigest(),
                files=inventory,
            )
        )
    raw = json.dumps(
        dict(
            tag=tag,
            checkpoint_files=files,
            checkpoint_files_by_host=groups,
            contract=dict(recipe="recipe", rl_release="release"),
        )
    ).encode()
    for h in hosts:
        h["pointer_sha256"] = sha256(raw).hexdigest()
    objects, counts, controls = {}, Counter(), {}
    lock = Lock()
    barriers = {
        (rank, mode): Barrier(uploads if mode else 2, timeout=5)
        for rank in range(2)
        for mode in (False, True)
    }
    first_wave = Counter()
    transient = {groups[0][6]} if uploads == 4 else set()
    store = SimpleNamespace(
        bucket="henryac/runstore-a782c1d4",
        api=SimpleNamespace(bucket_info=lambda _: SimpleNamespace(private=True)),
        url=lambda key: key,
    )

    def upload(entries):
        for data, key in entries:
            assert key not in controls or controls[key] == data
            controls[key] = data

    store.checked_upload = upload
    bad = groups[1][-1]

    def independent(request):
        name = Path(request["url"]).name
        if name == bad:
            raise ValueError("Private archive readback differs")
        return dict(sha256=sha256(objects[name]).hexdigest(), bytes=len(objects[name]))

    def archived(
        run, python, source, key, expected, *, commit_only, independent_reader
    ):
        name = Path(source).name
        rank = int(name.split("-")[1])
        with lock:
            if commit_only and name in transient:
                transient.remove(name)
                raise OSError("temporary connection reset")
            key_phase = rank, commit_only
            first_wave[key_phase] += 1
            synchronize = first_wave[key_phase] <= barriers[key_phase].parties
            counts["linked" if commit_only else "verified"] += 1
            if commit_only:
                assert len(controls) == 3
                objects[name] = name.encode()
        if synchronize:
            barriers[key_phase].wait()
        result = dict(path=key, bytes=len(objects[name]), xet_hash="xet-" + name)
        if not commit_only:
            assert len(objects) == 48 and (local / "private-linked.json").is_file()

            def unavailable(*args, **kwargs):
                raise RuntimeError("closed source")

            result.update(independent_reader(key, expected, unavailable))
        return result

    monkeypatch.setattr(custody, "folder", lambda lane: tmp_path / lane)
    monkeypatch.setattr(custody, "D", tmp_path)
    monkeypatch.setattr(custody, "END", 0)
    monkeypatch.setitem(
        sys.modules,
        "archive_objects",
        SimpleNamespace(store=store, archive_file=archived),
    )
    monkeypatch.setitem(
        sys.modules, "remote_object", SimpleNamespace(execute=independent)
    )
    with pytest.raises(ValueError, match="readback differs"):
        custody.archive(lane, step, hosts, raw)
    result_path = tmp_path / lane / f"private-native-{step}.json"
    assert not result_path.exists()
    per_host = [
        json.loads((local / f"host-{rank}-linked.json").read_bytes())
        for rank in range(2)
    ]
    assert all(
        h["files"] == 24 and h["source_upload_workers"] == uploads for h in per_host
    )
    assert [h["owner_sha256"] for h in per_host] == [h["owner_sha256"] for h in hosts]
    first_links = (local / "private-linked.json").read_bytes()
    first_controls = (local / "private-controls.json").read_bytes()
    assert counts["linked"] == 48
    bad = None
    custody.archive(lane, step, hosts, raw)
    final = json.loads(result_path.read_bytes())
    assert first_links == (local / "private-linked.json").read_bytes()
    assert first_controls == (local / "private-controls.json").read_bytes()
    assert per_host == [
        json.loads((local / f"host-{rank}-linked.json").read_bytes())
        for rank in range(2)
    ]
    assert counts["linked"] == 48 and list(map(len, final["host_files"])) == [24, 24]
    assert final["pointer_sha256"] == sha256(raw).hexdigest()
    assert (
        len(controls) == 4
        and controls[next(k for k in controls if k.endswith("/resume-zero3.json"))]
        == raw
    )
    for row in sum(final["host_files"], []):
        assert row["sha256"] == files[Path(row["path"]).name]["sha256"]


def test_different_raw_pointer_is_never_overwritten(tmp_path):
    target = tmp_path / "resume-zero3.json"
    custody.write_exact(target, b"first")
    custody.write_exact(target, b"first")
    with pytest.raises(ValueError, match="differs"):
        custody.write_exact(target, b"different")
    assert target.read_bytes() == b"first"


def test_pin_then_hash_after_training_rotates_source(tmp_path, monkeypatch):
    import retain

    endpoint, tag = "gemma31-fixture", "step-" + "b" * 32
    job, control = tmp_path / "job", tmp_path / "control"
    job.mkdir()
    control.mkdir()
    (job / "release.json").write_text('{"release":"release"}')
    (control / "selection.json").write_text(json.dumps({"endpoint": endpoint}))
    monkeypatch.setattr(retain, "D", tmp_path)
    monkeypatch.setattr(retain, "job", job)
    monkeypatch.setattr(
        retain, "read_posttrain_recipe", lambda _: SimpleNamespace(digest="recipe")
    )
    groups, files = [[], []], {}
    for rank in range(16):
        logical = rank // 8
        group = groups[logical]
        host = (
            tmp_path / "store/runs" / (endpoint + (".zero3-host-1" if logical else ""))
        )
        native = host / "zero-shards" / tag
        native.mkdir(parents=True, exist_ok=True)
        (host / ".zero3-run.json").write_text('{"recipe":"recipe","run_id":"run-id"}')
        for f in (
            f"rng-{rank}.pt",
            f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
            f"zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
        ):
            data = f.encode()
            (native / f).write_bytes(data)
            group.append(f)
            files[f] = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
    ptr = tmp_path / "resume-zero3.json"
    ptr.write_text(
        json.dumps(
            dict(
                tag=tag,
                stage=0,
                step=8,
                contract=dict(
                    recipe="recipe",
                    rl_release="release",
                    world_size=16,
                    ranks_per_host=8,
                    node_local_output=True,
                ),
                report=dict(
                    stages=dict(
                        envscaler=dict(steps=[{"step": i} for i in range(1, 9)])
                    )
                ),
                checkpoint_files=files,
                checkpoint_files_by_host=groups,
            )
        )
    )
    for logical in (0, 1):
        receipt = retain.retain(logical, 8, ptr, False, pin_only=True)
        assert not receipt["all_bytes_rehashed"] and receipt["native_files"] == 24
        directory = (
            tmp_path
            / "store/runs"
            / (endpoint + (".zero3-host-1" if logical else ""))
            / "zero-shards"
            / tag
        )
        for source in directory.iterdir():
            source.unlink()
        assert retain.retain(logical, 8, ptr, False)["all_bytes_rehashed"]
    # A portable pointer refers to the same already-hashed immutable native files.
    # Test both reuse and invalidation by mutating a same-size retained file.
    retain.retain(0, 8, ptr, False, export_proof=True)
    source = tmp_path / "store/runs" / endpoint / custody.MID_EXPORT
    source.mkdir(parents=True)
    fp = "f" * 64
    (source / "export-provenance.json").write_text(
        json.dumps(dict(tag=tag, recipe="recipe", fingerprint=fp))
    )
    state = json.loads(ptr.read_bytes())
    state["report"]["intermediate_exports"] = {custody.MID_EXPORT: fp}
    ptr.write_text(json.dumps(state))
    monkeypatch.setattr(retain, "export_fingerprint", lambda _: fp)
    calls = []
    original_check = retain.verify_checkpoint_file

    def count_hash(*args, **kwargs):
        calls.append(args[0])
        return original_check(*args, **kwargs)

    monkeypatch.setattr(retain, "verify_checkpoint_file", count_hash)
    result = retain.retain(0, 8, ptr, True, export_proof=True)
    assert (
        not calls
        and result["all_bytes_rehashed"]
        and result["portable"] == {custody.MID_EXPORT: fp}
    )
    kept = tmp_path / "retained" / endpoint / "8/zero-shards" / tag / groups[0][0]
    kept.write_bytes(b"X" * kept.stat().st_size)
    with pytest.raises((ValueError, OSError)):
        retain.retain(0, 8, ptr, True, export_proof=True)
    assert kept in calls


def test_capture_submits_archive_after_both_pins_before_full_source_hash(
    tmp_path, monkeypatch
):
    endpoint, tag = "gemma31-fixture", "step-" + "c" * 32
    local = tmp_path / "1b"
    (tmp_path / "control").mkdir()
    (tmp_path / "control/retain.py").write_bytes(b"qualified-retain")
    local.mkdir()
    (local / "selection.json").write_text(json.dumps({"endpoint": endpoint}))
    raw = json.dumps(
        dict(
            tag=tag,
            stage=0,
            step=16,
            contract={},
            checkpoint_files={},
            checkpoint_files_by_host=[[], []],
            report={
                "stages": {"envscaler": {"steps": [{"step": n} for n in range(1, 17)]}}
            },
        )
    ).encode()
    touched = []

    def read_host(lane, rank, cmd, **kwargs):
        if cmd.startswith("cat "):
            return f"owner-{rank}".encode()
        mode = "pin" if cmd.endswith(" pin") else "verify"
        touched.append((mode, rank))
        return json.dumps(
            dict(
                pointer_sha256=sha256(raw).hexdigest(),
                native_files=24,
                retained=str(tmp_path / str(rank)),
                owner_sha256=sha256(f"owner-{rank}".encode()).hexdigest(),
                all_bytes_rehashed=mode == "verify",
            )
        ).encode()

    def launch(lane, step, action):
        assert action == "archive" and step == 16
        assert set(touched) == {("pin", 0), ("pin", 1)}
        assert (local / "native-pinned-16.json").is_file() and not (
            local / "native-16.json"
        ).exists()
        assert (local / "custody/16/native-pointer.json").read_bytes() == raw
        for rank in range(2):
            assert (
                local / f"custody/16/owner-{rank}.json"
            ).read_bytes() == f"owner-{rank}".encode()
        touched.append(("archive", -1))

    monkeypatch.setattr(custody, "folder", lambda lane: local)
    monkeypatch.setattr(custody, "D", tmp_path)
    monkeypatch.setattr(custody, "remote", read_host)
    monkeypatch.setattr(custody, "put", lambda *args: None)
    monkeypatch.setattr(custody, "start_async", launch)
    custody.capture("1b", 16, raw)
    assert set(touched) == {
        ("pin", 0),
        ("pin", 1),
        ("archive", -1),
        ("verify", 0),
        ("verify", 1),
    }
    assert (local / "native-16.json").is_file() and not (
        local / "portable-16.json"
    ).exists()


@pytest.mark.parametrize("wrong_generation", [False, True])
def test_portable_control_observed_during_native_hash(
    tmp_path, monkeypatch, wrong_generation
):
    local = tmp_path / "small"
    local.mkdir()
    (local / "selection.json").write_text('{"endpoint":"small-fixture"}')
    (tmp_path / "control").mkdir()
    (tmp_path / "control/retain.py").write_text("fixture")
    tag = "step-" + "1" * 32
    state = dict(
        tag=tag,
        stage=0,
        step=8,
        contract={},
        checkpoint_files={},
        checkpoint_files_by_host=[[], []],
        report={"stages": {"envscaler": {"steps": [{"step": n} for n in range(1, 9)]}}},
    )
    raw = json.dumps(state).encode()
    state["report"]["intermediate_exports"] = {custody.MID_EXPORT: "a" * 64}
    if wrong_generation:
        state["tag"] = "step-" + "2" * 32
    port = json.dumps(state).encode()
    portable_seen = Event()
    native_started = Event()
    uploaded = []

    def fetch(lane, rank, cmd, **kwargs):
        if cmd.endswith("/resume-zero3.json"):
            assert native_started.wait(2)
            if wrong_generation:
                portable_seen.set()
            return port
        if cmd.startswith("cat "):
            return f"owner{rank}".encode()
        pin = cmd.endswith(" pin")
        if not pin and not cmd.endswith(" portable-from-verified"):
            native_started.set()
            assert portable_seen.wait(6)
        h = dict(
            pointer_sha256=custody.sha(raw),
            native_files=24,
            retained=str(tmp_path / str(rank)),
            owner_sha256=custody.sha(f"owner{rank}".encode()),
            all_bytes_rehashed=not pin,
            tag=tag,
        )
        if cmd.endswith(" portable-from-verified"):
            h.update(
                pointer_sha256=custody.sha(port),
                portable={custody.MID_EXPORT: "a" * 64},
            )
        return json.dumps(h).encode()

    def control(entries):
        assert not (local / "native-8.json").exists()
        uploaded.extend(entries)
        portable_seen.set()

    store = SimpleNamespace(
        bucket="henryac/runstore-a782c1d4",
        api=SimpleNamespace(bucket_info=lambda _: SimpleNamespace(private=True)),
        checked_upload=control,
    )
    monkeypatch.setitem(sys.modules, "store", store)
    monkeypatch.setattr(custody, "folder", lambda _: local)
    monkeypatch.setattr(custody, "D", tmp_path)
    monkeypatch.setattr(custody, "remote", fetch)
    monkeypatch.setattr(custody, "start_async", lambda *args: None)
    monkeypatch.setattr(custody, "put", lambda *args: None)
    from concurrent.futures import wait

    monkeypatch.setattr(custody, "wait", lambda fs, timeout: wait(fs, timeout=0.05))
    if wrong_generation:
        with pytest.raises(ValueError, match="another native generation"):
            custody.capture("small", 8, raw)
        assert not uploaded and not (local / "portable-8.json").exists()
    else:
        custody.capture("small", 8, raw)
        assert len(uploaded) == 1 and uploaded[0][0] == port
        assert (local / "native-8.json").exists() and (
            local / "portable-8.json"
        ).exists()
