"""Transition only the rollout allocator check at a stopped Richmond GPT20 boundary."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

OLD = "78a276efd1801a3af2ffbe9dc1ac5b6c0bf6ebe4fc94328ab672fb74866e4403"
NEW = "0e1addc29e044dbb86213d030c59252bf9c291fb6f425fa2536a32ddd18351d1"
ORIGINAL_CONTRACT = "498899525d4029d75f3352a6714a632d2b146967eb57500a8ec91db95fc367ba"
RECIPE_BYTES = "d22fd302113b9010aaa60c3bb0a0e3d406abc277b40e4f7b548ca7007d2f879c"
MODULE = "genealogy_artifacts/posttrain_zero3.py"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def identity(value):
    return digest(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink()
            raise
    try:
        tmp.replace(path)
        sync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def preserve(path, expected):
    if path.exists():
        require(
            path.is_file() and not path.is_symlink() and path.read_bytes() == expected,
            f"Conflicting archived transition record {path}",
        )
    else:
        atomic(path, expected)


def manifest(root, pin):
    data = (root / "rl-release.json").read_bytes()
    require(digest(data) == pin, "Unexpected rollout release manifest")
    files = json.loads(data)["files"]
    for name, checksum in files.items():
        require(
            digest((root / name).read_bytes()) == checksum,
            f"Changed runtime file {name}",
        )
    return files


def compare_releases(old_runtime, new_runtime):
    a, b = manifest(old_runtime, OLD), manifest(new_runtime, NEW)
    require(
        a.keys() == b.keys() and {n for n in a if a[n] != b[n]} == {MODULE},
        "Releases differ outside the reviewed allocator guard",
    )
    return a[MODULE], b[MODULE]


def transform(source, old_module, new_module):
    state = json.loads(source)
    c = state["contract"]
    require(
        identity(c) == ORIGINAL_CONTRACT and c["rl_release"] == OLD,
        "Unexpected trained-parent contract",
    )
    require(
        state["stage"] == 0
        and 1 <= state["step"] < 16
        and state.get("parent_evaluation_pending")
        and not state.get("pending_export")
        and re.fullmatch(r"step-[0-9a-f]{32}", state["tag"]),
        "Expected a committed in-stage optimizer boundary",
    )
    steps = state["report"]["stages"]["envscaler"]["steps"]
    require(
        [row["step"] for row in steps] == list(range(1, state["step"] + 1))
        and any(row["policy_updates"] for row in steps),
        "Incomplete update history",
    )
    expected = {
        f"{prefix}{rank}{suffix}"
        for rank in range(16)
        for prefix, suffix in [
            ("bf16_zero_pp_rank_", "_mp_rank_00_optim_states.pt"),
            ("zero_pp_rank_", "_mp_rank_00_model_states.pt"),
            ("rng-", ".pt"),
        ]
    }
    require(
        set(state["checkpoint_files"]) == expected
        and not state.get("checkpoint_files_by_host"),
        "Expected the original shared 48-file layout",
    )
    changed = copy.deepcopy(state)
    new = changed["contract"]
    require(
        new["implementation"]["posttrain_zero3.py"] == old_module,
        "Unexpected source implementation",
    )
    new["implementation"]["posttrain_zero3.py"] = new_module
    new["rl_release"] = NEW
    return state, encoded(changed)


def execute(mode, out, source_sha, recipe, old_runtime, new_runtime):
    require(re.fullmatch("[a-f0-9]{64}", source_sha), "Invalid source pointer digest")
    require(digest(recipe.read_bytes()) == RECIPE_BYTES, "Production recipe changed")
    old_module, new_module = compare_releases(old_runtime, new_runtime)
    pointer = out / "resume-zero3.json"
    require(
        not pointer.is_symlink() and pointer.is_file(), "Missing regular shared pointer"
    )
    audit = out.parent / ("." + out.name + "-allocator-transitions") / source_sha
    with (out / ".lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        live = pointer.read_bytes()
        if digest(live) == source_sha:
            source = live
        else:
            source = (audit / "source.json").read_bytes()
        require(digest(source) == source_sha, "Stale source-pointer SHA")
        state, proposed = transform(source, old_module, new_module)
        require(live in (source, proposed), "Shared checkpoint advanced or changed")
        marker = json.loads((out / ".zero3-run.json").read_bytes())
        require(
            marker == {"recipe": state["contract"]["recipe"]},
            "Shared output ownership differs",
        )
        parts = state["checkpoint_files"]
        for name, row in parts.items():
            p = out / "zero-shards" / state["tag"] / name
            info = p.lstat()
            require(
                stat.S_ISREG(info.st_mode) and info.st_size == row["bytes"],
                f"Native shard differs: {name}",
            )
        receipt = dict(
            source_pointer_sha256=source_sha,
            target_pointer_sha256=digest(proposed),
            original_release=OLD,
            target_release=NEW,
            source_module_sha256=old_module,
            target_module_sha256=new_module,
            original_contract=ORIGINAL_CONTRACT,
            target_contract=identity(json.loads(proposed)["contract"]),
            shard_inventory_sha256=identity(parts),
            native_files=len(parts),
            native_bytes=sum(x["bytes"] for x in parts.values()),
            recipe_file_sha256=RECIPE_BYTES,
            native_tag=state["tag"],
            step=state["step"],
        )
        if mode == "plan":
            return receipt
        require(mode in {"apply", "rollback"}, "Unknown transition operation")
        if mode == "rollback":
            require(
                (audit / "intent.json").is_file(),
                "This transition has never been prepared",
            )
        else:
            audit.mkdir(parents=True, exist_ok=True)
            sync_dir(audit.parent)
            sync_dir(audit.parent.parent)
        for name, data in [
            ("source.json", source),
            ("successor.json", proposed),
            ("intent.json", encoded(receipt)),
        ]:
            preserve(audit / name, data)
        require(
            pointer.read_bytes() == live, "Source checkpoint changed during transition"
        )
        selected = source if mode == "rollback" else proposed
        if live != selected:
            atomic(pointer, selected)
        require(
            digest(pointer.read_bytes()) == digest(selected),
            "Atomic pointer readback failed",
        )
        preserve(
            audit / (mode + ".json"),
            encoded(dict(selected_pointer_sha256=digest(selected), **receipt)),
        )
        return dict(
            operation=mode,
            selected_pointer_sha256=digest(selected),
            audit=str(audit),
            **receipt,
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "apply", "rollback"])
    for option in ["out", "recipe", "old-runtime", "new-runtime"]:
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--pointer-sha", required=True)
    a = p.parse_args()
    print(
        json.dumps(
            execute(
                a.mode, a.out, a.pointer_sha, a.recipe, a.old_runtime, a.new_runtime
            ),
            indent=2,
        )
    )
