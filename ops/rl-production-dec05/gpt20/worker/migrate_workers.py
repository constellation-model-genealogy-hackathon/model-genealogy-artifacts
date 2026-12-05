"""Switch the genuine GPT20 step-one worker contract on a stopped shared run."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import stat
import allocator_core as core

ROOT = Path(__file__).resolve().parent
BINDING = "4c6c8bae67e9c8408ebbf96a020ab725a7eb136007a895c9bcd5d4e98d014ede"
EVAL = "44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773"


def execute(mode, out, runtime, old_recipe):
    require = core.require
    raw = (ROOT / "binding.json").read_bytes()
    require(core.digest(raw) == BINDING, "Unexpected transition binding")
    b = json.loads(raw)
    core.manifest(runtime, b["release"])
    original_yaml = old_recipe.read_bytes()
    corrected_yaml = (ROOT / "recipes" / old_recipe.name).read_bytes()
    require(core.digest(original_yaml) == b["original_raw"] and
            core.digest(corrected_yaml) == b["selected_raw"] and
            original_yaml.replace(b["old_pin"].encode(), b["new_pin"].encode()) == corrected_yaml,
            "Training worker must be the only recipe change")
    for name, checksum in b["bundle"].items():
        require(core.digest((ROOT / "services/rl-bundle" / name).read_bytes()) == checksum, "Training bundle mismatch")
    require(core.digest((ROOT / "workers.py").read_bytes()) == b["driver"], "Worker launcher mismatch")
    pointer = out / "resume-zero3.json"
    owner = out / ".zero3-run.json"
    archive = out.parent / ("." + out.name + "-worker-transition") / b["source"]
    with (out / ".lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not pointer.is_symlink() and not owner.is_symlink(), "Expected regular run records")
        live = pointer.read_bytes()
        source = live if core.digest(live) == b["source"] else (archive / "source.json").read_bytes()
        require(core.digest(source) == b["source"], "Step-one pointer mismatch")
        state = json.loads(source)
        require(state["step"] == 1 and state["stage"] == 0 and state["parent_evaluation_pending"]
                and core.identity(state["contract"]) == b["contract"], "Unexpected original step-one contract")
        changed = copy.deepcopy(state)
        contract = changed["contract"]
        require(contract["recipe"] == b["old_recipe"], "Unexpected recipe")
        contract["recipe"] = b["new_recipe"]
        endpoints = contract["environment_workers"]
        require(set(endpoints) == {f"http://127.0.0.1:{p}" for p in range(18869, 18874)}, "Wrong worker endpoints")
        for url, info in endpoints.items():
            if url.endswith(":18870"):
                require(core.identity(info) == EVAL, "Original evaluation worker required")
            else:
                require(core.identity(info) == b["old_pin"], "Unexpected source training worker")
                info["bundle"] = b["bundle"]
                require(core.identity(info) == b["new_pin"], "Updated training worker mismatch")
        target = core.encoded(changed)
        require(live in (source, target), "Shared checkpoint advanced or changed")
        parts = state["checkpoint_files"]
        require(len(parts) == 48, "Expected sixteen sets of three recovery files")
        for name, row in parts.items():
            s = (out / "zero-shards" / state["tag"] / name).lstat()
            require(stat.S_ISREG(s.st_mode) and s.st_size == row["bytes"], f"Native shard changed: {name}")
        old_owner = {"recipe": b["old_recipe"]}
        new_owner = {"recipe": b["new_recipe"]}
        owner_before = owner.read_bytes()
        require(json.loads(owner_before) in (old_owner, new_owner), "Mismatching output ownership")
        if (archive / "owner-source.json").exists():
            owner_source = (archive / "owner-source.json").read_bytes()
        else:
            owner_source = owner_before
        require(json.loads(owner_source) == old_owner, "Cannot authenticate original owner")
        receipt = dict(source_pointer=b["source"], target_pointer=core.digest(target),
                       source_contract=b["contract"], target_contract=core.identity(contract),
                       original_recipe=b["old_recipe"], selected_recipe=b["new_recipe"],
                       original_worker=b["old_pin"], selected_worker=b["new_pin"], eval_worker=EVAL,
                       tag=state["tag"], step=1, native_files=len(parts),
                       native_bytes=sum(v["bytes"] for v in parts.values()), release=b["release"])
        if mode == "plan":
            return receipt
        require(mode in ("apply", "rollback"), "Unknown operation")
        if mode == "rollback":
            require((archive / "intent.json").is_file(), "No prepared transition")
        archive.mkdir(parents=True, exist_ok=True)
        core.sync_dir(archive.parent.parent)
        core.sync_dir(archive.parent)
        for name, data in (("source.json", source), ("target.json", target), ("owner-source.json", owner_source),
                           ("owner-target.json", core.encoded(new_owner)), ("original.yaml", original_yaml),
                           ("selected.yaml", corrected_yaml), ("intent.json", core.encoded(receipt))):
            core.preserve(archive / name, data)
        require(pointer.read_bytes() == live and owner.read_bytes() == owner_before, "Run changed during transition")
        selected, selected_owner = (target, core.encoded(new_owner)) if mode == "apply" else (source, owner_source)
        if owner_before != selected_owner:
            core.atomic(owner, selected_owner)
        if live != selected:
            core.atomic(pointer, selected)
        require(pointer.read_bytes() == selected and owner.read_bytes() == selected_owner, "Transition readback failed")
        core.preserve(archive / (mode + ".json"), core.encoded(receipt))
        return {**receipt, "operation": mode, "archive": str(archive)}


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "apply", "rollback"))
    for name in ("out", "runtime", "old-recipe"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args.mode, args.out, args.runtime, args.old_recipe)))
