"""Prepare an exact native checkpoint transition between the two verified 31B protocol releases."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from controller import D, read, save


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare():
    q = D / "qualification-native-turn"
    old = D / "candidate-turn-close-106"
    new = D / "candidate-native-tool-turn-incident"
    prior, selected = (read(p / "profile.json") for p in (old, new))
    old_manifest, new_manifest = (read(p/"profile/runtime/rl-release.json") for p in (old, new))
    source = read(q/"old-native.json")
    contract = source["contract"]
    pair = read(q/"execution-recipes.json")["hosts"]
    assert pair[0] == pair[1] and source["stage"] == 0
    assert contract["recipe"] == source["report"]["recipe_sha256"] == pair[0]["old"]
    assert contract["rl_release"] == prior["release"] == selected["prior_release"]
    assert contract["world_size"] == 16 and contract["ranks_per_host"] == 8 and contract["node_local_output"]
    assert len(source["checkpoint_files"]) == 48 and list(map(len, source["checkpoint_files_by_host"])) == [24, 24]
    ordered = [n for names in source["checkpoint_files_by_host"] for n in names]
    assert sorted(ordered) == sorted(source["checkpoint_files"])
    assert old_manifest["files"].keys() == new_manifest["files"].keys()
    changed = {k for k in old_manifest["files"] if old_manifest["files"][k] != new_manifest["files"][k]}
    assert changed == set(selected["changed_runtime_paths"])
    target = deepcopy(source)
    for name, value in contract["implementation"].items():
        rel = "genealogy_artifacts/" + name
        assert old_manifest["files"][rel] == value
        target["contract"]["implementation"][name] = new_manifest["files"][rel]
    target["contract"].update(rl_release=selected["release"], recipe=pair[0]["new"])
    repair = read(D.parent / "rl-16-dec05-france/recovery/incident-location/qualification.json")
    for url, identity in target["contract"]["environment_workers"].items():
        def worker_hash(value):
            return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        if url.endswith(":18870"):
            assert worker_hash(identity) == repair["unchanged_eval_worker"]
        else:
            assert worker_hash(identity) == repair["source"]
            identity["bundle"]["environments.json"] = repair["package_env_sha256"]
            assert worker_hash(identity) == repair["new_train_worker"]
    target["report"]["recipe_sha256"] = pair[0]["new"]
    assert target["report"]["stages"] == source["report"]["stages"]
    assert all(target[k] == v for k,v in source.items() if k not in {"report", "contract"})
    save(q/"next-native.json",target)
    owners = [read(q/f"old-owner-{i}.json") for i in (0,1)]
    assert owners[0]["run_id"] == owners[1]["run_id"] and owners[1]["node_rank"] == 1
    for i, owner in enumerate(owners):
        assert owner["recipe"] == pair[0]["old"]
        save(q/f"next-owner-{i}.json",dict(owner,recipe=pair[0]["new"]))
    return dict(source_tag=source["tag"], step=source["step"], prior_release=prior["release"],
                candidate_release=selected["release"], run_id=owners[0]["run_id"],
                protected_shards=48, unchanged_rank_history=True, digest_before=digest(q/"old-native.json"),
                digest_after=digest(q/"next-native.json"), prior_recipe=pair[0]["old"], next_recipe=pair[0]["new"])


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(prepare()))
