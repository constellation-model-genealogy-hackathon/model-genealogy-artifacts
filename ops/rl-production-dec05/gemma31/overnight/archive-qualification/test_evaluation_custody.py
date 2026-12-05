from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from genealogy_artifacts.recipe import identity

from controller import sha, read
from evaluation_custody import observe, flush


def encoded(o):
    return json.dumps(o, sort_keys=True).encode()


@pytest.fixture
def boundary(tmp_path):
    ids = [f"case-{n}" for n in range(299)]
    dataset = encoded([{"task_id": k} for k in ids])
    groups = [[str(i) for i in range(r * 24, r * 24 + 24)] for r in range(2)]
    initial = dict(
        stage=0,
        step=16,
        tag="step-bound",
        template_date="frozen",
        parent_evaluation_pending=True,
        exports={},
        checkpoint_files_by_host=groups,
        checkpoint_files={
            k: dict(bytes=5, sha256=sha(k.encode())) for g in groups for k in g
        },
        contract=dict(
            base={"weight": "digest"},
            recipe="recipe",
            datasets={"evaluation": sha(dataset)},
        ),
        report={
            "stages": {"envscaler": {"steps": [{"step": n} for n in range(1, 17)]}}
        },
    )
    raw = encoded(initial)
    (tmp_path / "native-pointer.json").write_bytes(raw)
    owners = [
        encoded({"node_rank": i, "run_id": "run", "recipe": "recipe"}) for i in range(2)
    ]
    for i, o in enumerate(owners):
        (tmp_path / f"owner-{i}.json").write_bytes(o)
    (tmp_path / "private-controls.json").write_bytes(
        encoded(
            dict(
                pointer_sha256=sha(raw),
                tag=initial["tag"],
                prefix="private/step016/",
                owner_sha256=[sha(o) for o in owners],
            )
        )
    )
    parent = deepcopy(initial)
    del parent["parent_evaluation_pending"]
    panel = dict(
        count=299, scores=[float(i % 3 == 0) for i in range(299)], task_ids=ids
    )
    parent["report"]["initial_evaluation"] = dict(evaluation=panel)
    parent["report"]["initial_evaluation_provenance"] = dict(
        source="frozen_parent",
        parent_identity_sha256=identity(initial["contract"]["base"]),
        recipe_sha256="recipe",
        measured_after_step=16,
    )
    final = deepcopy(parent)
    final["pending_export"] = True
    stage = final["report"]["stages"]["envscaler"]
    stage["evaluation"] = deepcopy(parent["report"]["initial_evaluation"])
    stage["evaluation_vs_previous"] = dict(
        evaluation={"mean_reward_delta": 0.0, "improved": 0, "regressed": 0}
    )
    return tmp_path, raw, dataset, parent, final, owners


def test_preserve_parent_and_final_after_failed_private_readback(boundary):
    loc, baseline, dataset, parent, final, owners = boundary
    objects = {}
    fail = True

    def upload(entries):
        for value, key in entries:
            if key in objects:
                assert objects[key] == value
            objects[key] = value
        if fail:
            raise OSError("private read temporarily unavailable")

    store = SimpleNamespace(
        bucket="henryac/runstore-a782c1d4",
        api=SimpleNamespace(bucket_info=lambda _: SimpleNamespace(private=True)),
        checked_upload=upload,
    )
    observe(loc, baseline, json.loads(baseline), baseline, dataset)
    root = loc / "evaluation-pointers"
    assert not root.exists()
    observe(loc, encoded(parent), parent, baseline, dataset)
    with pytest.raises(OSError):
        flush(loc, dataset, store)
    assert not (root / "latest-verified.json").exists()
    observe(loc, encoded(final), final, baseline, dataset)
    fail = False
    flush(loc, dataset, store)
    latest = read(root / "latest-verified.json")
    assert latest["phase"] == "pending_export" and set(latest["evaluations"]) == {
        "initial",
        "final",
    }
    assert (loc / "native-pointer.json").read_bytes() == baseline
    for st in (parent, final):
        record = read(root / sha(encoded(st)) / "private-readback.json")
        assert objects[record["key"]] == encoded(st)
        assert [objects[k] for k in record["owner_keys"]] == owners
        assert record["original_pointer_sha256"] == sha(baseline)
    terminal = deepcopy(final)
    terminal.update(stage=1, step=0, exports={"envscaler": "fp"}, pending_export=False)
    observe(loc, encoded(terminal), terminal, baseline, dataset)
    flush(loc, dataset, store)
    assert read(root / "latest-verified.json")["phase"] == "exported"
    assert len(objects) == 12


@pytest.mark.parametrize(
    "what",
    ["shard", "history", "case", "partial", "score", "parent", "owner", "manifest"],
)
def test_conflicting_or_partial_state_is_not_verified(boundary, what):
    loc, baseline, dataset, parent, final, owners = boundary
    if what == "shard":
        final["checkpoint_files"]["0"]["sha256"] = "wrong"
    elif what == "history":
        final["report"]["stages"]["envscaler"]["steps"][0]["step"] = 2
    elif what == "case":
        final["report"]["initial_evaluation"]["evaluation"]["task_ids"].reverse()
    elif what == "partial":
        final["report"]["initial_evaluation"]["evaluation"]["scores"].pop()
    elif what == "score":
        final["report"]["stages"]["envscaler"]["evaluation"]["evaluation"]["scores"][
            0
        ] = float("nan")
    elif what == "parent":
        final["report"]["initial_evaluation_provenance"]["parent_identity_sha256"] = (
            "wrong"
        )
    elif what == "owner":
        (loc / "owner-1.json").write_bytes(owners[0])
    elif what == "manifest":
        dataset += b" "
    with pytest.raises(ValueError):
        observe(loc, encoded(final), final, baseline, dataset)
        flush(loc, dataset)
    assert not (loc / "evaluation-pointers/latest-verified.json").exists()
