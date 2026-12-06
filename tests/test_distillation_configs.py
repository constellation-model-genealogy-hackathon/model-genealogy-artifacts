from array import array
from pathlib import Path

import pytest

from genealogy_artifacts.distillation_pools import proportional_targets
from genealogy_artifacts.posttrain_data import Example, stage_batches
from genealogy_artifacts.posttrain_recipe import stage_draws, validate_stage
from scripts.audit_distillation_pools import largest_if_doses
from scripts.bind_distillation_sft import bind_stage, bound_stages, exposure, read_yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "distillation"


def test_independent_if_runs_can_reuse_rows_but_inherit_parent_exposure():
    runs = {
        "small": {"stages": [{"tokens": {"large/if": 10}}]},
        "parent": {
            "stages": [{"tokens": {"large/if": 20, "large/math": 100}}],
        },
        "first": {
            "parent": "parent",
            "stages": [{"tokens": {"large/if": 7}}, {"tokens": {"large/if": 3}}],
        },
        "second": {"parent": "parent", "stages": [{"tokens": {"large/if": 4}}]},
    }
    assert largest_if_doses(runs) == {"large/if": 30}


def test_cohort_if_audit_uses_largest_independent_lineage():
    import json

    audit = json.loads((CONFIGS / "pool-audit.json").read_text())
    for pool in audit["reusable_if_pool_capacity"].values():
        required = max(pool["largest_lineage_target_by_student"].values())
        assert pool["largest_lineage_target"] == required
        assert pool["gap"] == max(0, required - pool["unique_collection_tokens"])


def test_cohort_endpoints_and_parent_checkpoints():
    controls = set()
    endpoints = parents = 0
    for path in sorted(CONFIGS.glob("*.yaml")):
        if path.name == "common.yaml":
            continue
        student = read_yaml(path)
        for run in student["runs"].values():
            assert all(
                n > 0 for stage in run["stages"] for n in stage["tokens"].values()
            )
            if run.get("shared_parent"):
                parents += 1
            else:
                endpoints += 1
            if parent := run.get("parent"):
                assert student["runs"][parent]["shared_parent"]
        controls.update(control["model_id"] for control in student.get("controls", []))
    assert (endpoints, parents) == (17, 2)
    assert len(controls) == 4


def test_token_budget_preserves_frozen_rows_and_resume():
    lengths = {"math": [5, 9, 4, 5, 5], "if": [2, 3, 1, 8]}
    sft = {**read_yaml(CONFIGS / "common.yaml")["sft"], "batch_input_tokens": 12}
    rows = {key: [(size, 1) for size in sizes] for key, sizes in lengths.items()}
    draws = {key: len(sizes) for key, sizes in lengths.items()}
    spec, input_counts = bind_stage(
        {"name": "stage", "tokens": {"pool": 9}}, rows, draws, {}, sft, 123, 2, 0.5
    )
    assert len(spec["export_at"]) == 1
    datasets = {name: {"kind": "frozen"} for name in lengths}
    assert validate_stage(spec, datasets)["batch_sizes"] == spec["batch_sizes"]
    assert max(input_counts) <= 12
    assert sum(input_counts) == sum(map(sum, lengths.values()))
    assert len(set(spec["batch_sizes"])) > 1
    inputs = {name: list(enumerate(sizes)) for name, sizes in lengths.items()}
    batches = list(stage_batches(spec, inputs, 123))
    assert input_counts == [sum(v for _, (_, v) in batch) for batch in batches]
    assert (
        len({(name, i) for batch in batches for name, (i, _) in batch})
        == stage_draws(spec)
        == 9
    )
    for start in range(spec["steps"] + 1):
        assert list(stage_batches(spec, inputs, 123, start)) == batches[start:]
    with pytest.raises(ValueError, match="row count"):
        validate_stage({**spec, "batch_sizes": [1]}, datasets)


def test_curriculum_start_hold_and_portable_continuation():
    gpt = read_yaml(CONFIGS / "gpt-oss-20b.yaml")
    binding = {
        "stages": {"beam-math": {}},
        "initialization": f"{gpt['model_id']}@{gpt['revision']}",
    }
    with pytest.raises(ValueError, match="Every stage"):
        bound_stages(gpt, "gpt-oss-20b-curriculum", binding)
    llama = read_yaml(CONFIGS / "llama-3.1-70b-instruct.yaml")
    run_id = next(iter(llama["runs"]))
    first, stages = bound_stages(
        llama,
        run_id,
        {"stages": {"large-math": {}}, "initialization": f"{run_id}/inkling-if"},
    )
    assert (first, stages[0]["name"]) == (1, "large-math")


def test_binding_reads_verified_labels_and_checks_component_quota(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from genealogy_artifacts.recipe import checksum, write_json
    from scripts.bind_distillation_sft import frozen_lengths

    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    shard = tmp_path / "part.parquet"
    pq.write_table(
        pa.table(
            {
                "input_ids": [[1, 2, 3], [4, 5]],
                "labels": [[-100, 2, 3], [-100, 5]],
                "supervised_tokens": [2, 1],
                "request_id": ["a", "b"],
            }
        ),
        shard,
    )
    manifest = tmp_path / "dataset.json"
    write_json(
        manifest,
        dict(
            recipe_sha256="a" * 64,
            split="train",
            distillation_origin={"source": "a/b", "handoff_sha256": "h"},
            shards=[dict(file=shard.name, sha256=checksum(shard), rows=2)],
            tokenizer={tokenizer.name: checksum(tokenizer)},
        ),
    )
    source = dict(
        kind="frozen",
        path=str(tmp_path),
        approved_recipe_sha256="a" * 64,
        manifest_sha256=checksum(manifest),
    )
    origin = {"source": "a/b", "handoff_sha256": "h"}
    seen = set()
    assert frozen_lengths(source, tmp_path, 8, seen, origin) == [(3, 2), (2, 1)]
    with pytest.raises(ValueError, match="duplicate accepted request"):
        frozen_lengths(source, tmp_path, 8, seen, origin)
    with pytest.raises(ValueError, match="over-context"):
        frozen_lengths(source, tmp_path, 2, set(), origin)
    with pytest.raises(ValueError, match="manifest checksum"):
        frozen_lengths(
            {**source, "manifest_sha256": "f" * 64}, tmp_path, 8, set(), origin
        )


def test_proportional_second_pass_and_exact_final_role_mask():
    assert proportional_targets({"z": 2, "a": 2}, 5, 2) == {"a": 3, "z": 2}
    assert proportional_targets({"x": 0, "y": 2}, 3, 2) == {"x": 0, "y": 3}
    with pytest.raises(ValueError, match="gap 1"):
        proportional_targets({"z": 2, "a": 2}, 9, 2)
    rows = {"z": [(5, 3), (5, 3)]}
    n, keep = exposure(rows["z"], "z", 17, 11, 2)
    assert (n, keep) == (4, 2)
    sft = {**read_yaml(CONFIGS / "common.yaml")["sft"], "batch_input_tokens": 5}
    spec, _ = bind_stage(
        {"name": "stage", "tokens": {"agentic": 11}},
        rows,
        {"z": n},
        {"z": keep},
        sft,
        17,
        2,
    )
    data = {
        "z": [
            Example(
                str(i), array("i", [0, 2, 3, 4, 5]), array("i", [-100, 2, -100, 4, 5])
            )
            for i in range(2)
        ]
    }
    batches = list(stage_batches(spec, data, 17))
    assert (
        len({b[0][1].key for b in batches[:2]})
        == len({b[0][1].key for b in batches[2:]})
        == 2
    )
    assert list(batches[-1][0][1].labels) == [-100, -100, -100, 4, 5]
    assert all(list(row.labels) == [-100, 2, -100, 4, 5] for row in data["z"])
    assert (
        sum(sum(t != -100 for t in row.labels) for b in batches for _, row in b) == 11
    )
    assert list(stage_batches(spec, data, 17, 3)) == batches[3:]
