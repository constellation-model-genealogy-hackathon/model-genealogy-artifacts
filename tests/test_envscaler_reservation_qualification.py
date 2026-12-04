import json

import pytest
import yaml

from genealogy_artifacts.recipe import checksum
from scripts import qualify_envscaler_reservation as reservation


def test_qualification_edits_only_native_class_and_training_worker(
    tmp_path, monkeypatch
):
    bundle = tmp_path / "released"
    bundle.mkdir()
    tasks = bundle / "tasks.json"
    tasks.write_bytes(b'[{"task_id":"test","verifier":"pinned"}]\n')
    line = "now_iso = datetime.datetime.utcnow().isoformat()"
    original_code = "class HospitalBedReservationSystem:\n    " + line
    envs = {
        reservation.ENV_ID: {"env_class_code": original_code, "description": line},
        "control": {"env_class_code": "def other():\n    " + line},
    }
    source = bundle / "environments.json"
    source.write_text(json.dumps(envs, indent=2) + "\n")
    original_bytes = source.read_bytes()
    monkeypatch.setattr(reservation, "RELEASE", checksum(source))
    monkeypatch.setattr(reservation, "TASKS", checksum(tasks))
    envs[reservation.ENV_ID]["env_class_code"] = original_code.replace(
        "datetime.datetime", "datetime"
    )
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(envs, indent=2) + "\n")
    monkeypatch.setattr(reservation, "REPAIRED", checksum(expected))
    config = {
        "datasets": {
            "rl": {"worker_sha256": reservation.ORIGINAL_WORKER, "num_samples": 1700},
            "evaluation": {"worker_sha256": "independent"},
        },
        "stages": [{"steps": 64}],
    }
    template = tmp_path / "recipe.yaml"
    template.write_text(yaml.safe_dump(config))
    out = tmp_path / "qualification"
    reservation.prepare(bundle, out, template)
    assert (out / "rl-bundle/environments.json").read_bytes() == expected.read_bytes()
    assert (out / "rl-bundle/tasks.json").read_bytes() == tasks.read_bytes()
    assert source.read_bytes() == original_bytes
    assert yaml.safe_load(template.read_text()) == config
    config["datasets"]["rl"]["worker_sha256"] = reservation.FIXED_WORKER
    assert yaml.safe_load((out / "qualification.yaml").read_text()) == config

    with pytest.raises(FileExistsError):
        reservation.prepare(bundle, out, template)
    stale = tmp_path / "stale"
    tasks.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Wrong source bundle"):
        reservation.prepare(bundle, stale, template)
    assert not stale.exists()
