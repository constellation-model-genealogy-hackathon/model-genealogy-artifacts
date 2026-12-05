"""Verify the qualified treatment-input repair on the dict-shaped Richmond failure."""

import ast
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

q = Path(__file__).resolve().parent
D = q.parents[1]
source = D.parent / "rl-16-dec05-finland/recovery/medical-readiness"
services = (
    D.parent
    / "gemma12-richmond-rl-dec05/payload/meal-timezone-validation/selected/services"
)
sys.path.insert(0, str(services))
from worker import Sandbox


def read(p):
    return json.loads(p.read_bytes())


def pin(box):
    return sha256(
        json.dumps(box.identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


os.umask(0o077)
fin = read(source / "qualification.json")
before = D / "candidate-skip-heldout/profile/services/rl-bundle"
after = source / "rl-bundle"
leaf = read(q / "private-leaf.json")["error"]
assert (
    "line 716, in mark_patient_medically_ready" in leaf
    and "'dict' object has no attribute 'lower'" in leaf
)
assert (
    fin["matched_terminal_rewards"] == 50 and fin["existing_responses_matched"] == 250
)
tasks_pin = sha256((before / "tasks.json").read_bytes()).hexdigest()
assert (
    tasks_pin
    == fin["tasks_sha256"]
    == sha256((after / "tasks.json").read_bytes()).hexdigest()
)
target_pin = sha256((after / "environments.json").read_bytes()).hexdigest()
assert target_pin == fin["candidate_env_sha256"]
tasks = [r for r in read(before / "tasks.json") if r["env_id"] == "env_180_rl"]
assert len(tasks) == 50
errors = matches = corrected = terminals = 0
with ExitStack() as clean:
    tmp = Path(clean.enter_context(TemporaryDirectory(dir=q)))
    boxes = []
    for i, bundle in enumerate((before, after)):
        pm = tmp / str(i)
        shutil.copytree(bundle, pm)
        pm.chmod(0o755)
        for f in pm.iterdir():
            f.chmod(0o444)
        box = Sandbox(
            pm,
            (services / "upstream").resolve(),
            "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6",
            12,
        )
        clean.callback(box.close)
        boxes.append(box)
    observed = list(map(pin, boxes))
    assert observed == [
        read(D / "small/started.json")["profile"]["training_worker"],
        fin["new_train_worker"],
    ]
    for task in tasks:
        init = json.loads(task["init_config"])
        patient, record = next(
            (p, v["medical_record_id"])
            for p, v in init["patients"].items()
            if v["current_status"] != "medically ready"
            and v.get("medical_record_id") in init["medical_records"]
            and any(a["patient_id"] == p for a in init["admissions"].values())
            and isinstance(
                init["medical_records"][v["medical_record_id"]].get(
                    "treatment_history"
                ),
                list,
            )
        )

        def reset(box):
            return box.call("reset", dict(task_id=task["task_id"], seed=716))["session"]

        def act(box, sid, method, **args):
            return box.call(
                "step", dict(session=sid, action=dict(name=method, arguments=args))
            )

        for i, b in enumerate(boxes):
            sid = reset(b)
            got = act(
                b,
                sid,
                "update_medical_record",
                medical_record_id=record,
                new_treatments=[{"text": "completed"}],
            )
            if i == 0:
                try:
                    act(b, sid, "mark_patient_medically_ready", patient_id=patient)
                except RuntimeError as exc:
                    assert "line 716, in mark_patient_medically_ready" in str(
                        exc
                    ) and "'dict' object has no attribute 'lower'" in str(exc)
                else:
                    raise AssertionError("The physical exception did not reproduce")
                errors += 1
            else:
                assert not got["done"] and "must contain text" in got["observation"]
                corrected += 1
            assert b.call("close", dict(session=sid))["closed"]
        sessions = list(map(reset, boxes))
        for method, args in (
            ("get_patient_medical_record", dict(patient_id=patient)),
            ("mark_patient_medically_ready", dict(patient_id=patient)),
            (
                "update_medical_record",
                dict(medical_record_id=record, new_treatments=["treatment completed"]),
            ),
            ("mark_patient_medically_ready", dict(patient_id=patient)),
            ("chat_with_user", dict(content="Task Completed")),
        ):
            replies = [act(b, sid, method, **args) for b, sid in zip(boxes, sessions)]
            assert replies[0] == replies[1]
            matches += 1
        assert replies[0]["done"]
        terminals += 1
        for b, sid in zip(boxes, sessions):
            assert b.call("close", dict(session=sid))["closed"]
link = q / "rl-bundle"
if not link.exists():
    link.symlink_to(after)
assert link.resolve() == after.resolve()
result = dict(
    method="mark_patient_medically_ready",
    setter="update_medical_record",
    old_pins=[observed[0]],
    candidate_pin=observed[1],
    matched_terminal_rewards=terminals,
    matching_native_responses=matches,
    corrected_calls=corrected,
    original_errors=errors,
    environment_sha256=target_pin,
    tasks_sha256=tasks_pin,
    heldout_worker=fin["eval_worker"],
    prior_qualification_sha256=sha256(
        (source / "qualification.json").read_bytes()
    ).hexdigest(),
)
(q / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
