"""Audit the ordinary signed terminal pointer, then inspect the two assigned GPU hosts for handoff."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

rank = int(sys.argv[1])
mode = sys.argv[2]
endpoint = sys.argv[3]
release = sys.argv[4]
skip = sys.argv[5] == "skip"
instance = sys.argv[6]
base = Path("/srv/gemma31-rl")


def read(p):
    return json.loads(p.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(*cmd):
    return subprocess.check_output(cmd, text=True)


assert read(base / "control/selection.json")["endpoint"] == endpoint
assert Path("/var/lib/cloud/data/instance-id").read_text().strip() == instance
props = dict(
    s.split("=", 1)
    for s in run(
        "systemctl",
        "show",
        "gemma31-rl-trainer",
        "-p",
        "Result,ExecMainStatus,ActiveState,SubState,ExecMainStartTimestamp,ExecMainExitTimestamp",
    ).splitlines()
)
assert (
    props["ExecMainStatus"] == "0"
    and props["Result"] == "success"
    and props["SubState"] in ("exited", "dead")
)
uuids = run("nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader").splitlines()
live = run(
    "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"
).strip()
assert (
    len(uuids) == len(set(uuids)) == 8
    and all(s.startswith("GPU-") for s in uuids)
    and not live
)
result = dict(rank=rank, instance=instance, uuid=uuids, trainer=props, gpu_processes=0)
if rank == 0:
    out = base / "store/runs" / endpoint
    raw = (out / "resume-zero3.json").read_bytes()
    state = json.loads(raw)
    assert (
        state["stage"] == 1
        and state["step"] == 0
        and state["contract"]["rl_release"] == release
    )
    report = state["report"]
    stage = report["stages"]["envscaler"]
    assert [s["step"] for s in stage["steps"]] == list(range(1, 17)) and all(
        s["policy_updates"] == 1 for s in stage["steps"]
    )
    assert (
        len(state["checkpoint_files"]) == 48
        and len(state["checkpoint_files_by_host"]) == 2
    )
    result.update(
        pointer_sha256=sha(raw),
        tag=state["tag"],
        export=state["exports"]["envscaler"],
        midpoint=report["intermediate_exports"][
            "intermediate-checkpoints/envscaler/step-000008"
        ],
    )
    if skip:
        assert state["contract"].get("heldout_evaluations") == "skipped_by_user"
        assert (
            report["initial_evaluation_status"]
            == stage["evaluation_status"]
            == "skipped_by_user"
        )
        assert (
            "initial_evaluation" not in report
            and "evaluation" not in stage
            and "evaluation_vs_previous" not in stage
        )
        result["evaluations"] = {
            phase: {"status": "skipped_by_user"} for phase in ("opening", "final")
        }
    else:
        reference = sorted(
            row["task_id"] for row in read(base / "job/workers/evaluation.json")
        )
        result["evaluations"] = {}
        for phase, panel in (
            ("opening", report["initial_evaluation"]),
            ("final", stage["evaluation"]),
        ):
            data = panel["evaluation"]
            assert data["count"] == len(reference) == len(data["scores"]) == 299
            assert sorted(data["task_ids"]) == reference and all(
                math.isfinite(s) for s in data["scores"]
            )
            result["evaluations"][phase] = dict(
                count=299,
                sha256=sha(
                    json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
                ),
            )
if mode == "handoff":
    subprocess.run(["systemctl", "stop", "gemma31-rl-workers"], check=True, timeout=45)
    listeners = run("ss", "-H", "-lnt")
    busy = [
        row.split()[3]
        for row in listeners.splitlines()
        if row.split()[3].rsplit(":", 1)[-1]
        in {"18869", "18870", "18871", "18872", "18873", "29513"}
    ]
    assert (
        not busy
        and not run(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"
        ).strip()
    )
    result["released_listeners"] = [18869, 18870, 18871, 18872, 18873, 29513]
print(json.dumps(result))
