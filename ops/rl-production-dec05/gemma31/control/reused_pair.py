"""Authenticate the GPT owner's existing-host transfer before any Gemma host operation."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from fleet import D


HOSTS = (
    ("inst_gckF_rGuhS4v6aZHx0LbN", "gemma-12b-dec04-04-r1", "10.78.40.4"),
    ("inst_kPV14zJm6NTKSZzO_dqcK", "gemma-12b-dec04-11-r2", "10.78.40.6"),
)
CONTRACTION = int(datetime(2026, 12, 5, 11, tzinfo=timezone.utc).timestamp())
HANDOFF = D.parents[1] / "outputs/sft-mfu-dec04/deadline/richmond/gpt20-rl/31b-handoff"


def digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def release():
    path = HANDOFF / "released.json"
    if not path.exists():
        return None
    payload = path.read_bytes()
    row = json.loads(payload)
    if row.get("scope") != "gemma31-rl" or row.get("instances") != [
        h[0] for h in HOSTS
    ]:
        raise ValueError("GPT owner release must identify the assigned physical pair")
    checkpoints, evaluations = row["checkpoints"], row["evaluations"]
    for step in ("8", "16"):
        if not all(digest(checkpoints[step][kind]) for kind in ("native", "portable")):
            raise ValueError(
                f"Missing genuine GPT native or portable receipt at {step}"
            )
    for phase in ("initial", "final"):
        if evaluations[phase]["count"] != 299 or not digest(
            evaluations[phase]["sha256"]
        ):
            raise ValueError(f"Missing complete GPT {phase} evaluation")
    idle = row["idle"]
    if (
        [r["instance"] for r in idle] != [h[0] for h in HOSTS]
        or [r["ip"] for r in idle] != [h[2] for h in HOSTS]
        or any(
            r["gpu_processes"] != 0
            or len(r["gpu_uuids"]) != 8
            or r["unit"]
            != {"ActiveState": "inactive", "Result": "success", "ExecMainStatus": "0"}
            for r in idle
        )
        or len({uid for r in idle for uid in r["gpu_uuids"]}) != 16
    ):
        raise ValueError(
            "Both GPT guests must be released idle after successful trainer exit"
        )
    return {
        "source": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "instances": row["instances"],
        "checkpoints": checkpoints,
        "evaluations": evaluations,
    }


def guest_cutoff():
    # Extending the inherited guests requires a new explicit portfolio handoff.
    return CONTRACTION
