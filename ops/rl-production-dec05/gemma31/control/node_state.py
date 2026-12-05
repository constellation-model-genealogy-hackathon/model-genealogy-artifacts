"""Emit scalar training progress from the assigned guest."""

import json, os, subprocess, sys
from pathlib import Path

D = Path("/srv/gemma31-rl")
logs = D / "logs"


def obj(p):
    return json.loads(p.read_bytes()) if p.is_file() else None


def selected(row):
    keys = (
        "step",
        "stage",
        "loss",
        "grad_norm",
        "lr",
        "policy_updates",
        "generated_tokens_per_second",
        "generation_seconds",
        "backward_seconds",
        "optimizer_seconds",
        "step_seconds_before_checkpoint",
        "checkpoint_mode",
        "checkpoint_seconds",
        "update_tokens",
        "rollout",
        "timing",
        "peak_allocated_gib",
        "peak_reserved_gib",
        "counts",
        "sources",
    )
    out = {k: row[k] for k in keys if k in row}
    seconds = out.get("step_seconds_before_checkpoint", 0)
    if (
        seconds
        and row.get("generated_tokens_per_second") is not None
        and row.get("generation_seconds")
    ):
        actions = row.get("sources", {}).get("rl", {}).get("generated_tokens")
        if actions is None:
            actions = round(row["generated_tokens_per_second"] * row["generation_seconds"])
        out["end_to_end_action_tokens_per_second"] = actions / seconds
        out["generated_actions"] = actions
    return out


def report(rank):
    endpoint = (obj(D / "control/selection.json") or {}).get("endpoint")
    out = D / "store/runs" / (endpoint or "_pending")
    owner = out if rank == 0 else out.with_name(out.name + ".zero3-host-1")
    ptr = out / "resume-zero3.json"
    state = obj(ptr) if rank == 0 else None
    f = logs / "trainer.log"
    updates = {}
    events = []
    if f.is_file():
        with f.open("rb") as stream:
            for line in stream:
                if not line.startswith(b"{"):
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if (
                    row.get("stage") == "envscaler"
                    and row.get("step_seconds_before_checkpoint") is not None
                ):
                    updates[row["step"]] = selected(row)
                elif row.get("event") in {
                    "checkpoint_committed",
                    "evaluation_finished",
                    "evaluation_started",
                    "envscaler_launch",
                }:
                    events.append(
                        {
                            k: row[k]
                            for k in (
                                "event",
                                "tag",
                                "step",
                                "stage",
                                "phase",
                                "count",
                                "save_seconds",
                                "release",
                                "mean_reward",
                            )
                            if k in row
                        }
                    )
    cursor = 0
    pointer = None
    if state:
        steps = (
            state.get("report", {})
            .get("stages", {})
            .get("envscaler", {})
            .get("steps", [])
        )
        for row in steps:
            updates[row["step"]] = selected(row)
        cursor = len(steps)
        pointer = dict(
            tag=state.get("tag"),
            stage=state.get("stage"),
            step=state.get("step"),
            exports=state.get("exports", {}),
        )
    units = {}
    for name in ("prepare", "parent", "stage", "trainer", "workers"):
        p = subprocess.run(
            [
                "systemctl",
                "show",
                "gemma31-rl-" + name,
                "--property=LoadState,ActiveState,SubState,ExecMainStatus",
                "--no-pager",
            ],
            capture_output=True,
            text=True,
        )
        units[name] = dict(
            line.split("=", 1) for line in p.stdout.splitlines() if "=" in line
        )
    return dict(
        rank=rank,
        network=(logs / "network.ready").exists(),
        prepared=(logs / "prepare.ready").exists(),
        received=(logs / "parent.received").exists(),
        restored_parent=obj(logs / "transfer-verified.json"),
        stage=(logs / "stage.ready").exists(),
        verified_parent=obj(logs / "parent.verified.json"),
        verified_template=obj(logs / "template.verified.json"),
        workers=obj(logs / "workers.verified.json"),
        updates=list(updates.values()),
        events=events,
        owner_exists=(owner / ".zero3-run.json").is_file(),
        cursor=cursor,
        pointer=pointer,
        units=units,
    )


if __name__ == "__main__":
    print(json.dumps(report(int(sys.argv[1]))))
