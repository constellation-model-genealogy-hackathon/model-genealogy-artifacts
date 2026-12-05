"""Restore the selected failed trainer on its assigned pair after verifying all ranks exited training."""

from pathlib import Path
import json
import os
import shutil
import subprocess as sp
import sys
from controller import BASE, D, SPECS, pair, remote, read, save, utc, production_profile

lane = sys.argv[1] if len(sys.argv) == 2 else "1b"
directory, profile_name, marker_name = {
    "1b": (
        "nutrition-recovery",
        "candidate-nutrition",
        "nutrition-worker-selected.json",
    ),
    "small": (
        "small-native-failure",
        "candidate-medical-skip",
        "worker-recovery-selected.json",
    ),
    "1b-cart": ("1b-cart-recovery", "candidate-nutrition-cart", "worker-recovery-selected.json"),
    "small-bookmark": ("small-bookmark-recovery", "candidate-bookmark-skip", "bookmark-worker-selected.json"),
    "small-bulk": ("small-bulk-beds", "candidate-bulk-skip", "bulk-worker-selected.json"),
    "gpt-ingredients": ("gpt-ingredient-recovery", "candidate-null-ingredients", "ingredient-worker-selected.json"),
    "gpt": ("gpt-native-failure", "candidate-cart", "worker-recovery-selected.json"),
}[lane]
expected_step = 8 if lane == "gpt-ingredients" else 1
if lane == "gpt-ingredients":
    lane = "gpt"
elif lane == "1b-cart":
    lane = "1b"
elif lane in ("small-bulk", "small-bookmark"):
    lane = "small"
q = D / "overnight" / directory
loc = D / lane
meta = read(D / profile_name / "profile.json")
plan = read(q / "staged.json")
failure = read(q / "failure-boundary.json")
assert plan["step"] == failure["restorable_step"] == expected_step
assert plan["training_worker"] == meta["training_worker"]
assert failure["all_16_exited_training"]
assert (
    plan["source_tag"] == failure["tag"]
    and plan["digest_before"] == failure["source_sha256"]
)
history = loc / f"attempt-before-draw{failure['failed_draw']}-{directory}"
history.mkdir(mode=0o700, exist_ok=True)


def recheck(r):
    cmd = f"cd {BASE}/control/draw7-diagnostics && /srv/distillation/trainer/.venv/bin/python stack_names.py offsets.txt"
    return json.loads(remote(lane, r, cmd))


stacks = pair(recheck)
for r, h in enumerate(stacks):
    assert {item["rank"] for item in h} == set(range(r * 8, (r + 1) * 8))
    assert all(
        item["stack"][:2]
        == [
            ["distributed_c10d.py", "destroy_process_group"],
            ["posttrain_zero3.py", "run_zero3"],
        ]
        for item in h
    )
save(q / "before-stop-stacks.json", dict(utc=utc(), hosts=stacks))
src = read(loc / "progress.json")
assert (
    src["durable_checkpoint_step"] == plan["step"]
    and src["completed_optimizer_updates"] == failure["last_signed_adam"]
)
name = f"genealogy31-{lane}-controller-dec05"
# Hold only dispatch of this failed group during the simultaneous compare-and-swap.
sp.run(["systemctl", "--user", "stop", name], check=True)
for file in (
    "progress.json",
    "started.json",
    "first-two-updates.json",
    "first-two-reported.json",
    "stage-0.json",
    "stage-1.json",
    "live-worker-counts.json",
    "first-native-action.json",
    "first-episode-closed.json",
    "first-64-closed.json",
    "first-256-closed.json",
    "first-draw-worker-report.json",
    "native-tool-turn-resume.json",
    "last-controller-error.json",
    "native-turn-restored.json",
    "native-turn-ranks.json",
):
    f = loc / file
    if f.is_file() and not (history / file).exists():
        shutil.copy2(f, history / file)
dest = f"{BASE}/{directory}/next"


def install(r):
    remote(
        lane,
        r,
        'set -eu; systemctl stop gemma31-rl-trainer gemma31-rl-workers gemma31-rl-stage; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; for u in trainer workers stage; do systemctl reset-failed gemma31-rl-$u 2>/dev/null || true; done',
        timeout=135,
    )
    return json.loads(remote(lane, r, f"python3 {dest}/host_switch.py {r}"))


applied = pair(install)
assert all(
    r["release"] == meta["release"] and r["retained_shards"] == 24 for r in applied
)
save(q / "installed.json", dict(utc=utc(), hosts=applied))
for f in history.iterdir():
    if not f.is_file():
        continue
    src = loc / f.name
    if src.is_file() and f.name not in ("progress.json",):
        src.unlink()
last = production_profile(lane)
for i in range(2):
    marker = loc / f"bootstrap-{i}.json"
    old = read(marker)
    assert old["profile"] == read(last / "profile.json")["archive_sha256"]
    shutil.copy2(marker, history / marker.name)
    save(marker, {**old, "profile": meta["archive_sha256"], "updated": utc()})
save(loc / "native-tool-turn-resume.json", plan)
save(
    loc / marker_name,
    {
        k: meta[k]
        for k in ("release", "archive_sha256", "training_worker", "evaluation_worker")
    },
)
assert (
    read(production_profile(lane) / "profile.json")["archive_sha256"]
    == meta["archive_sha256"]
)
if sp.run(["systemctl", "--user", "start", name], capture_output=True).returncode:
    sp.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--unit=" + name,
            "--working-directory=" + str(D),
            "--setenv=PATH=" + os.environ["PATH"],
            "--property=Restart=on-failure",
            "--property=RestartSec=15s",
            str(D.parents[1] / ".venv/bin/python"),
            str(D / "control/controller.py"),
            lane,
        ],
        check=True,
    )
# The archive observer needs the selected worker binding at upcoming retained milestones.
sp.run(
    ["systemctl", "--user", "restart", f"genealogy31-{lane}-custody-dec05"], check=True
)
print(utc(), plan["source_tag"])
