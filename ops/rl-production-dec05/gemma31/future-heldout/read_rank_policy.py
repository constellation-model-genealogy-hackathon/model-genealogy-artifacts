"""Read the evaluation policy of an existing launch and its rank-zero native contract."""

import json
from pathlib import Path
import subprocess
import sys

base = Path("/srv/gemma31-rl")
ctl = base / "control"
selection = json.loads((ctl / "selection.json").read_bytes())
endpoint = selection["endpoint"]
rank = int(sys.argv[1])
control_group = subprocess.check_output(
    ["systemctl", "show", "gemma31-rl-trainer", "-p", "ControlGroup", "--value"],
    text=True,
).strip()
rows = []
if control_group:
    for pid in (
        (Path("/sys/fs/cgroup") / control_group.lstrip("/") / "cgroup.procs")
        .read_text()
        .split()
    ):
        try:
            argv = (
                (Path("/proc") / pid / "cmdline")
                .read_bytes()
                .rstrip(b"\0")
                .split(b"\0")
            )
            if not any(x.endswith(b"/launch_envscaler.py") for x in argv):
                continue
            env = (Path("/proc") / pid / "environ").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        selected = {
            k.decode(): v.decode()
            for item in env
            if b"=" in item
            for k, v in [item.split(b"=", 1)]
            if k in (b"LOCAL_RANK", b"RANK", b"WORLD_SIZE")
        }
        if "LOCAL_RANK" in selected:
            rows.append(
                dict(
                    local_rank=int(selected["LOCAL_RANK"]),
                    global_rank=int(selected["RANK"]),
                    world=int(selected["WORLD_SIZE"]),
                    skips=b"--skip-heldout-evaluations" in argv,
                    defers=b"--defer-initial-evaluation" in argv,
                    pin=argv[argv.index(b"--release") + 1].decode(),
                )
            )
native = None
ptr = base / "store/runs" / endpoint / "resume-zero3.json"
if rank == 0 and ptr.exists():
    state = json.loads(ptr.read_bytes())
    contract = state["contract"]
    report = state["report"]
    native = dict(
        stage=state["stage"],
        step=state["step"],
        release=contract.get("rl_release"),
        heldout_policy=contract.get("heldout_evaluations"),
        deferred=contract.get("deferred_initial_evaluation", False),
        initial_evaluation_status=report.get("initial_evaluation_status"),
        opening_scores_present="initial_evaluation" in report,
        native_files=len(state["checkpoint_files"]),
        tag=state["tag"],
    )
print(
    json.dumps(
        dict(
            endpoint=endpoint,
            parent=selection["fingerprint"],
            host_rank=rank,
            ranks=sorted(rows, key=lambda row: row["local_rank"]),
            native=native,
        )
    )
)
