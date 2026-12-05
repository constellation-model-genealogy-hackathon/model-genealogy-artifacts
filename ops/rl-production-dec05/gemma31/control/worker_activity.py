"""Mirror the first production draw's worker counts. Runs on the controller, without changing either guest."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shlex
import time
import json

from controller import D, END, SPECS, pair, read, remote, save, utc


def observe(lane):
    folder = D / lane
    if not (folder / "started.json").is_file():
        return
    progress = read(folder / "progress.json")
    if time.time() >= progress["scheduled_end"]:
        return
    if (folder / "first-draw-worker-report.json").is_file():
        return
    since = read(folder / "started.json")["utc"]
    probe = Path(__file__).with_name("native_worker_readback.py").read_bytes()
    def collect(rank):
        row = json.loads(remote(lane, rank, "python3 - " + shlex.quote(since), input=probe, timeout=60))
        return dict(host=rank, **row)
    hosts = pair(collect)
    counts = Counter()
    for host in hosts:
        for box in host["containers"]:
            if box["bundle"] == "rl-bundle":
                counts.update(box["counts"])
    stats = next((row.get("sources", {}).get("rl") for row in progress.get("updates", []) if row.get("step") == 1), None)
    report = dict(
        utc=utc(), since=since, hosts=hosts, training_counts=dict(counts),
        completed_optimizer_updates=progress.get("completed_optimizer_updates"),
        first_draw_trainer_statistics=stats,
    )
    save(folder / "live-worker-counts.json", report)
    for name, reached in (
        ("first-native-action", counts["executed_nonterminal"] + counts["native_terminals"] > 0),
        ("first-episode-closed", counts["closes"] > 0),
        ("first-64-closed", counts["closes"] >= 64),
        ("first-256-closed", counts["closes"] >= 256),
    ):
        path = folder / f"{name}.json"
        if reached and not path.exists():
            save(path, report)
    if stats or progress.get("phase") == "trainer failed":
        save(folder / "first-draw-worker-report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", choices=SPECS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.once:
        observe(args.once)
    else:
        while time.time() < END:
            for lane in SPECS:
                try:
                    observe(lane)
                except Exception as exc:
                    print(utc(), lane, type(exc).__name__, str(exc)[:400], flush=True)
            time.sleep(35)
