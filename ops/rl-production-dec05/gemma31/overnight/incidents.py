"""Notify the assigned owners of new native worker exceptions without changing trainers."""

import fcntl
import json
import os
import shlex
import time

from watch import PORTFOLIO, maybe, o, send
from controller import END, SPECS, folder, pair, remote, save, utc
from report_first_updates import RL_OWNER


def poll(lane):
    start = maybe(folder(lane) / "started.json")
    if not start or (o / lane / "released.json").exists():
        return
    progress = maybe(folder(lane) / "progress.json")
    if len(progress.get("hosts", [])) != 2 or any(
        h["units"]["workers"]["SubState"] != "running" for h in progress["hosts"]
    ):
        return
    last = o / lane / "worker-traffic.json"
    prior = maybe(last)
    since = prior.get("until") if prior.get("attempt") == start["utc"] else start["utc"]
    until = utc()
    body = (o / "worker_errors.py").read_bytes()
    records = pair(
        lambda rank: json.loads(
            remote(
                lane,
                rank,
                shlex.join(["python3", "-", since, until]),
                input=body,
                timeout=45,
            )
        )
    )
    latest = max((h["latest"] or "" for h in records), default="")
    if prior.get("attempt") == start["utc"]:
        latest = max(latest, prior.get("latest") or "")
    for rank, host in enumerate(records):
        for error in host["errors"]:
            key = f"{lane}-{rank}-{error['utc']}-{error['sha256'][:12]}"
            path = o / "worker-errors" / (key + ".json")
            if not path.exists():
                save(
                    path,
                    dict(
                        lane=lane,
                        rank=rank,
                        attempt=start["utc"],
                        error=error,
                        actual=progress.get("completed_optimizer_updates"),
                        saved=progress.get("durable_checkpoint_step"),
                    ),
                )
            send(
                key,
                f"31B {lane} native worker exception on host {rank} at {error['utc']}: "
                f"{error['exception']} in {error['method']} line {error['line']}. "
                f"Last observed Adam {progress.get('completed_optimizer_updates')}, "
                f"native {progress.get('durable_checkpoint_step')}. Checking whether the "
                f"trainer advanced or entered teardown; pair remains assigned. {path}",
                (RL_OWNER, PORTFOLIO),
            )
    save(
        last,
        dict(
            attempt=start["utc"],
            since=since,
            until=until,
            latest=latest or None,
            responses=[h["responses"] for h in records],
            other_log_lines=[h["other_log_lines"] for h in records],
        ),
    )


def main():
    os.umask(0o077)
    with (o / "worker-observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while time.time() < END:
            for lane in SPECS:
                try:
                    poll(lane)
                except Exception as exc:
                    save(
                        o / lane / "worker-observer-error.json",
                        dict(utc=utc(), error=str(exc)[:400]),
                    )
            time.sleep(min(45, max(1, END - time.time())))


if __name__ == "__main__":
    main()
