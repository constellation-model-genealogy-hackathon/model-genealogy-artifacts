"""Run the two filled Richmond reservations at their observed safe boundaries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import tarfile
import time

from fleet import D, END, IB, POOL, SLOTS, save, sf

R = D.parents[1]
BASE = "/srv/gemma31-rl"
PROFILE = D / "selected-worker-cb48c80f"
SPECS = {
    "1b": ["inst_W1AlDz70MprK5LdoiJKFB", "inst_HVexujAOf4hC8wRimSeLm"],
    "small": ["inst_LVQhUBQa1jakPaohoGIHR", "inst_Qtz6GfwYHVEvFkNMORblc"],
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def folder(lane):
    return D / lane


def addr(lane, rank):
    return f"10.78.40.{SLOTS[lane][2] + rank}"


def pair(fn):
    with ThreadPoolExecutor(2) as e:
        return list(e.map(fn, (0, 1)))


def selection(lane):
    dest = folder(lane) / "selection.json"
    if dest.exists():
        return read(dest)
    if lane == "1b":
        source = R / "outputs/gemma31-1b-rl-dec05/job/source/verified.json"
        receipt = read(source)
        mirror = read(D / "handoff/source-read-verified.json")
        assert (
            mirror["original_export_fp"] == receipt["fingerprint"]
            and mirror["pointer_sha256"] == receipt["pointer_sha256"]
        )
    else:
        area = R / "outputs/sft-mfu-dec04"
        winner = area / "gemma-opt/sf-goldfield/custody/first-lower-rl-parent.json"
        alias = area / "deadline/gemma-firm-sf/goldfield-custody/rl-reader-smaller.json"
        if not winner.exists() or not alias.exists():
            return None
        row = read(winner)
        claim = read(alias)
        name = row["name"]
        binding = next(
            x
            for x in read(PROFILE / "profile/bindings.json")["parents"]
            if x["id"] == name
        )
        assert (
            name in {"gemma-31b-large-50m-each", "gemma-31b-large-100m-each"}
            and claim["relative"] == name
        )
        assert (
            row["fingerprint"] == claim["fingerprint"]
            and row["private_pointer_sha256"] == claim["pointer_sha256"]
        )
        assert (
            row["steps"] == binding["terminal_updates"]
            and claim["weight_files"] == 832
            and claim["weight_bytes"] == 61394787376
        )
        receipt = dict(
            endpoint=name,
            fingerprint=row["fingerprint"],
            pointer_sha256=claim["pointer_sha256"],
            sft_execution_recipe=binding["execution_recipe"],
            optimizer_updates=row["steps"],
            supervised_tokens=row["supervised"],
            source_election=str(winner),
            source_access=str(alias),
        )
    save(dest, receipt)
    return receipt


def inventory(lane):
    result = []
    for rank, id_ in enumerate(SPECS[lane]):
        row = sf("instances", "get", id_)
        if (
            row["id"],
            row["name"],
            row["pool"]["id"],
            row["private_ip"],
            row["infiniband_partition"],
        ) != (id_, f"gemma31-rl-dec05-{lane}-{rank}", POOL, addr(lane, rank), IB):
            raise ValueError(f"Unexpected allocation for logical rank {rank}")
        result.append(
            {
                k: row.get(k)
                for k in (
                    "id",
                    "status",
                    "priority_level",
                    "private_ip",
                    "expected_shutdown_at",
                )
            }
        )
    return result


def protect(lane, rows):
    if any(row["status"] != "running" for row in rows):
        return
    for row in rows:
        if row["priority_level"] != "critical":
            sf("instances", "set", row["id"], "--priority", "critical", "--yes")
    actual = inventory(lane)
    assert all(
        row["priority_level"] == "critical" and row["status"] == "running"
        for row in actual
    )
    save(folder(lane) / "critical.json", dict(utc=utc(), instances=actual))


def ssh(lane, rank):
    path = folder(lane) / f"connection-{rank}.json"
    if path.exists():
        gateway = read(path)
    else:
        row = sf("instances", "ssh", "--login", "root", SPECS[lane][rank])
        host = next(
            (row.get(k) for k in ("hostname", "host", "ip", "address") if row.get(k)),
            None,
        )
        if not host or not re.fullmatch(r"[A-Za-z0-9.:-]+", host):
            raise ConnectionError("SSH gateway pending")
        gateway = {"host": host, "port": int(row.get("port", 22))}
        save(path, gateway)
    return [
        "ssh",
        "-p",
        str(gateway["port"]),
        "-i",
        str(Path.home() / ".ssh/id_ed25519"),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=" + str(folder(lane) / f"hostkey-{rank}"),
        "root@" + gateway["host"],
    ]


def remote(lane, rank, cmd, input=None, timeout=50):
    result = sp.run(
        ssh(lane, rank) + [cmd], input=input, capture_output=True, timeout=timeout
    )
    if result.returncode:
        raise RuntimeError(
            f"{lane} rank {rank} remote rc {result.returncode}: "
            + result.stderr.decode(errors="replace")[-600:]
        )
    return result.stdout


def put(lane, rank, path, raw):
    remote(
        lane,
        rank,
        "umask 077 && cat >"
        + shlex.quote(str(path) + ".partial")
        + " && mv -T "
        + shlex.quote(str(path) + ".partial")
        + " "
        + shlex.quote(str(path)),
        input=raw,
        timeout=240,
    )


def unit(lane, rank, name, argv, *, log):
    cmd = shlex.join(
        [
            "systemd-run",
            "--quiet",
            "--unit=gemma31-rl-" + name,
            "--property=RemainAfterExit=yes",
            "--property=StandardOutput=append:" + BASE + "/logs/" + log,
            "--property=StandardError=append:" + BASE + "/logs/" + log,
            "--working-directory=" + BASE,
            *argv,
        ]
    )
    remote(
        lane,
        rank,
        "if ! systemctl is-active --quiet gemma31-rl-"
        + name
        + "; then "
        + cmd
        + "; fi",
    )


def bootstrap(lane, rank):
    local = folder(lane)
    marker = local / f"bootstrap-{rank}.json"
    if marker.exists():
        if read(marker)["profile"] != read(PROFILE / "profile.json")["archive_sha256"]:
            raise ValueError("Guest bootstrap belongs to a different worker selection")
        return
    check = shlex.quote(" " + addr(lane, rank) + "/")
    remote(
        lane,
        rank,
        "ip -4 -o addr show dev ens1 | grep -F "
        + check
        + " >/dev/null && umask 077 && mkdir -p "
        + BASE
        + "/control "
        + BASE
        + "/logs",
    )
    peer_key = local / "peer-reader"
    files = {
        "source-read": D / "handoff/source-read",
        "source.known": D / "handoff/seat1.known_hosts",
        "peer.pub": peer_key.with_suffix(".pub"),
    }
    for name in [
        "node-prepare.sh",
        "node-stage.sh",
        "node-parent.sh",
        "select_trainer.py",
        "train.sh",
        "node_state.py",
        "retain.py",
        "docker.json",
    ]:
        files[name] = D / "control" / name
    for name in (
        "node_payload.py",
        "portable_stage.py",
        "node_signed_parts.py",
        "checkpoint_payload.py",
        "31b-schema.json",
    ):
        files[name] = D / "custody" / name
    if rank == 1:
        files["peer-key"] = peer_key
    temp = io.BytesIO()
    with tarfile.open(fileobj=temp, mode="w:gz") as t:
        for name, p in files.items():
            raw = p.read_bytes()
            entry = tarfile.TarInfo(name)
            entry.mode = 0o600
            entry.size = len(raw)
            t.addfile(entry, io.BytesIO(raw))
    remote(
        lane,
        rank,
        "umask 077 && tar xzf - -C " + BASE + "/control",
        input=temp.getvalue(),
    )
    artifact = (PROFILE / "profile.tgz").read_bytes()
    digest = read(PROFILE / "profile.json")["archive_sha256"]
    assert sha(artifact) == digest
    put(lane, rank, BASE + "/control/profile.tgz", artifact)
    remote(
        lane,
        rank,
        "cd "
        + BASE
        + "/control && echo '"
        + digest
        + "  profile.tgz' | sha256sum --quiet -c - && umask 077 && mkdir -p profile && tar xzf profile.tgz -C profile && cd profile && sha256sum --quiet -c SHA256SUMS",
    )
    unit(
        lane,
        rank,
        "prepare",
        ["/bin/bash", BASE + "/control/node-prepare.sh", addr(lane, rank), str(rank)],
        log="prepare.log",
    )
    save(marker, dict(utc=utc(), instance=SPECS[lane][rank], profile=digest))


def state(lane, rank):
    return json.loads(
        remote(lane, rank, "python3 " + BASE + "/control/node_state.py " + str(rank))
    )


def launch(lane, rank, mode="start"):
    unit(
        lane,
        rank,
        "trainer",
        [
            "/bin/bash",
            BASE + "/control/train.sh",
            str(rank),
            addr(lane, 0),
            SPECS[lane][rank],
            mode,
        ],
        log="trainer.log",
    )


def initialize(lane):
    loc = folder(lane)
    key = loc / "peer-reader"
    if not key.exists():
        sp.run(
            [
                "ssh-keygen",
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                f"gemma31-read-only-{lane}",
                "-f",
                str(key),
            ],
            check=True,
        )


def tick(lane):
    loc = folder(lane)
    spec = selection(lane)
    rows = inventory(lane)
    result = dict(
        as_of=utc(),
        selected_profile=read(PROFILE / "profile.json"),
        order=SLOTS[lane][0],
        instances=rows,
        parent=spec,
        phase="awaiting allocation",
        scheduled_start=SLOTS[lane][1],
        scheduled_end=END,
        committed_updates=0,
    )
    now = time.time()
    contraction = datetime(2026, 12, 5, 11, tzinfo=timezone.utc).timestamp()
    if lane == "1b" and contraction - 900 <= now < contraction + 900:
        target = D / (
            "retention-before-0300.json"
            if now < contraction
            else "retention-after-0300.json"
        )
        if not target.exists() or now - target.stat().st_mtime >= 45:
            four = rows + inventory("small")
            save(
                target,
                {
                    "as_of": utc(),
                    "all_four_running_critical": all(
                        r["status"] == "running" and r["priority_level"] == "critical"
                        for r in four
                    ),
                    "instances": four,
                },
            )
    if now < SLOTS[lane][1] or any(row["status"] != "running" for row in rows):
        if now >= SLOTS[lane][1]:
            result["phase"] = (
                "partial allocation"
                if any(row["status"] == "running" for row in rows)
                else "awaiting allocation"
            )
            result["blocking_hosts"] = [
                row["id"] for row in rows if row["status"] != "running"
            ]
        save(loc / "progress.json", result)
        return
    if not (loc / "critical.json").exists() or any(
        row["priority_level"] != "critical" for row in rows
    ):
        protect(lane, rows)
    pair(lambda rank: bootstrap(lane, rank))
    states = pair(lambda rank: state(lane, rank))
    result.update(
        hosts=states,
        phase="preparation" if spec else "awaiting verified smaller parent",
    )
    if spec:
        for rank in (0, 1):
            if not (loc / f"selection-sent-{rank}.json").exists():
                put(
                    lane,
                    rank,
                    BASE + "/control/selection.json",
                    (loc / "selection.json").read_bytes(),
                )
                save(
                    loc / f"selection-sent-{rank}.json",
                    dict(utc=utc(), fingerprint=spec["fingerprint"]),
                )
        if states[0]["network"] and not (loc / "pull-0.json").exists():
            unit(
                lane,
                0,
                "parent",
                ["/bin/bash", BASE + "/control/node-parent.sh", "0"],
                log="parent.log",
            )
            save(loc / "pull-0.json", dict(utc=utc()))
        if (
            states[0]["received"]
            and states[0]["prepared"]
            and states[1]["network"]
            and not (loc / "pull-1.json").exists()
        ):
            host_key = (
                remote(lane, 0, "cat /etc/ssh/ssh_host_ed25519_key.pub")
                .decode()
                .split()
            )
            if len(host_key) < 2 or host_key[0] != "ssh-ed25519":
                raise ValueError("Missing peer host identity")
            put(
                lane,
                1,
                BASE + "/control/peer.known",
                (addr(lane, 0) + " " + " ".join(host_key[:2]) + "\n").encode(),
            )
            unit(
                lane,
                1,
                "parent",
                ["/bin/bash", BASE + "/control/node-parent.sh", "1", addr(lane, 0)],
                log="parent.log",
            )
            save(loc / "pull-1.json", dict(utc=utc()))
        for rank in (0, 1):
            if (
                states[rank]["received"]
                and states[rank]["prepared"]
                and not (loc / f"stage-{rank}.json").exists()
            ):
                unit(
                    lane,
                    rank,
                    "stage",
                    ["/bin/bash", BASE + "/control/node-stage.sh"],
                    log="stage.log",
                )
                save(loc / f"stage-{rank}.json", dict(utc=utc()))
        if all(h["stage"] for h in states):
            for rank, h in enumerate(states):
                assert h["verified_parent"]["fingerprint"] == spec["fingerprint"]
                assert len(h["workers"]["workers"]) == 5
            if not (loc / "started.json").exists():
                pair(lambda rank: launch(lane, rank))
                save(
                    loc / "started.json",
                    dict(
                        utc=utc(),
                        instances=SPECS[lane],
                        endpoint=spec["endpoint"],
                        parent=spec["fingerprint"],
                        profile=read(PROFILE / "profile.json"),
                        mode="start",
                        world=16,
                    ),
                )
            result["phase"] = "trainer"
            result["updates"] = states[0]["updates"]
            result["committed_updates"] = states[0]["cursor"]
            observed = [
                row
                for row in result["updates"]
                if row.get("policy_updates")
                and row.get("step_seconds_before_checkpoint")
            ]
            if observed:
                warm = observed[-3:]
                mean = sum(row["step_seconds_before_checkpoint"] for row in warm) / len(
                    warm
                )
                result["through_adam_seconds_per_update"] = mean
                result["projected_remaining_optimizer_seconds"] = (
                    max(0, 16 - observed[-1]["step"]) * mean
                )
                result["projection_excludes"] = [
                    "checkpoint writes",
                    "portable exports",
                    "both evaluations",
                ]
            if any(
                host["units"]["trainer"].get("ActiveState") == "failed"
                for host in states
            ):
                result["phase"] = "trainer failed"
    save(loc / "progress.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane", choices=SPECS)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    loc = folder(a.lane)
    with (loc / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize(a.lane)
        while time.time() < END:
            try:
                tick(a.lane)
            except Exception as exc:
                save(
                    loc / "last-controller-error.json",
                    {
                        "as_of": utc(),
                        "type": type(exc).__name__,
                        "error": str(exc)[:750],
                    },
                )
                print(utc(), a.lane, type(exc).__name__, str(exc)[:750], flush=True)
                if a.once:
                    raise
            if a.once:
                return
            until = SLOTS[a.lane][1] - time.time()
            time.sleep(45 if until > 90 else 12)


if __name__ == "__main__":
    main()
