"""Run the two filled Richmond pairs and the separately released GPT pair."""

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
from lower_parents import selection_for
import reused_pair
from update_timing import write_first_updates

R = D.parents[1]
BASE = "/srv/gemma31-rl"
PROFILE = D / "candidate-turn-close-106"
SPECS = {
    "1b": ["inst_W1AlDz70MprK5LdoiJKFB", "inst_HVexujAOf4hC8wRimSeLm"],
    "small": ["inst_LVQhUBQa1jakPaohoGIHR", "inst_Qtz6GfwYHVEvFkNMORblc"],
    "gpt": [host[0] for host in reused_pair.HOSTS],
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def folder(lane):
    return D / lane


def production_profile(lane):
    bookmark = folder(lane) / "bookmark-worker-selected.json"
    if bookmark.exists():
        if lane != "small":
            raise ValueError("Bookmark worker recovery belongs to the 200M lane")
        profile = D / "candidate-bookmark-skip"
        selected, expected = read(bookmark), read(profile / "profile.json")
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if selected[field] != expected[field]:
                raise ValueError(f"Bookmark worker binding differs at {field}")
        return profile
    ingredient = folder(lane) / "ingredient-worker-selected.json"
    if ingredient.exists():
        if lane != "gpt":
            raise ValueError("Ingredient recovery belongs to the 400M parent")
        profile = D / "candidate-null-ingredients"
        selected, expected = read(ingredient), read(profile / "profile.json")
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if selected[field] != expected[field]:
                raise ValueError(f"Ingredient worker binding differs at {field}")
        return profile
    bulk = folder(lane) / "bulk-worker-selected.json"
    if bulk.exists():
        if lane != "small":
            raise ValueError("Bulk reservation recovery is bound to the 200M lane")
        profile = D / "candidate-bulk-skip"
        selected, expected = read(bulk), read(profile / "profile.json")
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if selected[field] != expected[field]:
                raise ValueError(f"Bulk reservation worker binding differs at {field}")
        return profile
    repair = folder(lane) / "worker-recovery-selected.json"
    if repair.exists():
        selected = read(repair)
        profile = D / {"1b": "candidate-nutrition-cart", "small": "candidate-medical-skip", "gpt": "candidate-cart"}[lane]
        expected = read(profile / "profile.json")
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if selected[field] != expected[field]:
                raise ValueError(f"Worker repair binding differs at {field}")
        return profile
    nutrition = folder(lane) / "nutrition-worker-selected.json"
    if nutrition.exists():
        profile = D / ("candidate-nutrition-skip" if lane == "small" else "candidate-nutrition")
        selected, expected = read(nutrition), read(profile / "profile.json")
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if selected[field] != expected[field]:
                raise ValueError(f"Nutrition worker binding differs at {field}")
        return profile
    future = folder(lane) / "skip-heldout-selected.json"
    if future.exists():
        profile = D / "candidate-skip-heldout"
        expected = read(profile / "profile.json")
        marker = read(future)
        for field in ("release", "archive_sha256", "evaluation_policy_sha256", "heldout_evaluations"):
            if marker[field] != expected[field]:
                raise ValueError(f"Selected future evaluation policy differs at {field}")
        return profile
    cumulative = folder(lane) / "cumulative-worker-selected.json"
    if cumulative.exists():
        profile = D / "candidate-cumulative-worker"
        expected = read(profile / "profile.json")
        selected = read(cumulative)
        for field in ("release", "archive_sha256", "training_worker", "evaluation_worker"):
            if expected[field] != selected[field]:
                raise ValueError(f"Selected cumulative worker differs at {field}")
        return profile
    recovery = folder(lane) / "tp-recovery-selected.json"
    if recovery.exists():
        profile = D / "candidate-tp-recovery"
        if read(recovery)["release"] != read(profile / "profile.json")["release"]:
            raise ValueError("Selected TP recovery runtime identity mismatch")
        return profile
    marker = folder(lane) / "native-tool-turn-selected.json"
    if not marker.exists():
        return PROFILE
    profile = D / "candidate-native-tool-turn-incident"
    if read(marker)["release"] != read(profile / "profile.json")["release"]:
        raise ValueError("Selected native tool-turn profile identity mismatch")
    return profile


def addr(lane, rank):
    if lane == "gpt":
        return reused_pair.HOSTS[rank][2]
    return f"10.78.40.{SLOTS[lane][2] + rank}"


def pair(fn):
    with ThreadPoolExecutor(2) as e:
        return list(e.map(fn, (0, 1)))


def selection(lane):
    dest = folder(lane) / "selection.json"
    if lane == "1b" and dest.exists():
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
        receipt = selection_for(lane, read(production_profile(lane) / "profile/bindings.json"))
        if not receipt:
            return None
        if dest.exists():
            prior = read(dest)
            if any(
                prior.get(k) != receipt[k]
                for k in (
                    "endpoint",
                    "fingerprint",
                    "pointer_sha256",
                    "sft_execution_recipe",
                )
            ):
                raise ValueError(
                    "Saved lane selection disagrees with the terminal election"
                )
            return prior
    save(dest, receipt)
    return receipt


def inventory(lane):
    result = []
    for rank, id_ in enumerate(SPECS[lane]):
        row = sf("instances", "get", id_)
        name = (
            reused_pair.HOSTS[rank][1]
            if lane == "gpt"
            else f"gemma31-rl-dec05-{lane}-{rank}"
        )
        if (
            row["id"],
            row["name"],
            row["pool"]["id"],
            row["private_ip"],
            row["infiniband_partition"],
        ) != (id_, name, POOL, addr(lane, rank), IB):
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
    if lane == "gpt":
        raise ValueError(
            "Retention of the inherited pair belongs to the portfolio owner"
        )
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


def install_profile(lane, rank):
    profile = production_profile(lane)
    artifact = (profile / "profile.tgz").read_bytes()
    digest = read(profile / "profile.json")["archive_sha256"]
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


def bootstrap(lane, rank):
    local = folder(lane)
    marker = local / f"bootstrap-{rank}.json"
    if marker.exists():
        old = read(marker)
        target = read(production_profile(lane) / "profile.json")
        if old["profile"] != target["archive_sha256"]:
            if (
                old["profile"] != target["prior_archive_sha256"]
                or (local / "started.json").exists()
                or (local / f"stage-{rank}.json").exists()
            ):
                raise ValueError(
                    "The selected trainer can only change on a fresh, unstaged run"
                )
            remote(
                lane,
                rank,
                "test ! -f "
                + BASE
                + "/logs/stage.ready && ! systemctl is-active --quiet gemma31-rl-trainer",
            )
            install_profile(lane, rank)
            for name in ("node-stage.sh", "check_staged_template.py"):
                put(
                    lane,
                    rank,
                    BASE + "/control/" + name,
                    (D / "control" / name).read_bytes(),
                )
            save(
                marker,
                dict(
                    utc=utc(),
                    instance=SPECS[lane][rank],
                    profile=target["archive_sha256"],
                    prior_profile=old["profile"],
                ),
            )
        return
    if lane == "gpt":
        # Validate idle GPUs and free native worker ports after the donor signs the handoff.
        remote(
            lane,
            rank,
            "set -eu; pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); "
            'test -z "$pids"; listeners=$(ss -H -lnt | awk '
            + shlex.quote("$4 ~ /:(18869|18870|18871|18872|18873|29513)$/ {print $4}")
            + '); test -z "$listeners"',
        )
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
        "check_staged_template.py",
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
    install_profile(lane, rank)
    digest = read(production_profile(lane) / "profile.json")["archive_sha256"]
    unit(
        lane,
        rank,
        "prepare",
        [
            "/bin/bash",
            BASE + "/control/node-prepare.sh",
            addr(lane, rank),
            str(rank),
            addr(lane, 1),
            lane,
        ],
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
        selected_profile=read(production_profile(lane) / "profile.json"),
        order=SLOTS[lane][0] if lane != "gpt" else reused_pair.EXTENSION_ORDER,
        instances=rows,
        parent=spec,
        phase="awaiting allocation",
        scheduled_start=SLOTS[lane][1] if lane != "gpt" else None,
        scheduled_end=reused_pair.guest_cutoff() if lane == "gpt" else END,
        committed_updates=0,
        completed_optimizer_updates=0,
        durable_checkpoint_step=0,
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
    start = SLOTS[lane][1] if lane != "gpt" else 0
    if lane == "gpt":
        if contraction - 900 <= now < contraction + 900:
            path = loc / ("retention-before-0300.json" if now < contraction else "retention-after-0300.json")
            save(path, dict(as_of=utc(), order=reused_pair.EXTENSION_ORDER, cutoff=reused_pair.guest_cutoff(), instances=rows))
        handoff = reused_pair.release()
        if not handoff or now >= result["scheduled_end"]:
            result["phase"] = (
                "awaiting verified GPT20 handoff"
                if not handoff
                else "outside assigned availability"
            )
            save(loc / "progress.json", result)
            return
        result["handoff"] = handoff
    if now < start or any(row["status"] != "running" for row in rows):
        if now >= start:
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
    if lane != "gpt" and (
        not (loc / "critical.json").exists()
        or any(row["priority_level"] != "critical" for row in rows)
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
                [
                    "/bin/bash",
                    BASE + "/control/node-parent.sh",
                    "0",
                    addr(lane, 0),
                    lane,
                ],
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
        template_audit = D / "handoff/parent-template/31b-1b.json"
        if template_audit.exists():
            audit = read(template_audit)
            if audit["runtime_commit"] == result["selected_profile"]["commit"] and any(
                row["status"] == "error" for row in audit["observation_splice"]
            ):
                result["phase"] = "staging; trainer awaits verified observation splice"
                result["blocking_observation_audit"] = str(template_audit)
                save(loc / "progress.json", result)
                return
        for rank in (0, 1):
            if (
                states[rank]["restored_parent"]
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
        if all(
            h["stage"]
            and h["units"]["stage"].get("ActiveState") == "active"
            and h["units"]["stage"].get("SubState") == "exited"
            and h["units"]["stage"].get("ExecMainStatus") == "0"
            for h in states
        ):
            if not (loc / "started.json").exists() and (loc / "hold-first-launch.json").exists():
                result["phase"] = "staged; awaiting selected first-launch profile"
                save(loc / "progress.json", result)
                return
            for rank, h in enumerate(states):
                assert h["verified_parent"]["fingerprint"] == spec["fingerprint"]
                assert len(h["workers"]["workers"]) == 5
                template = h["verified_template"]
                if (template["parent"], template["release"]) != (
                    spec["fingerprint"],
                    result["selected_profile"]["release"],
                ):
                    raise ValueError(
                        "Trained-parent template attestation disagrees with selected runtime"
                    )
            if not (loc / "started.json").exists():
                transition = loc / "native-tool-turn-resume.json"
                mode = "resume" if transition.exists() else "start"
                if mode == "resume":
                    expected = read(transition)
                    if (
                        expected["candidate_release"] != result["selected_profile"]["release"]
                        or states[0]["pointer"]["tag"] != expected["source_tag"]
                        or states[0]["cursor"] != expected["step"]
                    ):
                        raise ValueError("Native protocol resume differs from the selected checkpoint")
                pair(lambda rank: launch(lane, rank, mode=mode))
                save(
                    loc / "started.json",
                    dict(
                        utc=utc(),
                        instances=SPECS[lane],
                        endpoint=spec["endpoint"],
                        parent=spec["fingerprint"],
                        profile=read(production_profile(lane) / "profile.json"),
                        mode=mode,
                        world=16,
                    ),
                )
            result["phase"] = "trainer"
            result["updates"] = sorted(states[0]["updates"], key=lambda row: row["step"])
            result["committed_updates"] = states[0]["cursor"]
            result["durable_checkpoint_step"] = states[0]["cursor"]
            observed = [
                row
                for row in result["updates"]
                if row.get("policy_updates")
                and row.get("step_seconds_before_checkpoint")
            ]
            result["completed_optimizer_updates"] = sum(
                row["policy_updates"] for row in observed
            )
            if observed:
                if lane == "1b":
                    write_first_updates(loc, result)
                warm = observed[-3:]
                mean = sum(row["step_seconds_before_checkpoint"] for row in warm) / len(
                    warm
                )
                result["through_adam_seconds_per_update"] = mean
                result["projected_remaining_optimizer_seconds"] = (
                    max(0, 16 - result["completed_optimizer_updates"]) * mean
                )
                result["projected_optimizer_seconds_from_durable_checkpoint"] = (
                    max(0, 16 - result["durable_checkpoint_step"]) * mean
                )
                result["projection_excludes"] = [
                    "checkpoint writes",
                    "portable exports",
                    *([] if result["selected_profile"].get("heldout_evaluations") == "skipped_by_user" else ["both evaluations"]),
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
            if a.lane == "gpt":
                time.sleep(
                    12 if (reused_pair.HANDOFF / "released.json").is_file() else 45
                )
            else:
                until = SLOTS[a.lane][1] - time.time()
                time.sleep(45 if until > 90 else 12)


if __name__ == "__main__":
    main()
