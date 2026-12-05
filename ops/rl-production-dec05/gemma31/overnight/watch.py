"""Observe existing paid 31B groups, release genuinely idle hosts, and report at reservation expiry."""

import asyncio
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import time

from controller import D, END, SPECS, folder, inventory, pair, read, remote, save, utc
from runway import refresh as refresh_runway
from report_events import PORTFOLIO, RICHMOND_CUSTODIAN, RL_OWNER, notify

o = D / "overnight"
dispatcher = "01a241da-6342-7853-8839-603c2fdbae7e"
goldfield = "01a24007-1ef2-7e01-a70f-261d9bbf080d"


def maybe(p):
    return read(p) if p.exists() else {}


def send(key, text, recipients):
    for dest in recipients:
        ticket = o / "sent" / (key + "-" + dest + ".json")
        if not ticket.exists():
            try:
                asyncio.run(notify(dest, text))
            except Exception as exc:
                save(
                    o / "delivery-errors" / ticket.name,
                    dict(utc=utc(), error=str(exc)[:500]),
                )
                continue
            save(ticket, dict(utc=utc(), message=text))


def assets(lane):
    base = folder(lane)
    out = {}
    for n in (8, 16):
        native = maybe(base / f"native-{n}.json")
        pin = maybe(base / f"native-pinned-{n}.json")
        local = base / "custody" / str(n)
        controls = maybe(local / "private-controls.json")
        portable = maybe(base / f"portable-{n}.json")
        remote_native = maybe(base / f"private-native-{n}.json")
        pub = maybe(base / f"published-{n}.json")
        expected = read(base / "selection.json")["endpoint"]
        if native:
            h = native["hosts"]
            assert len(h) == 2 and len({row["tag"] for row in h}) == 1
            assert all(
                row["rank"] == i
                and row["native_files"] == 24
                and row["all_bytes_rehashed"]
                and row["step"] == n
                and row["endpoint"] == expected
                for i, row in enumerate(h)
            )
        if portable:
            assert (
                portable["rank"] == 0
                and portable["step"] == n
                and portable["endpoint"] == expected
                and native
                and portable["tag"] == native["hosts"][0]["tag"]
            )
        if pub:
            assert (
                portable
                and pub["fingerprint"] in portable["portable"].values()
                and pub["endpoint"] == expected
            )
        if remote_native:
            assert (
                (native or pin)
                and remote_native["tag"] == (native or pin)["hosts"][0]["tag"]
                and sum(map(len, remote_native["host_files"])) == 48
            )
        out[str(n)] = dict(
            native_tag=native["hosts"][0]["tag"] if native else None,
            native_files=48 if native else 0,
            native_files_pinned=48 if pin or native else 0,
            private_control_pointer_sha256=controls.get("pointer_sha256"),
            private_owner_sha256=controls.get("owner_sha256", []),
            private_files_linked=[
                len(list((local / f"linked-objects-{i}").glob("*.json")))
                for i in (0, 1)
            ],
            private_files_read_back=[
                len(list((local / f"objects-{i}").glob("*.json"))) for i in (0, 1)
            ],
            portable=next(iter(portable["portable"].values())) if portable else None,
            private_native=remote_native.get("prefix"),
            public_commit=pub.get("revision"),
            local_proofs=[
                str(p)
                for p in (
                    base / f"native-pinned-{n}.json",
                    local / "private-controls.json",
                    local / "private-linked.json",
                    local / "private-portable-control.json",
                    base / f"native-{n}.json",
                    base / f"portable-{n}.json",
                    base / f"private-native-{n}.json",
                    base / f"published-{n}.json",
                )
                if p.exists()
            ],
        )
        if lane == "gpt" and n == 16:
            verified_pointer = local / "evaluation-pointers/latest-verified.json"
            if verified_pointer.exists():
                phase = read(verified_pointer)
                if (
                    phase["original_pointer_sha256"] != controls["pointer_sha256"]
                    or phase["tag"] != controls["tag"]
                    or phase["owner_sha256"] != controls["owner_sha256"]
                ):
                    raise ValueError("Evaluation readback and native controls disagree")
                out[str(n)]["verified_evaluation_pointer"] = phase
                out[str(n)]["local_proofs"].append(str(verified_pointer))
    return out


def audit(lane, stage, mode):
    body = (o / "release_readback.py").read_bytes()
    recipe = stage["endpoint"]
    options = [
        mode,
        recipe,
        stage["profile"]["release"],
        "skip"
        if stage["profile"].get("heldout_evaluations") == "skipped_by_user"
        else "evaluate",
    ]
    return pair(
        lambda rank: json.loads(
            remote(
                lane,
                rank,
                shlex.join(["python3", "-", str(rank), *options, SPECS[lane][rank]]),
                input=body,
                timeout=75,
            )
        )
    )


def recovery_scope(state, step_one):
    if (
        step_one["endpoint"] != state["endpoint"]
        or step_one["instances"] != state["instances"]
    ):
        raise ValueError("The step-one custody receipt belongs to a different run")
    assets_by_step = state["milestones"]
    verified = max(
        (
            int(step)
            for step, asset in assets_by_step.items()
            if asset["private_native"]
        ),
        default=0,
    )
    linked = max(
        (
            int(step)
            for step, asset in assets_by_step.items()
            if asset["private_control_pointer_sha256"]
            and len(asset["private_owner_sha256"]) == 2
            and asset["private_files_linked"] == [24, 24]
        ),
        default=0,
    )
    return dict(
        last_observed_on_host_native_update=state["recoverable_update"],
        highest_private_native_update_with_all_shards_linked=linked,
        highest_private_native_update_fully_read_back=verified,
        step_one_on_host_evidence_utc=step_one["checked_on_hosts_utc"],
        step_one_tag=step_one["tag"],
        step_one_pointer_sha256=step_one["active_pointer_sha256"],
        step_one_private_control_receipt=str(o / "small/native-1-custody-scope.json"),
        step_one_off_fleet_shards_verified=step_one["off_fleet_step1_shards_verified"],
        step_one_post_cutoff_storage_grant=step_one["post_cutoff_step1_storage_grant"],
        fresh_start_if_no_verified_native_survives=step_one["sft_fresh_start"],
    )


def poll(lane):
    loc = folder(lane)
    p = maybe(loc / "progress.json")
    s = maybe(loc / "started.json")
    if not p or not s:
        return
    v = assets(lane)
    hist = sorted(loc.glob("attempt-before*/progress.json"))
    failed = [
        dict(
            proof=str(f),
            through_adam=z.get("completed_optimizer_updates"),
            latest_saved=z.get("durable_checkpoint_step"),
        )
        for f in hist
        if (z := read(f))
    ]
    out = dict(
        utc=utc(),
        evidence_utc=p["as_of"],
        lane=lane,
        endpoint=s["endpoint"],
        phase=p["phase"],
        instances=SPECS[lane],
        physical=p["instances"],
        completed_updates=p.get("completed_optimizer_updates"),
        recoverable_update=p.get("durable_checkpoint_step"),
        attempt=s["utc"],
        failed_attempts=failed,
        milestones=v,
        cutoff=p["scheduled_end"],
    )
    if lane == "small":
        step_one = maybe(o / lane / "native-1-custody-scope.json")
        if step_one:
            out["recovery_after_lease"] = recovery_scope(out, step_one)
    for path, key in (
        (o / lane / "idle.json", "verified_idle_since"),
        (o / lane / "released.json", "released_at"),
    ):
        if path.exists():
            out[key] = read(path)["utc"]
    save(o / lane / "latest.json", out)
    for step, asset in v.items():
        controls = asset["private_control_pointer_sha256"]
        verified = asset["private_native"]
        prefix = f"31B {lane} native {step}/16"
        proof = loc / "custody" / step
        if controls and asset["native_files_pinned"] == 48:
            send(
                f"{lane}-{step}-private-controls-{controls}",
                f"{prefix} pinned 24 shards on each host. Both owner markers and the original "
                f"resume pointer passed private storage readback. Pointer {controls}. {proof / 'private-controls.json'}",
                (PORTFOLIO, RL_OWNER) if lane == "1b" and step == "8" else (PORTFOLIO,),
            )
        if (
            asset["private_files_linked"] == [24, 24]
            and not verified
            and (proof / "private-linked.json").exists()
        ):
            send(
                f"{lane}-{step}-all-linked-{controls}",
                f"{prefix} has all 48 private payloads linked. Full SHA readback is in progress. "
                f"{proof / 'private-linked.json'}",
                (PORTFOLIO,),
            )
        pending_file = loc / f"archive-{step}-pending.json"
        if pending_file.exists() and not verified:
            pending = read(pending_file)
            send(
                f"{lane}-{step}-private-archive-attention-{pending['exception']}",
                f"{prefix} private archive needs attention. Latest attempt {pending['time']}, "
                f"error {pending['exception']}, linked {asset['private_files_linked']}, "
                f"read back {asset['private_files_read_back']}. {pending_file}",
                (PORTFOLIO, RL_OWNER),
            )
        if verified:
            send(
                f"{lane}-{step}-private-verified-{controls}",
                f"{prefix} has independently verified SHA-256 and length for all 48 private "
                f"objects and the restore manifest. {loc / ('private-native-' + step + '.json')}",
                (PORTFOLIO,),
            )
        if (phase := asset.get("verified_evaluation_pointer")) is not None:
            send(
                f"{lane}-{step}-eval-pointer-{phase['pointer_sha256']}",
                f"400M step16 {phase['phase']} pointer {phase['pointer_sha256']} and both native owners "
                f"passed private byte readback. Completed evaluations: {', '.join(phase['evaluations'])}. "
                f"Use {phase['key']} with the original same-tag 48 shards. "
                f"Receipt {proof / 'evaluation-pointers/latest-verified.json'}.",
                (PORTFOLIO,),
            )
    if "released_at" in out:
        return
    states = p.get("hosts", [])
    if len(states) != 2 or (states[0].get("pointer") or {}).get("stage") != 1:
        return
    if not all(
        h["units"]["trainer"].get("SubState") in ("dead", "exited")
        and h["units"]["trainer"].get("ExecMainStatus") == "0"
        for h in states
    ):
        return
    if not (o / lane / "idle.json").exists():
        hardware = audit(lane, s, "observe")
        save(
            o / lane / "idle.json",
            dict(utc=utc(), instances=SPECS[lane], hosts=hardware),
        )
    if not all(row["native_files"] == 48 and row["portable"] for row in v.values()):
        return
    live = inventory(lane)
    assert [r["id"] for r in live] == SPECS[lane] and all(
        r["status"] == "running" for r in live
    )
    till = min(
        [
            END,
            p["scheduled_end"],
            *(
                datetime.fromisoformat(
                    r["expected_shutdown_at"].replace("Z", "+00:00")
                ).timestamp()
                for r in live
                if r.get("expected_shutdown_at")
            ),
        ]
    )
    if till <= time.time():
        return
    proof = audit(lane, s, "handoff")
    assert (
        v["8"]["portable"] == proof[0]["midpoint"]
        and v["16"]["portable"] == proof[0]["export"]
        and v["16"]["native_tag"] == proof[0]["tag"]
    )
    assert len({uid for h in proof for uid in h["uuid"]}) == 16
    now = time.time()
    release = dict(
        utc=utc(),
        lane=lane,
        endpoint=s["endpoint"],
        parent_fingerprint=s["parent"],
        terminal_fingerprint=v["16"]["portable"],
        lane_receipt=str(o / lane / "released.json"),
        instances=SPECS[lane],
        host_ips=[r["private_ip"] for r in live],
        cutoff_utc=datetime.fromtimestamp(till, timezone.utc).isoformat(),
        verified_contiguous_seconds=max(0, till - now),
        idle_since=read(o / lane / "idle.json")["utc"],
        hosts=proof,
        milestones=v,
        scope="Released for successor training within the paid reservation. Retained 31B files and archive services stay on their hosts.",
    )
    save(o / lane / "released.json", release)


def announce():
    releases = sorted(
        (read(path)["utc"], lane, path)
        for lane in SPECS
        if (path := o / lane / "released.json").is_file()
    )
    if not releases:
        return
    first = o / "muse-ergo-pair-release.json"
    try:
        os.link(releases[0][2], first)
    except FileExistsError:
        pass
    chosen = read(first)
    if first.read_bytes() != (o / chosen["lane"] / "released.json").read_bytes():
        raise ValueError("First release differs from its original lane receipt")
    for _, lane, path in releases:
        r = read(path)
        if r:
            role = (
                "First eligible pair offered to Muse Ergo"
                if lane == chosen["lane"]
                else "Additional pair now available to the coordinator"
            )
            send(
                "release-" + lane,
                f"{role}. 31B {lane} completed. Hosts {', '.join(r['instances'])} ({', '.join(r['host_ips'])}). At {r['utc']} there were {r['verified_contiguous_seconds'] / 60:.1f} prepaid minutes to {r['cutoff_utc']}. Both trainers exited zero, 16 GPU UUIDs idle, owned ports clear, native and portable 8/16 retained. Terminal fingerprint {r['terminal_fingerprint']}. Lane receipt {path}. First-pair receipt {first}. The 12B dispatcher owns source retirement and the successor election.",
                (PORTFOLIO, RICHMOND_CUSTODIAN, dispatcher, goldfield),
            )


def cutoff(label):
    rows = {lane: maybe(o / lane / "latest.json") for lane in SPECS}
    save(o / (label + ".json"), dict(utc=utc(), lanes=rows, cutoff=END))
    compact = []
    for k, s in rows.items():
        if not s:
            continue
        compact.append(
            f"{k} {s['completed_updates']} Adam/latest native {s['recoverable_update']}; "
            + ", ".join(
                f"{n} local {int(bool(v['native_files']))}/{int(bool(v['portable']))} off-site {int(bool(v['private_native']))}/{int(bool(v['public_commit']))}"
                for n, v in s["milestones"].items()
            )
            + (
                "; released " + s["released_at"]
                if s.get("released_at")
                else "; no release proven"
            )
        )
        if (scope := s.get("recovery_after_lease")) is not None:
            compact.append(
                f"200M last on-host native {scope['last_observed_on_host_native_update']}; "
                f"highest complete private links {scope['highest_private_native_update_with_all_shards_linked']}, "
                f"highest independently read-back private native {scope['highest_private_native_update_fully_read_back']}. "
                "Step 1 has organizer controls and no confirmed post-cutoff shard storage. "
                f"Fresh-start 200M SFT fallback {scope['fresh_start_if_no_verified_native_survives']['fingerprint']} restores zero RL updates."
            )
        if phase := s["milestones"]["16"].get("verified_evaluation_pointer"):
            compact.append(
                f"400M private step16 evaluation pointer {phase['pointer_sha256']} ({phase['phase']})"
            )
    send(
        "cutoff-" + label,
        "Richmond 31B "
        + label
        + " report. "
        + " | ".join(compact)
        + f". Order cutoff 06:00 PST. Physical IDs, failed-attempt history, latest recoverable steps, idle timestamps and exact proofs: {o / (label + '.json')}",
        (PORTFOLIO, RICHMOND_CUSTODIAN, dispatcher),
    )


def verify_contraction():
    receipt = o / "contraction-0300.json"
    if (
        receipt.is_file()
        or time.time() < datetime(2026, 12, 5, 11, tzinfo=timezone.utc).timestamp()
    ):
        return
    actual = {lane: inventory(lane) for lane in SPECS}
    healthy = all(
        row["status"] == "running" and row["priority_level"] == "critical"
        for pair_rows in actual.values()
        for row in pair_rows
    )
    save(receipt, dict(utc=utc(), all_six_running_critical=healthy, lanes=actual))
    send(
        "contraction",
        f"03:00 PST Richmond inventory readback. All six assigned 31B "
        f"hosts running and critical: {healthy}. Exact IDs, IPs, priorities, provider "
        f"states and shutdown forecasts: {receipt}.",
        (PORTFOLIO, RICHMOND_CUSTODIAN, dispatcher),
    )


def main():
    os.umask(0o077)
    o.mkdir(exist_ok=True)
    with (o / "observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            now = time.time()
            for lane in SPECS:
                try:
                    poll(lane)
                except Exception as e:
                    save(
                        o / lane / "observer-error.json",
                        dict(utc=utc(), error=str(e)[-600:]),
                    )
            announce()
            try:
                refresh_runway()
            except Exception as exc:
                save(o / "runway-error.json", dict(utc=utc(), error=str(exc)[:400]))
            try:
                verify_contraction()
            except Exception as e:
                save(
                    o / "contraction-read-error.json",
                    dict(utc=utc(), error=str(e)[:400]),
                )
            if now >= END - 35 and not (o / "closing-snapshot.json").exists():
                cutoff("closing-snapshot")
            if now >= END:
                cutoff("06h-final")
                break
            time.sleep(min(15, max(1, END - time.time())))


if __name__ == "__main__":
    main()
