"""Notify the production owners when a paid lane launches, needs recovery, or retains a milestone."""

import asyncio
from datetime import datetime
import fcntl
import hashlib
import json
import os
import time

from fleet import D, END, save
from report_first_updates import PORTFOLIO, RL_OWNER, notify

RICHMOND_CUSTODIAN = "01a23e97-a57e-7da0-b518-a7d5b7555ff5"


def load(file):
    return json.loads(file.read_bytes()) if file.exists() else {}


def receiver_receipts(root, progress):
    parent = progress.get("parent") or {}
    for host in progress.get("hosts", []):
        proof = host.get("restored_parent") or {}
        if not proof:
            continue
        if (proof["fingerprint"], proof["sft_recipe"], proof["endpoint"]) != (
            parent["fingerprint"], parent["sft_execution_recipe"], parent["endpoint"]
        ):
            raise ValueError("Receiver fingerprint or execution recipe differs from the assigned parent")
        rank = host["rank"]
        path = root / f"receiver-parent-{rank}.json"
        if not path.exists():
            save(path, dict(utc=progress["as_of"], rank=rank, instance=progress["instances"][rank]["id"],
                            pointer_sha256=parent["pointer_sha256"], proof=proof))
        yield path.stem, (
            f"Gemma 31B {parent['endpoint']} passed full receiver verification on logical host {rank}. "
            f"Fingerprint {proof['fingerprint']}. Receipt {path}."
        )
    first = next((row for row in progress.get("updates", []) if row.get("step") == 1), None)
    if not first or not progress.get("hosts"):
        return
    writer = progress["hosts"][0]
    commit = next((row for row in writer["events"]
                   if row.get("event") == "checkpoint_committed" and row.get("step") == 1), None)
    if not commit or first["policy_updates"] != 1:
        return
    path = root / "first-optimizer-checkpoint.json"
    profile = progress["selected_profile"]
    if not path.exists():
        save(path, dict(utc=progress["as_of"], instances=progress["instances"], parent=parent["fingerprint"],
                        release=profile["release"], train_worker=profile["training_worker"],
                        eval_worker=profile["evaluation_worker"], update=first, checkpoint_commit=commit))
    yield path.stem, (
        f"Gemma 31B {parent['endpoint']} completed its first Adam update and synchronous native save. "
        f"{first['generated_actions']:,} sampled actions, {first['generation_seconds']:.2f}s rollout, "
        f"{first['backward_seconds']:.2f}s scoring/backward, {first['optimizer_seconds']:.2f}s Adam, "
        f"{first['step_seconds_before_checkpoint']:.2f}s before checkpoint. Receipt {path}."
    )


def events(lane, now):
    root = D / lane
    progress = load(root / "progress.json")
    if not progress or now >= progress["scheduled_end"]:
        return
    if lane in ("small", "gpt"):
        yield from receiver_receipts(root, progress)
    if lane == "gpt":
        for name in ("offline-parent-start-0", "offline-parent-verified-0"):
            path = root / (name + ".json")
            row = load(path)
            if not row:
                continue
            proof = row.get("proof")
            detail = (
                f"Full receiver hash {proof['hash_started_utc']} to {proof['hash_finished_utc']}"
                if proof else f"Copy started {row['utc']}, capped at {row['rate_limit_kib_s']} KiB/s"
            )
            yield name, (
                f"Gemma 31B {row['endpoint']} on Richmond receiver .4. {detail}. "
                f"Selected fingerprint {row['fingerprint']}. Receipt {path}."
            )
    started = load(root / "started.json")
    if started:
        yield (
            "launched-" + started["profile"]["release"][:8] if started["profile"].get("rollout_action_format") else "launched",
            (
                f"Gemma 31B {lane} trainer dispatched on both identified hosts. "
                f"Parent {started['parent']} ({started['endpoint']}); release {started['profile']['release']}. "
                f"Both received full-parent verified fingerprints and five checked workers per guest. "
                f"Receipt {root / 'started.json'}. Timing awaits synchronized Adam records."
            ),
        )
    seen_readbacks = set()
    for name in ("first-native-action", "first-episode-closed", "first-64-closed", "first-draw-worker-report"):
        path = root / (name + ".json")
        activity = load(path)
        if activity and activity["utc"] not in seen_readbacks:
            seen_readbacks.add(activity["utc"])
            counts = activity["training_counts"]
            stats = activity.get("first_draw_trainer_statistics")
            groups = (
                f"{stats['mixed_reward_groups']}/{stats['prompt_groups']} mixed-reward groups on draw 1"
                if stats else "draw 1 mixed-reward groups unreported"
            )
            yield (
                name + "-" + started["profile"]["release"][:8] if started and started["profile"].get("rollout_action_format") else name,
                f"Gemma 31B {lane} at {activity['utc']}. Since launch: "
                f"{counts.get('closes', 0)} native sessions closed, "
                f"{counts.get('step_responses', 0)} returned worker steps, "
                f"{counts.get('executed_nonterminal', 0)} executed nonterminal calls, "
                f"{counts.get('native_terminals', 0)} terminal rewards. "
                f"{groups}. Trainer reports {activity['completed_optimizer_updates']} optimizer updates. "
                f"Private scalar receipt {path}.",
            )
    for host in progress.get("hosts", []):
        for unit, value in host["units"].items():
            if value.get("ActiveState") == "failed":
                launch = started["utc"] if started else "prelaunch"
                key = f"failed-{launch}-{host['rank']}-{unit}-{value.get('ExecMainStatus')}"
                yield (
                    key,
                    (
                        f"Production intervention required on Gemma 31B {lane}, rank {host['rank']}. "
                        f"The {unit} unit failed, status {value.get('ExecMainStatus')}. "
                        f"Last native cursor {progress['committed_updates']}, full status {root / 'progress.json'}. "
                        "Keep the original guest, state and transfer intact for diagnosis."
                    ),
                )
    recent = load(root / "last-controller-error.json")
    if recent:
        last = datetime.fromisoformat(recent["as_of"]).timestamp()
        asof = datetime.fromisoformat(progress["as_of"]).timestamp()
        if now - last < 65 and last - asof > 210:
            key = (
                "repeated-controller-"
                + hashlib.sha256(recent["error"].encode()).hexdigest()[:16]
            )
            yield (
                key,
                (
                    f"Gemma 31B {lane} controller has not refreshed progress for {now - asof:.0f}s. "
                    f"Latest error {recent['type']}; inspect {root / 'last-controller-error.json'}."
                ),
            )
    for step in (8, 16):
        if (root / f"native-{step}.json").exists() and (
            root / f"portable-{step}.json"
        ).exists():
            yield (
                f"native-portable-{step}",
                (
                    f"Gemma 31B {lane} update {step} has verified native shards on both "
                    f"guests and a verified portable export. See {root}/native-{step}.json "
                    f"and portable-{step}.json. Off-fleet readbacks reported separately."
                ),
            )
        if (root / f"private-native-{step}.json").exists() and (
            root / f"published-{step}.json"
        ).exists():
            yield (
                f"custody-{step}",
                (
                    f"Gemma 31B {lane} update {step} complete off-fleet custody. "
                    f"See {root}/private-native-{step}.json and published-{step}.json."
                ),
            )


def run():
    path = D / "reported-production-events.json"
    sent = load(path)
    while time.time() < END:
        for lane in ("1b", "small", "gpt"):
            try:
                for event, message in events(lane, time.time()):
                    recipients = (PORTFOLIO, RL_OWNER)
                    if (lane == "gpt" and event.startswith("offline-parent-")) or (
                        lane in ("small", "gpt") and event.startswith(("launched", "receiver-parent-"))
                    ):
                        recipients += (RICHMOND_CUSTODIAN,)
                    for rid in recipients:
                        key = f"{lane}/{event}/{rid}"
                        if key not in sent:
                            asyncio.run(notify(rid, message))
                            sent[key] = time.time()
                            save(path, sent)
            except Exception as e:
                print(lane, type(e).__name__, flush=True)
        time.sleep(15)


if __name__ == "__main__":
    os.umask(0o077)
    with (D / "production-events.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
