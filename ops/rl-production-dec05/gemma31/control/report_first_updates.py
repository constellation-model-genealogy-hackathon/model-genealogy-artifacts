"""Deliver each of the first two completed 1B production phase timings to the campaign owner."""

import asyncio
import fcntl
import json
import os
import sys
import time

from fleet import D, END, save

sys.path.insert(
    0, str(D.parents[1] / "outputs/sft-mfu-dec04/gemma-opt/sf-goldfield/custody")
)
from stage_handoff import notify

PORTFOLIO = "01a241d7-576a-7ed0-9be0-b01f165e7bdf"
RL_OWNER = "01a23f14-abad-7540-b8f6-a308a6312258"


def report():
    loc = D / "1b"
    path = loc / "first-two-updates.json"
    sent = loc / "first-two-reported.json"
    delivered = json.loads(sent.read_bytes()) if sent.exists() else {}
    while time.time() < END:
        if path.exists():
            data = json.loads(path.read_bytes())
            for row in data["updates"]:
                step = row["step"]
                text = (
                    f"Gemma 31B 1B-parent RL on two Richmond 8-H100 hosts. Actual update {step}/16: "
                    f"{row['through_adam_wall_seconds']:.2f}s through Adam, "
                    f"{row['rollout_seconds']:.2f}s rollout, "
                    f"{row['packed_scoring_and_backward_seconds']:.2f}s packed scoring/backward, "
                    f"{row['adam_seconds']:.2f}s Adam; {row['generated_actions']:,} actions, "
                    f"{row['end_to_end_action_tokens_per_second']:.2f} actions/s. "
                    f"Actual mean of {len(data['updates'])} completed update(s) "
                    f"{data['mean_through_adam_seconds']:.2f}s vs smaller-dose 1,320.0s "
                    f"11:38pm or 1,237.5s midnight compute budget, reserving 30min for other work. "
                    f"Checkpoint/evaluations timed separately. {path}"
                )
                for receiver in (PORTFOLIO, RL_OWNER):
                    key = f"{step}/{receiver}"
                    if key not in delivered:
                        try:
                            asyncio.run(notify(receiver, text))
                        except Exception as e:
                            print(step, receiver, type(e).__name__, flush=True)
                            continue
                        delivered[key] = time.time()
                        save(sent, delivered)
            if len(data["updates"]) == 2 and all(
                f"{row['step']}/{r}" in delivered
                for row in data["updates"]
                for r in (PORTFOLIO, RL_OWNER)
            ):
                return
        time.sleep(15)


if __name__ == "__main__":
    os.umask(0o077)
    with (D / "1b/first-two-notify.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report()
