"""Capture the requested two physical updates and compare measured wall time to the sheet."""

import json
import math

from fleet import save


def write_first_updates(directory, progress):
    first = []
    completed = sorted(
        (r for r in progress["updates"] if r.get("policy_updates") == 1),
        key=lambda row: row["step"],
    )
    for row in completed[:2]:
        index = row["step"]
        rollout, score, adam, total = [
            row[k]
            for k in (
                "generation_seconds",
                "backward_seconds",
                "optimizer_seconds",
                "step_seconds_before_checkpoint",
            )
        ]
        if not all(math.isfinite(t) and t > 0 for t in (rollout, score, adam, total)):
            raise ValueError(f"Incomplete synchronized phase metrics at update {index}")
        counts = row.get("sources", {}).get("rl", {})
        if counts and (counts["episodes"] != 256 or counts["prompt_groups"] != 32):
            raise ValueError("Unexpected production GRPO draw size")
        actions = counts.get("generated_tokens", row["generated_actions"])
        first.append(
            dict(
                step=index,
                rollout_seconds=rollout,
                packed_scoring_and_backward_seconds=score,
                adam_seconds=adam,
                through_adam_wall_seconds=total,
                other_wall_seconds=total - rollout - score - adam,
                generated_actions=actions,
                end_to_end_action_tokens_per_second=actions / total,
                transcript_tokens_in_scoring=row["update_tokens"],
                loss=row["loss"],
                grad_norm=row["grad_norm"],
            )
        )
    if first:
        file = directory / "first-two-updates.json"
        receipt = dict(
            parent=progress["parent"]["fingerprint"],
            instances=progress["instances"],
            trainer_commit=progress["selected_profile"]["commit"],
            observed_utc=progress["as_of"],
            updates=first,
            mean_through_adam_seconds=sum(x["through_adam_wall_seconds"] for x in first)
            / len(first),
            budget_seconds_per_update={
                "23:38 PST": (6 * 3600 + 22 * 60 - 1800) / 16,
                "00:00 PST": (6 * 3600 - 1800) / 16,
            },
            overhead_reserved_seconds=1800,
            context="measured 1B parent on 2 x 8 H100",
        )
        # Keep the receipt of the actual observation immutable once both rows are present.
        if not file.exists() or len(json.loads(file.read_bytes())["updates"]) < len(
            first
        ):
            save(file, receipt)
