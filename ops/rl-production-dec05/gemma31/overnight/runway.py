"""Project remaining optimizer time from signed draws for each current attempt."""

from datetime import datetime, timedelta, timezone
from statistics import fmean

from controller import D, END, SPECS, read, save, utc


def observed_draws(progress):
    return {
        str(row["step"]): row["step_seconds_before_checkpoint"]
        for row in progress.get("updates", [])
        if row.get("stage") == "envscaler"
        and row.get("policy_updates") == 1
        and row["step_seconds_before_checkpoint"] > 0
    }


def lane_estimate(lane, previous, now):
    root = D / lane
    progress = read(root / "progress.json")
    started = root / "started.json"
    attempt = read(started)["utc"] if started.exists() else None
    incident = next(
        (p.name for p in sorted((D / "overnight/worker-errors").glob(f"{lane}-*.json"))
         if attempt and read(p).get("attempt") == attempt),
        None,
    )
    prior = [read(p) for p in root.glob("attempt-before*/progress.json")]
    timings = {}
    for record in sorted(prior, key=lambda r: r["as_of"]):
        timings.update(observed_draws(record))
    current = bool(attempt and progress["as_of"] >= attempt)
    if current:
        timings.update(observed_draws(progress))
    through = progress["completed_optimizer_updates"] if current else None
    durable = progress["durable_checkpoint_step"] if current else None
    key = [attempt, through, durable, incident, progress["phase"]]
    if previous.get("observation_key") == key and "timing_anchor_utc" in previous:
        return previous
    anchor = now
    for path in (D / "overnight").glob("*/reearned-*.json"):
        event = read(path)
        if through == event.get("optimizer", {}).get("step") and event.get("attempt") == attempt:
            anchor = datetime.fromisoformat(event["utc"])
            break
    if current and through == durable and durable in (1, 8):
        for path in (D / "overnight").glob("*/running.json"):
            event = read(path)
            if event.get("dispatch") == attempt:
                anchor = datetime.fromisoformat(event["utc"])
                break
    mean = fmean(timings.values()) if timings else None
    estimate = None
    remaining = None if through is None else 16 - through
    if current and not incident and mean and remaining is not None:
        estimate = anchor + timedelta(seconds=remaining * mean)
    minutes = max(0.0, (END - now.timestamp()) / 60)
    return dict(
        as_of=now.isoformat(), timing_anchor_utc=anchor.isoformat(), evidence_utc=progress["as_of"], attempt=attempt,
        observation_key=key, current_worker_error=incident, through=through,
        recoverable=durable, unique_step_wall_seconds=timings, mean=mean,
        remaining_optimizer_updates=remaining,
        remaining_updates_from_saved=None if durable is None else 16 - durable,
        projection_utc=estimate.isoformat() if estimate else None,
        remaining_prepaid_min=minutes,
        required_max_s_per_remaining_update_before_io_and_required_eval=(
            minutes * 60 / remaining if remaining else None
        ),
    )


def refresh():
    output = D / "overnight/recovery-runway.json"
    prior = read(output).get("lanes", {}) if output.exists() else {}
    now = datetime.now(timezone.utc)
    rows = {lane: lane_estimate(lane, prior.get(lane, {}), now) for lane in SPECS}
    if rows != prior:
        save(output, dict(as_of=utc(), scope=(
            "Compute-only estimate from one signed timing per distinct draw, preferring "
            "the current attempt. Each lane is dated at its most recent cursor, phase, "
            "attempt or incident change. Projections exclude writes, exports, held-out "
            "evaluations, custody and future failures."
        ), lanes=rows))


if __name__ == "__main__":
    refresh()
