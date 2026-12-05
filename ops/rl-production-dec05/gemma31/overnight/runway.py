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


def restore_step(receipt):
    rows = [row for host in receipt.get("hosts", []) for row in host.get("ranks", [])]
    if rows:
        steps = {row.get("step") for row in rows}
        if {row.get("rank") for row in rows} == set(range(16)) and len(steps) == 1:
            return next(iter(steps))
        return None
    return receipt.get("restored_step")


def timing_anchor(previous, attempt, through, durable, evidence_time):
    same_cursor = previous.get("attempt") == attempt and previous.get("through") == through
    prior_anchor = previous.get("timing_anchor_utc") if same_cursor else None
    for path in (D / "overnight").glob("*/reearned-*.json"):
        event = read(path)
        if event.get("attempt") == attempt and event.get("optimizer", {}).get("step") == through:
            return datetime.fromisoformat(event["utc"]), "re-earned Adam receipt"
    for path in (D / "overnight").glob("*/running.json"):
        event = read(path)
        if (event.get("dispatch") or event.get("dispatch_utc")) != attempt:
            continue
        if through == durable and through in (1, 8) and restore_step(event) == through:
            return datetime.fromisoformat(event["utc"]), "matching native restore"
        if event["utc"] == prior_anchor:
            # Discard an old report that attached an earlier restore to a later Adam.
            prior_anchor = None
    if prior_anchor:
        return datetime.fromisoformat(prior_anchor), previous.get("anchor_source", "first observed cursor")
    return datetime.fromisoformat(evidence_time), "first observed cursor"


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
    evidence_time = progress["as_of"]
    anchor, anchor_source = (
        timing_anchor(previous, attempt, through, durable, evidence_time)
        if current else (now, "awaiting current attempt")
    )
    mean = fmean(timings.values()) if timings else None
    remaining = None if through is None else 16 - through
    baseline = earliest = estimate = elapsed = None
    if current and progress["phase"] == "trainer" and not incident and mean and remaining is not None:
        baseline = anchor + timedelta(seconds=remaining * mean)
        estimate = baseline
        if remaining > 0:
            elapsed = max(0.0, (now - anchor).total_seconds())
            # Even immediate completion of the unfinished draw leaves the later draws.
            earliest = now + timedelta(seconds=(remaining - 1) * mean)
            estimate = max(baseline, earliest)
    minutes = max(0.0, (END - now.timestamp()) / 60)
    return dict(
        as_of=now.isoformat(), timing_anchor_utc=anchor.isoformat(), evidence_utc=progress["as_of"], attempt=attempt,
        observation_key=key, anchor_source=anchor_source, current_worker_error=incident, through=through,
        recoverable=durable, unique_step_wall_seconds=timings, mean=mean,
        remaining_optimizer_updates=remaining,
        remaining_updates_from_saved=None if durable is None else 16 - durable,
        elapsed_since_cursor_seconds=elapsed,
        last_cursor_projection_utc=baseline.isoformat() if baseline else None,
        projection_if_current_draw_finishes_now_utc=earliest.isoformat() if earliest else None,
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
            "the current attempt. The timing anchor is the matched native restore, re-earned "
            "Adam receipt, or first observation of that cursor. An unfinished draw that has "
            "outlasted the mean is assumed to finish now, with later draws taking the mean. "
            "The actual remaining draw time can extend this conditional projection. "
            "Elapsed time since the cursor can include checkpoint I/O. Future writes, exports, "
            "held-out evaluations, custody and failures are excluded."
        ), lanes=rows))


if __name__ == "__main__":
    refresh()
