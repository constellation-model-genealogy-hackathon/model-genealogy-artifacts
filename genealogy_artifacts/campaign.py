"""Run or inspect an approved OpenRouter collection campaign."""

import fcntl
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from queue import SimpleQueue

import requests

from . import campaign_transport as batch
from .campaign_plan import limits, load_config, measurements, plan, teacher_demand
from .campaign_store import (
    ELIGIBLE,
    bucket_demands,
    bucket_progress,
    check_finalization,
    connect,
    finalize,
    get,
    put,
    record,
    record_group,
    snapshot,
)
from .recipe import read_json
from .responses import api_response, independent_response
from .tokenization import load_recipe_tokenizer

REJECTED = {400, 401, 402, 403, 404, 413, 422}


class DispatchExpired(Exception):
    """The client never handed this operation to the provider."""


def add_commands(command):
    commands = command.add_subparsers(dest="action", required=True)
    for name in ("plan", "run", "status"):
        subcommand = commands.add_parser(name)
        subcommand.add_argument("--state", required=True)
        if name in ("plan", "run"):
            subcommand.add_argument("--tokenizer-cache", default="data/tokenizer")
        if name == "status":
            subcommand.add_argument("--verify", action="store_true")
        if name == "plan":
            subcommand.add_argument("--spec", required=True)
            subcommand.add_argument("--approved-campaign-sha256", required=True)
        if name == "run":
            subcommand.add_argument("--drain-seconds", type=int, default=0)
            subcommand.add_argument(
                "--attach-batch", nargs=2, metavar=("CLAIM", "PROVIDER_ID")
            )


def dispatch(args):
    if args.action == "plan":
        return plan(
            args.state,
            args.spec,
            args.recipes,
            args.approved_campaign_sha256,
            args.tokenizer_cache,
        )
    if args.action == "run":
        return run(
            args.state, args.tokenizer_cache, args.drain_seconds, args.attach_batch
        )
    report = status(args.state, verify=args.verify)
    if args.verify and not report["finalization"]:
        raise ValueError(report["output_error"] or "Campaign has no finalized output")
    return report


@contextmanager
def writer(path):
    with (Path(path) / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another runner owns this campaign ledger") from error
        yield


def request_demand(db, shortfalls, measured):
    volume = {}
    for bucket, shortfall in shortfalls.items():
        expected = measured[bucket]["tokens_per_prompt"]
        volume[bucket] = math.ceil(shortfall / expected) if expected else 0
    return bucket_demands(db, volume)


def activate_reserves(
    db, config, spec, progress, now, cutoff, tokenizer, *, force=False
):
    remaining = {bucket: quota - usable for bucket, (quota, usable) in progress.items()}
    teacher_remaining = bucket_demands(db, remaining)
    qualification = spec.get("qualification", {})
    shared_rate = qualification.get("shared_live_tokens_per_second", 0)
    shared_lead = sum(teacher_remaining.values()) / shared_rate if shared_rate else 0
    bucket_measurements = {
        bucket: measurements(db, spec, bucket) for bucket in remaining
    }
    requests_needed = request_demand(db, remaining, bucket_measurements)
    lead_by_teacher = {
        teacher: max(
            teacher_remaining.get(teacher, 0) / settings["live_tokens_per_second"]
            if settings.get("live_tokens_per_second")
            else 0,
            requests_needed.get(teacher, 0) / settings["live_requests_per_second"]
            if settings.get("live_requests_per_second")
            else 0,
        )
        for teacher, settings in spec["routes"].items()
    }
    for bucket, (quota, usable) in progress.items():
        shortfall = quota - usable
        measured = bucket_measurements[bucket]
        rate, expected = (
            measured["live_tokens_per_second"],
            measured["tokens_per_prompt"],
        )
        if not shortfall or not force and (not rate or not expected):
            continue
        expected = expected or 1
        # Allow one scheduler interval plus the measured time to verify the shortfall.
        teachers = [
            teacher
            for (teacher,) in db.execute(
                "SELECT teacher FROM cells WHERE bucket=? AND teacher!='independent'",
                (bucket,),
            )
        ]
        if not force:
            route_lead = max((lead_by_teacher.get(t, 0) for t in teachers), default=0)
            scheduler_margin = min(5, max(0.5, spec.get("poll_seconds", 30)))
            lead = max(shortfall / rate, route_lead, shared_lead)
            if now < cutoff - lead - scheduler_margin:
                continue
        families_needed = math.ceil(shortfall / expected)
        active = db.execute(
            "SELECT active_reserves FROM buckets WHERE id=?", (bucket,)
        ).fetchone()[0]
        working_set = max(64, spec["account_concurrency"] * 4)
        unclaimed = min(2048, min(families_needed, working_set) - active)
        if unclaimed <= 0:
            continue
        families = db.execute(
            "SELECT family FROM availability "
            "WHERE bucket=? AND reserve=1 AND activated=0 "
            "AND pending>0 AND COALESCE(tokens,1)>0 ORDER BY family LIMIT ?",
            (bucket, unclaimed),
        ).fetchall()
        for (family,) in families:
            db.execute(
                "UPDATE availability SET activated=1 WHERE bucket=? AND family=?",
                (bucket, family),
            )
            for request in db.execute(
                "SELECT r.id,r.teacher,r.row FROM members m "
                "JOIN requests r ON r.id=m.request "
                "WHERE m.bucket=? AND m.family=? AND r.state='ready'",
                (bucket, family),
            ):
                if request["teacher"] == "independent":
                    row = json.loads(request["row"])
                    record(
                        db,
                        request["id"],
                        row,
                        independent_response(row, config),
                        tokenizer,
                        "ready",
                    )
                else:
                    db.execute(
                        "INSERT OR IGNORE INTO reserve_queue VALUES (?,?)",
                        (request["id"], request["teacher"]),
                    )


def cooldown(db, teacher, transport, now, error=None):
    if error is not None:
        delay = batch.retry_after(error.response, 30)
        db.execute(
            "INSERT INTO cooldown VALUES (?,?,?) ON CONFLICT(teacher,transport) "
            "DO UPDATE SET until=MAX(until,excluded.until)",
            (teacher, transport, now + delay),
        )
    row = db.execute(
        "SELECT until FROM cooldown WHERE teacher=? AND transport=?",
        (teacher, transport),
    ).fetchone()
    return row is not None and row[0] > now


def primary_candidates(db, teacher, count, collect_all):
    eligible = "" if collect_all else f"AND {ELIGIBLE}"
    return db.execute(
        "SELECT id,row FROM requests r WHERE teacher=? AND reserve=0 AND state='ready' "
        f"{eligible} ORDER BY id LIMIT ?",
        (teacher, count),
    )


def live_candidates(db, teacher, count, batch_backed, collect_all=False):
    reserves = db.execute(
        "SELECT r.id,r.row FROM reserve_queue q JOIN requests r ON r.id=q.request "
        f"WHERE q.teacher=? AND r.state='ready' AND {ELIGIBLE} "
        "ORDER BY q.request LIMIT ?",
        (teacher, count),
    ).fetchall()
    if len(reserves) < count and not batch_backed:
        reserves.extend(
            primary_candidates(db, teacher, count - len(reserves), collect_all)
        )
    return reserves


def live_result(db, teacher, request, future, tokenizer, now):
    row = json.loads(request["row"])
    request_id = request["id"]
    try:
        payload = future.result()
    except requests.HTTPError as error:
        code = error.response.status_code
        if code == 429:
            db.execute("UPDATE requests SET state='ready' WHERE id=?", (request_id,))
            cooldown(db, teacher, "live", now, error)
            return
        if code in REJECTED:
            if code in {401, 402, 403, 404}:
                # Keep other routes working and provide an operator-visible pause.
                db.execute(
                    "INSERT INTO cooldown VALUES (?,'live',?) "
                    "ON CONFLICT(teacher,transport) DO UPDATE SET until=excluded.until",
                    (teacher, now + 60),
                )
            record(
                db, request_id, row, None, tokenizer, "live", error=f"live_http_{code}"
            )
            return
        mark_ambiguous(db, request_id, f"live_http_{code}")
    except requests.RequestException as error:
        mark_ambiguous(db, request_id, type(error).__name__)
    except (ValueError, KeyError, IndexError, TypeError):
        record(
            db, request_id, row, None, tokenizer, "live", error="live_invalid_response"
        )
    else:
        return request_id, row, payload, None
    return None


def mark_ambiguous(db, request_id, reason):
    record(
        db,
        request_id,
        None,
        None,
        None,
        "live",
        error=reason,
        failure_state="ambiguous",
    )


def attach(db, local_id, meta, route, settings, provider_id, *, confirmed=False):
    count = db.execute(
        "SELECT COUNT(*) FROM requests WHERE batch=?", (local_id,)
    ).fetchone()[0]
    batch.validate_metadata(meta, route, settings, provider_id, count)
    db.execute(
        "UPDATE batches SET provider_id=?,provider_name=?,state='poll',"
        "error=NULL,confirmed=MAX(confirmed,?),next_poll=0 WHERE id=?",
        (provider_id, meta["provider"], int(confirmed), local_id),
    )


def release_unsent(db, kind, item):
    if kind == "live":
        db.execute(
            "UPDATE requests SET state='ready',attempts=attempts-1 WHERE id=?",
            (item["id"],),
        )
    elif kind == "submit":
        db.execute(
            "UPDATE requests SET state='ready',batch=NULL,attempts=attempts-1 "
            "WHERE batch=?",
            (item,),
        )
        db.execute(
            "UPDATE batches SET state='unsent',error='deadline' WHERE id=?", (item,)
        )


def submit_result(db, teacher, local_id, future, route, settings, tokenizer, now):
    try:
        meta = future.result()
    except requests.HTTPError as error:
        code = error.response.status_code
        if code == 429:
            db.execute(
                "UPDATE requests SET state='ready',batch=NULL WHERE batch=?",
                (local_id,),
            )
            db.execute(
                "UPDATE batches SET state='rejected',error='HTTP 429' WHERE id=?",
                (local_id,),
            )
            cooldown(db, teacher, "batch", now, error)
            return
        if code in REJECTED:
            batch.finish_batch(db, local_id, tokenizer, f"batch_submit_http_{code}")
            return
        reason = f"HTTP {code}"
    except (requests.RequestException, ValueError) as error:
        reason = type(error).__name__
    else:
        # Save any acknowledged ID even if its metadata fails the route checks.
        try:
            provider_id = batch.batch_id(meta["id"])
            db.execute(
                "UPDATE batches SET provider_id=? WHERE id=?", (provider_id, local_id)
            )
            attach(db, local_id, meta, route, settings, provider_id, confirmed=True)
            return
        except (KeyError, TypeError, ValueError) as error:
            reason = str(error)
    db.execute(
        "UPDATE batches SET state='ambiguous',error=? WHERE id=?", (reason, local_id)
    )


def poll_result(db, teacher, job, future, route, settings, tokenizer, now, delay):
    try:
        page, metadata = future.result()
        if batch.import_page(db, job, route, settings, page, metadata, tokenizer):
            return
    except requests.HTTPError as error:
        code = error.response.status_code
        if code == 429:
            delay = batch.retry_after(error.response, delay)
            cooldown(db, teacher, "poll", now, error)
        elif code not in {409, 429} and not (
            code >= 500 or code == 404 and now - job["created"] < 60
        ):
            db.execute(
                "UPDATE batches SET state='poll_error',error=? WHERE id=?",
                (f"Batch results HTTP {code}", job["id"]),
            )
            return
    except requests.RequestException:
        pass
    except (ValueError, KeyError, TypeError) as error:
        db.execute(
            "UPDATE batches SET state='poll_error',error=? WHERE id=?",
            (str(error), job["id"]),
        )
        return
    db.execute(
        "UPDATE batches SET next_poll=?,polls=polls+1 WHERE id=?",
        (now + delay, job["id"]),
    )


class Collector:
    def __init__(self, path, db, config, spec, tokenizer, hashes):
        self.path, self.db = path, db
        self.config, self.spec = config, spec
        self.tokenizer, self.hashes = tokenizer, hashes
        self.pending = {}
        self.sessions = SimpleQueue()
        self.finalizer = None
        self.collect_all_primary = spec["scope"] == "pilot" and spec.get(
            "collect_all_primary", False
        )

    def request(self, action, cutoff, *args):
        session = self.sessions.get()
        try:
            remaining = cutoff - time.time() if cutoff is not None else 60
            if remaining <= 0:
                raise DispatchExpired()
            return action(session, *args, min(60, remaining))
        finally:
            self.sessions.put(session)

    def queue(self, kind, teacher, item, cutoff, action, *args):
        future = self.pool.submit(self.request, action, cutoff, *args)
        self.pending[future] = kind, teacher, item

    def collect(self, drain_seconds):
        collection, _ = limits(self.spec)
        started = get(self.db, "started_at")
        cutoff = started + collection if started is not None else None
        drain_until = None
        capacity = self.spec["account_concurrency"]
        with ExitStack() as stack:
            self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=capacity))
            final_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for _ in range(capacity):
                self.sessions.put(stack.enter_context(requests.Session()))
            while True:
                self.reap(time.time())
                now = time.time()
                if self.finalizer is not None and self.finalizer.done():
                    self.finalizer.result()
                frozen = snapshot(self.db, now)
                if (
                    frozen
                    and self.finalizer is None
                    and not (self.path / "finalization.json").exists()
                ):
                    self.finalizer = final_pool.submit(
                        finalize, self.path, self.config, self.hashes
                    )
                submit_work = (not frozen or self.collect_all_primary) and (
                    cutoff is None or now < cutoff
                )
                if submit_work:
                    progress = bucket_progress(self.db)
                    force_reserves = (
                        not frozen
                        and not self.pending
                        and not self.pollable()
                        and not self.has_primary_work()
                    )
                    if not frozen and (cutoff is not None or force_reserves):
                        with self.db:
                            activate_reserves(
                                self.db,
                                self.config,
                                self.spec,
                                progress,
                                now,
                                cutoff,
                                self.tokenizer,
                                force=force_reserves,
                            )
                    now = time.time()
                    if cutoff is None or now < cutoff:
                        self.schedule(now, cutoff, progress)
                    started = get(self.db, "started_at")
                    cutoff = started + collection if started is not None else None
                else:
                    if drain_until is None:
                        drain_until = now + drain_seconds
                    if now < drain_until:
                        self.schedule(now, drain_until, {}, read_only=True)
                draining = drain_until is not None and now < drain_until
                if not self.pending and not self.should_wait(
                    submit_work, draining, frozen
                ):
                    with self.db:
                        reason = (
                            None
                            if frozen
                            else (
                                "deadline"
                                if cutoff is not None and now >= cutoff
                                else "no_actionable_supply"
                            )
                        )
                        put(self.db, "collection_stop_reason", reason)
                    break
                if self.pending:
                    finished, unfinished = wait(
                        self.pending, timeout=0.2, return_when=FIRST_COMPLETED
                    )
                    if finished and unfinished:
                        # Coalesce claims and completions into fewer durable writes.
                        wait(unfinished, timeout=0.008)
                else:
                    time.sleep(0.2)
            if self.finalizer is not None:
                self.finalizer.result()

    def should_wait(self, submit_work, drain, frozen):
        if self.pollable() and (submit_work or drain):
            return True
        if not submit_work:
            return False
        if self.has_primary_work():
            return True
        if frozen:
            return False
        return (
            self.db.execute(
                "SELECT 1 FROM reserve_queue q JOIN requests r ON r.id=q.request "
                f"WHERE r.state='ready' AND {ELIGIBLE} LIMIT 1"
            ).fetchone()
            is not None
            or self.db.execute(
                "SELECT 1 FROM availability a JOIN buckets b ON b.id=a.bucket "
                "WHERE a.reserve=1 AND a.activated=0 AND a.pending>0 "
                "AND COALESCE(a.tokens,1)>0 AND b.available<b.quota LIMIT 1"
            ).fetchone()
            is not None
        )

    def has_primary_work(self):
        for teacher, settings in self.spec["routes"].items():
            if (
                settings.get("batch")
                and self.open_batches(teacher) >= settings["batch"]["max_pending"]
            ):
                continue
            if primary_candidates(
                self.db, teacher, 1, self.collect_all_primary
            ).fetchone():
                return True
        return False

    def pollable(self):
        return (
            self.db.execute(
                "SELECT 1 FROM batches WHERE state='poll' LIMIT 1"
            ).fetchone()
            is not None
        )

    def schedule(self, now, cutoff, progress, *, read_only=False):
        room = self.spec["account_concurrency"] - len(self.pending)
        if room <= 0:
            return
        counts = Counter((kind, teacher) for kind, teacher, _ in self.pending.values())
        polling = {
            item["id"] for kind, _, item in self.pending.values() if kind == "poll"
        }
        routes = self.spec["routes"]
        teachers = list(routes)
        if teachers:
            # Rotate the first route so a small account limit cannot starve a route.
            offset = getattr(self, "offset", 0) % len(teachers)
            self.offset = offset + 1
            teachers = teachers[offset:] + teachers[:offset]
        claimed = []
        with self.db:
            for i, teacher in enumerate(teachers):
                if not room:
                    break
                route = self.config["teachers"][teacher]
                settings = routes[teacher]
                batch_options = settings.get("batch")
                share = max(1, room // (len(teachers) - i))
                needed = not read_only and self.needed(teacher, progress)
                if batch_options:
                    batch_room = min(share, room)
                    if needed and not cooldown(self.db, teacher, "batch", now):
                        submit_slots = min(
                            batch_room,
                            batch_options.get("submit_concurrency", 1)
                            - counts["submit", teacher],
                        )
                        for _ in range(submit_slots):
                            submission = self.claim_batch(
                                teacher, route, batch_options, now
                            )
                            if submission is None:
                                break
                            local_id, body = submission
                            claimed.append(
                                (
                                    "submit",
                                    teacher,
                                    local_id,
                                    batch.submit,
                                    (route, body),
                                )
                            )
                            room -= 1
                            batch_room -= 1
                    poll_slots = min(
                        batch_room,
                        batch_options.get("poll_concurrency", 1)
                        - counts["poll", teacher],
                    )
                    if poll_slots > 0 and not cooldown(self.db, teacher, "poll", now):
                        for job in self.poll_candidates(
                            teacher, now, poll_slots, polling
                        ):
                            claimed.append(
                                ("poll", teacher, job, batch.poll, (route, job))
                            )
                            room -= 1
                if not room or not needed:
                    continue
                if cooldown(self.db, teacher, "live", now):
                    continue
                # Leave room for the other routes on the first pass.
                share = max(1, room // (len(teachers) - i))
                slots = min(
                    room, share, settings["live_concurrency"] - counts["live", teacher]
                )
                if slots <= 0:
                    continue
                for candidate in live_candidates(
                    self.db, teacher, slots, batch_options, self.collect_all_primary
                ):
                    self.db.execute(
                        "UPDATE requests SET state='live',transport='live',"
                        "attempts=attempts+1 WHERE id=?",
                        (candidate["id"],),
                    )
                    claimed.append(
                        (
                            "live",
                            teacher,
                            candidate,
                            api_response,
                            (route, json.loads(candidate["row"])),
                        )
                    )
                    room -= 1
            if (
                any(kind != "poll" for kind, *_ in claimed)
                and get(self.db, "started_at") is None
            ):
                put(self.db, "started_at", time.time())
        # Each worker rechecks the deadline after these claims are committed.
        with self.db:
            for kind, teacher, item, action, args in claimed:
                if cutoff is not None and time.time() >= cutoff:
                    release_unsent(self.db, kind, item)
                else:
                    self.queue(kind, teacher, item, cutoff, action, *args)

    def poll_candidates(self, teacher, now, slots, polling):
        jobs = self.db.execute(
            "SELECT * FROM batches WHERE teacher=? AND state='poll' AND next_poll<=? "
            "ORDER BY next_poll,id LIMIT ?",
            (teacher, now, slots + len(polling)),
        )
        for job in jobs:
            if job["id"] in polling:
                continue
            yield job
            slots -= 1
            if slots == 0:
                break

    def needed(self, teacher, progress):
        return self.collect_all_primary or any(
            progress[bucket][0] > progress[bucket][1]
            for (bucket,) in self.db.execute(
                "SELECT bucket FROM cells WHERE teacher=?", (teacher,)
            )
        )

    def open_batches(self, teacher):
        return self.db.execute(
            "SELECT COUNT(*) FROM batches WHERE teacher=? "
            "AND state IN ('submitting','ambiguous','poll','poll_error')",
            (teacher,),
        ).fetchone()[0]

    def claim_batch(self, teacher, route, settings, now):
        if self.open_batches(teacher) >= settings["max_pending"]:
            return None
        candidates = primary_candidates(
            self.db,
            teacher,
            settings["chunk_rows"],
            self.collect_all_primary,
        )
        ids, body = batch.batch_body(route, settings, candidates)
        if not ids:
            return None
        local_id = self.db.execute(
            "INSERT INTO batches(teacher,state,created) VALUES (?,'submitting',?)",
            (teacher, now),
        ).lastrowid
        self.db.executemany(
            "UPDATE requests SET state='batch',batch=?,transport='batch',"
            "attempts=attempts+1 WHERE id=?",
            ((local_id, request_id) for request_id in ids),
        )
        return local_id, body

    def reap(self, now):
        live = []
        with self.db:
            for future in [future for future in self.pending if future.done()]:
                kind, teacher, item = self.pending.pop(future)
                if isinstance(future.exception(), DispatchExpired):
                    release_unsent(self.db, kind, item)
                    continue
                route = self.config["teachers"][teacher]
                settings = self.spec["routes"][teacher].get("batch")
                if kind == "live":
                    result = live_result(
                        self.db, teacher, item, future, self.tokenizer, now
                    )
                    if result:
                        live.append(result)
                elif kind == "submit":
                    submit_result(
                        self.db,
                        teacher,
                        item,
                        future,
                        route,
                        settings,
                        self.tokenizer,
                        now,
                    )
                else:
                    poll_result(
                        self.db,
                        teacher,
                        item,
                        future,
                        route,
                        settings,
                        self.tokenizer,
                        now,
                        self.spec.get("poll_seconds", 30),
                    )

            record_group(self.db, live, self.tokenizer, "live")


def run(path, tokenizer_cache, drain_seconds, attachment):
    path = Path(path)
    if drain_seconds < 0:
        raise ValueError("Drain duration must be nonnegative")
    with writer(path), closing(connect(path)) as db:
        config, spec = load_config(path, db)
        if get(db, "plan")["blockers"]:
            raise ValueError(
                "Campaign is blocked by its plan. See synth campaign status"
            )
        started = get(db, "started_at")
        complete = all(
            quota == usable for quota, usable in bucket_progress(db).values()
        )
        collect_primary = spec["scope"] == "pilot" and spec.get(
            "collect_all_primary", False
        )
        can_submit = (not complete or collect_primary) and (
            started is None or time.time() < started + limits(spec)[0]
        )
        if can_submit or attachment or drain_seconds:
            for teacher in spec["routes"]:
                variable = config["teachers"][teacher]["api_key_env"]
                if not os.environ.get(variable):
                    raise ValueError(f"Missing API credential environment {variable}")
        tokenizer, hashes = load_recipe_tokenizer(config, tokenizer_cache)
        if hashes != get(db, "tokenizer"):
            raise ValueError("Campaign tokenizer differs from the staged tokenizer")
        with db:
            db.execute("UPDATE batches SET state='ambiguous' WHERE state='submitting'")
            for (request_id,) in db.execute(
                "SELECT id FROM requests WHERE state='live'"
            ).fetchall():
                mark_ambiguous(db, request_id, "interrupted")
        if attachment:
            local_id, provider_id = int(attachment[0]), batch.batch_id(attachment[1])
            job = db.execute(
                "SELECT * FROM batches WHERE id=? "
                "AND state IN ('ambiguous','poll_error','poll')",
                (local_id,),
            ).fetchone()
            if (
                job is None
                or job["confirmed"]
                and (job["provider_id"] != provider_id or job["state"] != "poll_error")
            ):
                raise ValueError(
                    "Attachment requires an unconfirmed or failed Batch claim"
                )
            teacher = job["teacher"]
            route, settings = (
                config["teachers"][teacher],
                spec["routes"][teacher]["batch"],
            )
            with requests.Session() as session:
                meta = batch.find_metadata(
                    session, route, provider_id, created=job["created"]
                )
                with db:
                    attach(db, local_id, meta, route, settings, provider_id)
            drain_seconds = max(drain_seconds, 30)
        receipt = path / "finalization.json"
        if receipt.exists():
            check_finalization(
                path,
                spec["manifests"],
                read_json(receipt),
                verify_shards=True,
            )
        Collector(path, db, config, spec, tokenizer, hashes).collect(drain_seconds)
    return status(path)


def status(path, *, verify=False):
    path = Path(path)
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        config, spec = load_config(path, db)
        report = get(db, "plan")
        now = time.time()
        start = get(db, "started_at")
        frozen_at = get(db, "snapshot_at")
        final = path / "finalization.json"
        finalization = read_json(final) if final.exists() else None
        output_error = None
        if finalization:
            try:
                check_finalization(
                    path, spec["manifests"], finalization, verify_shards=verify
                )
            except (KeyError, OSError, ValueError) as error:
                output_error = str(error)
                finalization = None
        progress = bucket_progress(db)
        shortfalls = {
            bucket: quota - usable for bucket, (quota, usable) in progress.items()
        }
        ideal = teacher_demand(db, config, shortfalls)
        demand = bucket_demands(db, shortfalls)
        collection, finish = limits(spec)
        remaining_seconds = (
            max(0, start + collection - now) if start is not None else collection
        )
        measured_buckets = {
            bucket: measurements(db, spec, bucket) for bucket in shortfalls
        }
        requests_needed = request_demand(db, shortfalls, measured_buckets)
        delays = []
        for teacher, metrics in report["teachers"].items():
            route = spec["routes"][teacher]
            rate = route.get("live_tokens_per_second", 0)
            required = demand.get(teacher, 0)
            metrics["remaining_unique_token_lower_bound"] = ideal.get(teacher, 0)
            metrics["remaining_planned_unique_tokens"] = required
            metrics["remaining_live_capacity_shortfall"] = max(
                0,
                math.ceil(required - rate * remaining_seconds),
            )
            if required:
                delays.append(required / rate if rate else None)
                rps = route.get("live_requests_per_second", 0)
                if rps:
                    delays.append(requests_needed.get(teacher, 0) / rps)
        qualification = spec.get("qualification", {})
        shared_rate = qualification.get("shared_live_tokens_per_second", 0)
        if shared_rate:
            delays.append(sum(demand.values()) / shared_rate)
        for bucket, remaining in shortfalls.items():
            if not remaining:
                continue
            rate = measured_buckets[bucket]["live_tokens_per_second"]
            delays.append(remaining / rate if rate else None)
        freeze_seconds = qualification.get("freeze_seconds")
        projected_collection = max(delays, default=0) if None not in delays else None
        projected_finish_at = (
            finalization["finished_at"]
            if finalization
            else now + projected_collection + freeze_seconds
            if projected_collection is not None and freeze_seconds is not None
            else None
        )
        for dataset in report["datasets"].values():
            dataset["verified_tokens"] = sum(
                progress[c["bucket"]][1] for c in dataset["cells"]
            )
            dataset["remaining_tokens"] = (
                dataset["required_tokens"] - dataset["verified_tokens"]
            )
            for cell in dataset["cells"]:
                bucket = cell["bucket"]
                cell["verified_tokens"] = progress[bucket][1]
                cell["remaining_tokens"] = shortfalls[bucket]
            dataset["projected_finish_at"] = projected_finish_at
        report.update(
            started_at=start,
            snapshot_at=frozen_at,
            finalization=finalization,
            output_error=output_error,
            projected_collection_seconds=projected_collection,
            live_projection_within_budget=(
                projected_collection <= remaining_seconds and freeze_seconds <= finish
                if projected_collection is not None and freeze_seconds is not None
                else None
            ),
            collection_stop_reason=get(db, "collection_stop_reason"),
            elapsed_seconds=(
                finalization["finished_at"] - start if finalization and start else None
            ),
            within_deadline=bool(
                finalization
                and start
                and frozen_at <= start + collection
                and finalization["finished_at"] - frozen_at <= finish
                and finalization["finished_at"] <= start + collection + finish
            ),
            requests=[
                dict(row)
                for row in db.execute(
                    "SELECT teacher,reserve,state,disposition,COUNT(*) AS count "
                    "FROM requests GROUP BY teacher,reserve,state,disposition"
                )
            ],
            transport_metrics=transport_metrics(db, start),
            batches=[
                dict(row)
                for row in db.execute(
                    "SELECT teacher,state,COUNT(*) AS count, "
                    "MAX(finished-created) AS max_observed_turnaround_seconds "
                    "FROM batches GROUP BY teacher,state"
                )
            ],
            batch_attention=[
                dict(row)
                for row in db.execute(
                    "SELECT b.id,b.teacher,b.provider_id,b.state,b.error,b.created,"
                    "b.confirmed,"
                    "(SELECT MIN(r.id) FROM requests r WHERE r.batch=b.id) "
                    "AS first_request_id,"
                    "(SELECT MAX(r.id) FROM requests r WHERE r.batch=b.id) "
                    "AS last_request_id FROM batches b "
                    "WHERE state IN ('ambiguous','poll_error','submitting') "
                    "OR (state='poll' AND confirmed=0) "
                    "ORDER BY id LIMIT 100"
                )
            ],
        )
    return report


def transport_metrics(db, start):
    metrics = []
    for row in db.execute("""
        SELECT teacher,
            transport,
            COUNT(*) AS unique_requests,
            SUM(attempts) AS attempted_submissions,
            COUNT(CASE WHEN disposition='accepted' THEN 1 END) AS verified_responses,
            COALESCE(SUM(verified),0) AS unique_verified_tokens,
            SUM(json_extract(payload,'$.generation.usage.cost')) AS reported_spend_usd,
            COUNT(json_extract(payload,'$.generation.usage.cost')) AS cost_receipts,
            MAX(completed) AS last_completed_at
        FROM requests WHERE teacher!='independent' AND attempts>0
        GROUP BY teacher,transport
    """):
        result = dict(row)
        if result["transport"] == "batch":
            receipts, spend, unsettled = db.execute(
                "SELECT COUNT(cost),SUM(cost),COUNT(*)-COUNT(cost) FROM batches "
                "WHERE teacher=? AND (provider_id IS NOT NULL "
                "OR state IN ('submitting','ambiguous'))",
                (result["teacher"],),
            ).fetchone()
            result.update(
                reported_spend_usd=spend,
                cost_receipts=receipts,
                batches_without_cost_receipt=unsettled,
            )
        window = (
            result["last_completed_at"] - start if result["last_completed_at"] else 0
        )
        result["mean_verified_tokens_per_second"] = (
            result["unique_verified_tokens"] / window if window > 0 else None
        )
        result["mean_verified_tokens_per_attempted_request"] = (
            result["unique_verified_tokens"] / result["attempted_submissions"]
        )
        metrics.append(result)
    return metrics
