"""Durable campaign inventory, verification, and deterministic dataset snapshots."""

import json
import sqlite3
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from typing import NamedTuple

from .frozen import (
    checked_dataset,
    freeze,
    frozen_shards,
    tokenize_response,
    tokenize_responses,
)
from .recipe import canonical, identity, read_json, write_json
from .tokenization import IGNORE

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE requests (
    id TEXT PRIMARY KEY, teacher TEXT NOT NULL, reserve INTEGER NOT NULL,
    row TEXT NOT NULL, input_bound INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'ready', batch INTEGER, transport TEXT,
    attempts INTEGER DEFAULT 0,
    payload TEXT, encoded BLOB, disposition TEXT, completed REAL, verified INTEGER
);
CREATE INDEX ready_queue ON requests(teacher,reserve,state,id);
CREATE INDEX request_batch ON requests(batch,state,id);
CREATE INDEX request_state ON requests(state,teacher);
CREATE TABLE batches (
    id INTEGER PRIMARY KEY, teacher TEXT NOT NULL, provider_id TEXT UNIQUE,
    provider_name TEXT,
    state TEXT NOT NULL, created REAL NOT NULL, finished REAL,
    cursor TEXT, next_poll REAL DEFAULT 0,
    polls INTEGER NOT NULL DEFAULT 0, error TEXT, confirmed INTEGER NOT NULL DEFAULT 0,
    cost REAL
);
CREATE INDEX batches_poll ON batches(teacher,state,next_poll,id);
CREATE INDEX batches_state ON batches(state,id);
CREATE TABLE cooldown (teacher TEXT, transport TEXT, until REAL,
                       PRIMARY KEY(teacher,transport));
CREATE TABLE buckets (
    id TEXT PRIMARY KEY, quota INTEGER NOT NULL, available INTEGER NOT NULL DEFAULT 0,
    active_reserves INTEGER NOT NULL DEFAULT 0, inventory TEXT
);
CREATE TABLE cells (
    recipe TEXT, domain TEXT, teacher TEXT, bucket TEXT, primary_count INTEGER,
    PRIMARY KEY(recipe,domain,teacher)
);
CREATE INDEX cells_bucket ON cells(bucket);
CREATE INDEX cells_teacher ON cells(teacher);
CREATE TABLE families (
    id TEXT PRIMARY KEY, reserve INTEGER NOT NULL
);
CREATE TABLE availability (
    bucket TEXT, family TEXT, reserve INTEGER, pending INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER, activated INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(bucket,family)
);
CREATE INDEX selectable ON availability(bucket,pending,reserve,family);
CREATE INDEX family_supply ON availability(bucket,reserve,activated,family);
CREATE TABLE members (
    recipe TEXT, family TEXT, bucket TEXT, request TEXT, context INTEGER,
    PRIMARY KEY(recipe,family)
);
CREATE INDEX members_request ON members(request);
CREATE INDEX members_bucket_family ON members(bucket,family,request);
CREATE TABLE reserve_queue (
    request TEXT PRIMARY KEY, teacher TEXT
);
CREATE INDEX reserve_by_teacher ON reserve_queue(teacher,request);
CREATE TABLE snapshot (
    bucket TEXT, family TEXT, tokens INTEGER, PRIMARY KEY(bucket,family)
);
CREATE TRIGGER update_bucket AFTER UPDATE ON availability
WHEN NEW.pending = 0 AND OLD.pending > 0
BEGIN
    UPDATE buckets SET available = available + NEW.tokens WHERE id = NEW.bucket;
END;
CREATE TRIGGER count_active_reserves AFTER UPDATE ON availability
WHEN NEW.activated = 1
BEGIN
    UPDATE buckets SET active_reserves = active_reserves
        + (NEW.pending > 0 AND COALESCE(NEW.tokens,1) > 0)
        - (OLD.activated = 1 AND OLD.pending > 0 AND COALESCE(OLD.tokens,1) > 0)
    WHERE id = NEW.bucket;
END;
"""


def connect(path, *, create=False, read_only=False):
    ledger = Path(path) / "ledger.sqlite3"
    if not create and not ledger.is_file():
        raise ValueError(f"Campaign ledger is missing at {ledger}")
    database = ledger.resolve().as_uri() + "?mode=ro" if read_only else ledger
    db = sqlite3.connect(database, timeout=30, uri=read_only)
    db.row_factory = sqlite3.Row
    if not read_only:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA temp_store=FILE")
    return db


def put(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, canonical(value)))


def get(db, key):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def bucket_progress(db):
    return {
        row["id"]: (row["quota"], min(row["quota"], row["available"]))
        for row in db.execute("SELECT * FROM buckets")
    }


# Shared by admission and dispatch so paid work contributes to a live quota.
ELIGIBLE_MEMBER = """
    SELECT 1 FROM members m
    JOIN buckets b ON b.id=m.bucket
    JOIN availability a ON a.bucket=m.bucket AND a.family=m.family
    WHERE m.request=r.id AND b.available<b.quota
        AND a.pending>0 AND COALESCE(a.tokens,1)>0
"""
ELIGIBLE = f"EXISTS ({ELIGIBLE_MEMBER})"
RESERVE_ELIGIBLE = f"""
EXISTS (
    {ELIGIBLE_MEMBER}
    AND a.activated=1
    AND NOT EXISTS (
        SELECT 1 FROM members i JOIN requests control ON control.id=i.request
        WHERE i.bucket=m.bucket AND i.family=m.family
        AND control.teacher='independent' AND control.state!='done'
    )
)
"""


def bucket_demands(db, shortfalls):
    """Only take credit for reuse across buckets with identical eligible inventory."""
    shared = {}
    for teacher, bucket, inventory in db.execute(
        "SELECT DISTINCT c.teacher,c.bucket,b.inventory FROM cells c "
        "JOIN buckets b ON b.id=c.bucket WHERE c.teacher!='independent'"
    ):
        key = teacher, inventory or bucket
        shared[key] = max(shared.get(key, 0), shortfalls[bucket])
    totals = {}
    for (teacher, _), count in shared.items():
        totals[teacher] = totals.get(teacher, 0) + count
    return totals


def max_context(db, request_id):
    return db.execute(
        "SELECT MAX(context) FROM members WHERE request=?", (request_id,)
    ).fetchone()[0]


def record_group(db, entries, tokenizer, state, *, batch=None, metrics=None):
    """Tokenize eligible rows together and commit them alongside their claims."""
    ids = [request_id for request_id, _, payload, _ in entries if payload]
    contexts = {}
    for offset in range(0, len(ids), 256):
        contexts.update(member_contexts(db, ids[offset : offset + 256]))
    with metrics.measure("verify") if metrics else nullcontext():
        verified = iter(
            tokenize_responses(
                tokenizer,
                [
                    (row, payload, contexts[rid])
                    for rid, row, payload, _ in entries
                    if payload
                ],
            )
        )
    with metrics.measure("inline_result_writes") if metrics else nullcontext():
        for request_id, row, payload, error in entries:
            prepared = next(verified) if payload else None
            record(
                db,
                request_id,
                row,
                payload,
                tokenizer,
                state,
                batch=batch,
                error=error,
                prepared=prepared,
            )


class Verified(NamedTuple):
    disposition: str
    encoded: bytes | None
    length: int
    tokens: int


def packed_result(result):
    disposition, encoded = result
    if encoded is None:
        return Verified(disposition, None, 0, 0)
    ids, _, tokens = encoded
    return Verified(disposition, array("I", ids).tobytes(), len(ids), tokens)


def member_contexts(db, ids):
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    return dict(
        db.execute(
            "SELECT request,MAX(context) FROM members "
            f"WHERE request IN ({placeholders}) GROUP BY request",
            ids,
        )
    )


def stage_reply(db, request_id, serialized, *, state="live"):
    return bool(
        db.execute(
            "UPDATE requests SET state='received',payload=? WHERE id=? AND state=?",
            (serialized, request_id, state),
        ).rowcount
    )


def store_verified(
    db,
    request_id,
    serialized,
    verified,
    state,
    *,
    batch=None,
    failure_state="failed",
):
    retain = state in {"received", "judge_queued"}
    if verified.disposition == "judge_pending":
        return bool(
            db.execute(
                "UPDATE requests SET state='judge_wait',payload=CASE WHEN ? "
                "THEN payload "
                "ELSE ? END,encoded=?,disposition=?,verified=? "
                "WHERE id=? AND state=? AND batch IS ?",
                (
                    retain,
                    serialized,
                    verified.encoded,
                    "judge_pending",
                    verified.tokens,
                    request_id,
                    state,
                    batch,
                ),
            ).rowcount
        )
    complete = serialized is not None or retain
    updated = db.execute(
        "UPDATE requests SET state=?,payload=CASE WHEN "
        "state IN ('received','judge_queued') THEN payload "
        "ELSE ? END,encoded=?,disposition=?,completed=?,verified=? "
        "WHERE id=? AND state=? AND batch IS ?",
        (
            "done" if complete else failure_state,
            serialized,
            verified.encoded,
            verified.disposition,
            time.time(),
            verified.tokens,
            request_id,
            state,
            batch,
        ),
    )
    if not updated.rowcount:
        return False
    db.execute("DELETE FROM reserve_queue WHERE request=?", (request_id,))
    # A request can be shared by multiple recipes with different context limits.
    db.execute(
        """
        UPDATE availability SET pending=pending-m.n,
            tokens=MIN(COALESCE(tokens, m.eligible_tokens), m.eligible_tokens)
        FROM (
            SELECT bucket, family, COUNT(*) AS n,
                CASE WHEN ? <= MIN(context) THEN ? ELSE 0 END AS eligible_tokens
            FROM members WHERE request=? GROUP BY bucket,family
        ) AS m
        WHERE availability.bucket=m.bucket AND availability.family=m.family
        """,
        (verified.length, verified.tokens, request_id),
    )
    return True


def record(
    db,
    request_id,
    row,
    payload,
    tokenizer,
    state,
    *,
    batch=None,
    error=None,
    prepared=None,
    failure_state="failed",
):
    """Called within the same transaction as the claim/page transition."""
    if payload is None:
        verified = Verified(error, None, 0, 0)
    else:
        verified = packed_result(
            prepared
            if prepared is not None
            else tokenize_response(
                tokenizer, row, payload, max_context(db, request_id), queue_judge=True
            )
        )
    return store_verified(
        db,
        request_id,
        canonical(payload) if payload else None,
        verified,
        state,
        batch=batch,
        failure_state=failure_state,
    )


def snapshot(db, now):
    """Freeze a stable family order and exact quota in one ledger transaction."""
    if get(db, "snapshot_at") is not None:
        return True
    progress = bucket_progress(db)
    if any(usable < quota for quota, usable in progress.values()):
        return False
    with db:
        for bucket, (quota, _) in progress.items():
            if quota == 0:
                continue
            selected = db.execute(
                "SELECT family,tokens FROM availability WHERE bucket=? AND pending=0 "
                "AND tokens>0 ORDER BY reserve,family",
                (bucket,),
            )
            remaining = quota
            for family, tokens in selected:
                if remaining == 0:
                    break
                count = min(remaining, tokens)
                db.execute(
                    "INSERT INTO snapshot VALUES (?,?,?)", (bucket, family, count)
                )
                remaining -= count
            if remaining:
                raise RuntimeError(f"Inconsistent verified supply for {bucket}")
        put(db, "snapshot_at", now)
    return True


def prepared_rows(db, name, *, packed=True, metrics=None):
    last_family = ""
    while True:
        with metrics.measure("finalizer_read") if metrics else nullcontext():
            rows = db.execute(
                "SELECT m.family,r.row,r.payload,r.encoded,r.verified,s.tokens "
                "FROM members m JOIN snapshot s "
                "ON s.bucket=m.bucket AND s.family=m.family "
                "JOIN requests r ON r.id=m.request "
                "WHERE m.recipe=? AND m.family>? ORDER BY m.family LIMIT 512",
                (name, last_family),
            ).fetchall()
        if not rows:
            return
        last_family = rows[-1][0]
        for _, row, payload, encoded, tokens, count in rows:
            if packed:
                prepared = encoded, tokens
            else:
                ids = array("I", encoded).tolist()
                labels = [IGNORE] * (len(ids) - tokens) + ids[-tokens:]
                prepared = ids, labels, tokens
            yield json.loads(row), json.loads(payload), prepared, count


def check_finalization(path, names, receipt, *, verify_shards):
    if set(receipt["datasets"]) != set(names):
        raise ValueError("Finalization receipt does not cover the approved cohort")
    for name, expected in receipt["datasets"].items():
        directory = path / "datasets" / name
        report = (
            checked_dataset(directory)
            if verify_shards
            else read_json(directory / "dataset.json")
        )
        if identity(report) != expected:
            raise ValueError(f"Finalization manifest hash mismatch for {name}")
        if any(not shard.is_file() for shard, _ in frozen_shards(directory, report)):
            raise ValueError(f"Finalization shard is missing for {name}")


def candidate_dispositions(db, name, snapshot_at):
    return dict(
        db.execute(
            """
        SELECT CASE
            WHEN s.family IS NOT NULL THEN 'selected'
            WHEN r.completed IS NULL OR r.completed > ? THEN 'unresolved_at_snapshot'
            WHEN r.disposition='accepted' AND length(r.encoded)/4 > m.context
                THEN 'over_context'
            WHEN r.disposition='accepted' THEN 'verified_unselected'
            ELSE r.disposition
        END AS disposition, COUNT(*)
        FROM members m JOIN requests r ON r.id=m.request
        LEFT JOIN snapshot s ON s.bucket=m.bucket AND s.family=m.family
        WHERE m.recipe=? GROUP BY disposition
        """,
            (snapshot_at, name),
        )
    )


def finalize_dataset(path, config, hashes, name, *, packed=True, metrics=None):
    with closing(connect(path, read_only=True)) as db:
        spec = get(db, "spec")
        out = path / "datasets" / name
        metadata = {
            "recipe": name,
            "recipe_sha256": spec["recipe_sha256"],
            "split": config["recipes"][name]["split"],
            "campaign_sha256": get(db, "approval"),
            "snapshot_at": get(db, "snapshot_at"),
        }
        with metrics.measure("finalizer_dispositions") if metrics else nullcontext():
            metadata["candidate_dispositions"] = candidate_dispositions(
                db, name, metadata["snapshot_at"]
            )
        if out.exists():
            report = checked_dataset(out)
        else:
            # freeze hashes each shard before committing the directory.
            report = freeze(
                config,
                metadata,
                prepared_rows(db, name, packed=packed, metrics=metrics),
                None,
                None,
                hashes,
                out,
                spec.get("shard_rows", 4096),
                prepared=True,
                packed=packed,
                metrics=metrics,
            )
        if any(report[key] != value for key, value in metadata.items()):
            raise ValueError(f"Existing output does not belong to snapshot: {out}")
        return identity(report)


def finalize(path, config, hashes, *, packed=True, metrics=None, workers=None):
    path = Path(path)
    # Readers can replay the snapshot while the writer imports late pages.
    with closing(connect(path, read_only=True)) as db:
        spec = get(db, "spec")
    names = sorted(spec["manifests"])
    with ThreadPoolExecutor(
        max_workers=min(len(names), workers or spec.get("finalize_workers", 2))
    ) as pool:
        jobs = {
            name: pool.submit(
                finalize_dataset,
                path,
                config,
                hashes,
                name,
                packed=packed,
                metrics=metrics,
            )
            for name in names
        }
        receipts = {name: future.result() for name, future in jobs.items()}
    finished = time.time()
    write_json(
        path / "finalization.tmp", {"finished_at": finished, "datasets": receipts}
    )
    (path / "finalization.tmp").replace(path / "finalization.json")
    return finished
