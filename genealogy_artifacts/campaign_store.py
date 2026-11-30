"""Durable campaign inventory, verification, and deterministic dataset snapshots."""

import json
import sqlite3
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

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


def connect(path, *, create=False):
    ledger = Path(path) / "ledger.sqlite3"
    if not create and not ledger.is_file():
        raise ValueError(f"Campaign ledger is missing at {ledger}")
    db = sqlite3.connect(ledger, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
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


# The candidate must still contribute to at least one live quota.
ELIGIBLE = """
EXISTS (
    SELECT 1 FROM members m
    JOIN buckets b ON b.id=m.bucket
    JOIN availability a ON a.bucket=m.bucket AND a.family=m.family
    WHERE m.request=r.id AND b.available<b.quota
        AND a.pending>0 AND COALESCE(a.tokens,1)>0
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


def record_group(db, entries, tokenizer, state, *, batch=None):
    """Tokenize eligible rows together and commit them alongside their claims."""
    verified = iter(
        tokenize_responses(
            tokenizer,
            [
                (row, payload, max_context(db, rid))
                for rid, row, payload, _ in entries
                if payload
            ],
        )
    )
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
        disposition, tokens, length, packed = error, 0, 0, None
    else:
        disposition, encoded = (
            prepared
            if prepared is not None
            else tokenize_response(tokenizer, row, payload, max_context(db, request_id))
        )
        if encoded:
            ids, _, tokens = encoded
            length = len(ids)
            packed = array("I", ids).tobytes()
        else:
            tokens, length, packed = 0, 0, None
    updated = db.execute(
        "UPDATE requests SET state=?,payload=?,encoded=?,disposition=?,"
        "completed=?,verified=? WHERE id=? AND state=? AND batch IS ?",
        (
            "done" if payload else failure_state,
            canonical(payload) if payload else None,
            packed,
            disposition,
            time.time(),
            tokens,
            request_id,
            state,
            batch,
        ),
    )
    if not updated.rowcount:
        return False
    db.execute("DELETE FROM reserve_queue WHERE request=?", (request_id,))
    # A request can be shared by multiple recipes with different context limits.
    for member in db.execute(
        "SELECT bucket,family,MIN(context) AS context,COUNT(*) AS n "
        "FROM members WHERE request=? GROUP BY bucket,family",
        (request_id,),
    ).fetchall():
        count = tokens if length <= member["context"] else 0
        db.execute(
            "UPDATE availability SET pending=pending-?,"
            "tokens=MIN(COALESCE(tokens,?),?) "
            "WHERE bucket=? AND family=?",
            (member["n"], count, count, member["bucket"], member["family"]),
        )
    return True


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


def prepared_rows(db, name):
    for row, payload, encoded, tokens, count in db.execute(
        "SELECT r.row,r.payload,r.encoded,r.verified,s.tokens FROM snapshot s "
        "JOIN members m ON m.bucket=s.bucket AND m.family=s.family AND m.recipe=? "
        "JOIN requests r ON r.id=m.request ORDER BY m.family",
        (name,),
    ):
        ids = array("I", encoded).tolist()
        labels = [IGNORE] * (len(ids) - tokens) + ids[-tokens:]
        yield json.loads(row), json.loads(payload), (ids, labels, tokens), count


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


def finalize_dataset(path, config, hashes, name):
    with closing(connect(path)) as db:
        spec = get(db, "spec")
        out = path / "datasets" / name
        metadata = {
            "recipe": name,
            "recipe_sha256": spec["recipe_sha256"],
            "split": config["recipes"][name]["split"],
            "campaign_sha256": get(db, "approval"),
            "snapshot_at": get(db, "snapshot_at"),
        }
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
                prepared_rows(db, name),
                None,
                None,
                hashes,
                out,
                spec.get("shard_rows", 4096),
                prepared=True,
            )
        if any(report[key] != value for key, value in metadata.items()):
            raise ValueError(f"Existing output does not belong to snapshot: {out}")
        return identity(report)


def finalize(path, config, hashes):
    path = Path(path)
    # Readers can replay the snapshot while the writer imports late pages.
    with closing(connect(path)) as db:
        spec = get(db, "spec")
    names = sorted(spec["manifests"])
    with ThreadPoolExecutor(
        max_workers=min(len(names), spec.get("finalize_workers", 2))
    ) as pool:
        jobs = {
            name: pool.submit(finalize_dataset, path, config, hashes, name)
            for name in names
        }
        receipts = {name: future.result() for name, future in jobs.items()}
    finished = time.time()
    write_json(
        path / "finalization.tmp", {"finished_at": finished, "datasets": receipts}
    )
    (path / "finalization.tmp").replace(path / "finalization.json")
    return finished
