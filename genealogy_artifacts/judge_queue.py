"""Restartable, bounded Decisions requests. Ambiguous sends require reconciliation."""

import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import requests

from .campaign_transport import retry_after
from .judge_policy import (
    MAX_BODY_BYTES,
    decision_body,
    input_bound,
    judge_key,
    luna_bound_usd,
    luna_cost,
    parse_decision,
    policy_hash,
)
from .recipe import canonical

ENDPOINT = "https://api.openai.com/v1/decisions"
SCHEMA = """
CREATE TABLE IF NOT EXISTS judgments (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, policy TEXT NOT NULL,
    response_hash TEXT NOT NULL, revision TEXT NOT NULL, body TEXT NOT NULL,
    bound REAL NOT NULL, state TEXT NOT NULL DEFAULT 'ready',
    attempts INTEGER NOT NULL DEFAULT 0, available REAL NOT NULL DEFAULT 0,
    created REAL NOT NULL, completed REAL, receipt TEXT, outcome TEXT,
    usage TEXT, cost_usd REAL, seconds REAL
);
CREATE INDEX IF NOT EXISTS judge_ready ON judgments(policy,state,available,id);
CREATE TABLE IF NOT EXISTS judge_budget (
    policy TEXT PRIMARY KEY, calls INTEGER NOT NULL DEFAULT 0,
    usd REAL NOT NULL DEFAULT 0
);
CREATE TRIGGER IF NOT EXISTS update_judge_budget_v2
AFTER UPDATE OF state,attempts,cost_usd ON judgments
BEGIN
    INSERT INTO judge_budget(policy,calls,usd) VALUES (NEW.policy,0,0)
    ON CONFLICT(policy) DO NOTHING;
    UPDATE judge_budget
    SET calls=calls + NEW.attempts - OLD.attempts,
        usd=usd + CASE WHEN NEW.attempts>0 AND NEW.state!='ready'
                       THEN CASE WHEN NEW.state IN ('in_flight','ambiguous')
                                 THEN NEW.bound
                                 ELSE COALESCE(NEW.cost_usd, NEW.bound) END
                       ELSE 0 END
                - CASE WHEN OLD.attempts>0 AND OLD.state!='ready'
                       THEN CASE WHEN OLD.state IN ('in_flight','ambiguous')
                                 THEN OLD.bound
                                 ELSE COALESCE(OLD.cost_usd, OLD.bound) END
                       ELSE 0 END
    WHERE policy=NEW.policy;
END;

"""


def connect(path):
    db = sqlite3.connect(Path(path), timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    initialize(db)
    return db


def initialize(db):
    db.executescript(SCHEMA)
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='update_judge_budget'"
    ).fetchone():
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DROP TRIGGER update_judge_budget")
            rows = db.execute("SELECT id,body FROM judgments")
            for key, body in rows:
                db.execute(
                    "UPDATE judgments SET bound=? WHERE id=?",
                    (luna_bound_usd(input_bound(json.loads(body))), key),
                )
            db.execute("DELETE FROM judge_budget")
            db.execute(
                "INSERT INTO judge_budget SELECT policy,SUM(attempts),SUM(CASE "
                "WHEN attempts=0 OR state='ready' THEN 0 "
                "WHEN state IN ('in_flight','ambiguous') THEN bound "
                "ELSE COALESCE(cost_usd,bound) END) FROM judgments GROUP BY policy"
            )


def enqueue(db, policy, kind, response_hash, revision, data, *, digest=None):
    digest = digest or policy_hash(policy)
    key = judge_key(kind, response_hash, revision, data, digest)
    body = decision_body(kind, data)
    bound = input_bound(body)
    oversized = bound > MAX_BODY_BYTES
    db.execute(
        "INSERT OR IGNORE INTO judgments("
        "id,kind,policy,response_hash,revision,body,bound,state,created,outcome)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            key,
            kind,
            digest,
            response_hash,
            revision,
            canonical(body),
            luna_bound_usd(bound),
            "done" if oversized else "ready",
            time.time(),
            canonical("judge_input_too_large") if oversized else None,
        ),
    )
    return key


def lookup(db, key):
    row = db.execute(
        "SELECT id,state,receipt,outcome,usage,cost_usd,seconds,completed,policy,"
        "response_hash,revision FROM judgments WHERE id=?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    record = dict(row)
    for field in ("receipt", "outcome", "usage"):
        if record[field] is not None:
            record[field] = json.loads(record[field])
    return record


def request(row, *, post=requests.post):
    start = time.monotonic()
    try:
        with post(
            ENDPOINT,
            data=row["body"].encode(),
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
                "X-Client-Request-Id": row["id"],
            },
            timeout=(5, 30),
        ) as response:
            try:
                body = response.json()
            except ValueError:
                body = response.text
            receipt = {
                "http": response.status_code,
                "request_id": response.headers.get("x-request-id"),
                "body": body,
            }
            if response.status_code == 429:
                return (
                    "rate_limit",
                    receipt,
                    retry_after(response, 2),
                    time.monotonic() - start,
                )
            state = (
                "done"
                if response.ok or response.status_code in {400, 413, 422}
                else "ambiguous"
            )
            return state, receipt, 0, time.monotonic() - start
    except requests.RequestException as error:
        return "ambiguous", {"error": type(error).__name__}, 0, time.monotonic() - start


def settle(db, row, result):
    state, receipt, delay, seconds = result
    raw = receipt.get("body")
    if state == "rate_limit":
        state = "ready" if row["attempts"] < 4 else "done"
        outcome, cost = "judge_rate_limited", 0
    elif state == "done":
        outcome = (
            parse_decision(row["kind"], raw)
            if receipt["http"] == 200
            else "judge_http_error"
        )
        cost = luna_cost(raw) if receipt["http"] == 200 else 0
    else:
        outcome, cost = "judge_unresolved", None
    db.execute(
        "UPDATE judgments SET state=?,available=?,completed=?,receipt=?,outcome=?,"
        "usage=?,cost_usd=?,seconds=? WHERE id=? AND state='in_flight'",
        (
            state,
            time.time() + delay,
            time.time() if state == "done" else None,
            canonical(receipt),
            canonical(outcome),
            canonical(raw.get("usage")) if isinstance(raw, dict) else None,
            cost,
            seconds,
            row["id"],
        ),
    )


class Dispatcher:
    def __init__(self, db, policy, *, send=None):
        self.db, self.policy, self.send = db, policy, send or request
        self.digest = policy_hash(policy)
        self.futures = {}
        self.cooldown = 0
        self.pool = ThreadPoolExecutor(max_workers=policy["workers"])
        with db:
            db.execute(
                "UPDATE judgments SET state='ambiguous',outcome=? "
                "WHERE policy=? AND state='in_flight'",
                (canonical("judge_unresolved"), self.digest),
            )

    def tick(self, *, dispatch=True):
        for future, row in list(self.futures.items()):
            if future.done():
                result = future.result()
                if result[0] == "rate_limit":
                    self.cooldown = max(self.cooldown, time.time() + result[2])
                with self.db:
                    settle(self.db, row, result)
                del self.futures[future]
        slots = self.policy["workers"] - len(self.futures)
        if not dispatch or slots <= 0 or self.cooldown > time.time():
            return
        count, cost = self.db.execute(
            "SELECT calls,usd FROM judge_budget WHERE policy=?",
            (self.digest,),
        ).fetchone() or (0, 0)
        with self.db:
            rows = self.db.execute(
                "SELECT * FROM judgments WHERE policy=? AND state='ready' "
                "AND available<=? "
                "ORDER BY available,created,id LIMIT ?",
                (self.digest, time.time(), slots),
            ).fetchall()
            claimed = []
            for row in rows:
                if (
                    count >= self.policy["max_calls"]
                    or cost + row["bound"] > self.policy["max_usd"]
                ):
                    break
                updated = self.db.execute(
                    "UPDATE judgments SET state='in_flight',attempts=attempts+1,"
                    "cost_usd=NULL "
                    "WHERE id=? AND state='ready'",
                    (row["id"],),
                )
                if updated.rowcount:
                    count += 1
                    cost += row["bound"]
                    claimed.append({**dict(row), "attempts": row["attempts"] + 1})
        for row in claimed:
            self.futures[self.pool.submit(self.send, row)] = row

    def active(self, *, retries=True):
        budget = self.db.execute(
            "SELECT calls FROM judge_budget WHERE policy=?", (self.digest,)
        ).fetchone()
        if budget and budget[0] >= self.policy["max_calls"]:
            return bool(self.futures)
        return (
            bool(self.futures)
            or retries
            and self.db.execute(
                "SELECT 1 FROM judgments WHERE policy=? AND state='ready' "
                "AND attempts>0 AND available>? LIMIT 1",
                (self.digest, time.time()),
            ).fetchone()
            is not None
        )

    def close(self):
        self.pool.shutdown(wait=True)
        self.tick(dispatch=False)


def stats(db, accepted_tokens=0, elapsed_seconds=None):
    row = db.execute(
        "SELECT COUNT(*) AS records,"
        "COALESCE(SUM(state IN ('ready','in_flight','ambiguous')),0) AS backlog,"
        "COALESCE(SUM(state!='ready' AND cost_usd IS NULL),0) AS unpriced,"
        "COALESCE(SUM(cost_usd),0) AS judge_usd,"
        "AVG(seconds) AS mean_latency_seconds FROM judgments"
    ).fetchone()
    return {
        **dict(row),
        "accepted_tokens": accepted_tokens,
        "accepted_tokens_per_second": accepted_tokens / elapsed_seconds
        if elapsed_seconds
        else None,
        "judge_usd_per_accepted_token": row["judge_usd"] / accepted_tokens
        if accepted_tokens
        else None,
    }


def run_available(path, policy, *, seconds):
    with closing(connect(path)) as db:
        dispatcher = Dispatcher(db, policy)
        try:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                dispatcher.tick()
                if not dispatcher.futures:
                    waiting = db.execute(
                        "SELECT 1 FROM judgments WHERE policy=? AND state='ready' "
                        "AND attempts>0 AND available>? LIMIT 1",
                        (dispatcher.digest, time.time()),
                    ).fetchone()
                    if not waiting:
                        break
                time.sleep(0.1)
        finally:
            dispatcher.close()
        return stats(db)
