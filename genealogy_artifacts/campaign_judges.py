"""Move archived campaign receipts through the Decisions queue."""

import json

from . import judge_queue
from .campaign_store import Verified, store_verified
from .judge_policy import (
    campaign_reference_key,
    disposition,
    evidence,
    policy_hash,
    reference_evidence,
)
from .math_scoring import extracted_math_answer
from .recipe import identity

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_judgments (
    request TEXT PRIMARY KEY, judgment TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS judge_requests ON request_judgments(judgment);
"""


def initialize(db):
    judge_queue.initialize(db)
    db.executescript(SCHEMA)


def stage(db, policy, digest):
    # This transaction starts after the receipt and preliminary encoding commit.
    with db:
        requests = db.execute(
            "SELECT id,row,payload FROM requests WHERE state='judge_wait' LIMIT 256"
        ).fetchall()
        for rid, prompt, payload in requests:
            row, response = json.loads(prompt), json.loads(payload)
            kind = row["judge_kind"]
            revision, reference = row["reference_revision"], row["reference_final"]
            if kind == "math":
                revision, reference = reference_evidence(
                    revision,
                    reference,
                    row.get("reference_correction"),
                    campaign_reference_key(row),
                )
            final = response["final"]
            extracted = None
            if kind == "math":
                extracted = extracted_math_answer(
                    final, structured=row["response_format"] != "native"
                )
            data = evidence(
                kind,
                row.get("messages") or [{"role": "user", "content": row["question"]}],
                response.get("raw_final_channel") or final,
                reference,
                extracted=extracted,
                reasoning=response.get("native_reasoning")
                or response.get("visible_reasoning"),
            )
            key = judge_queue.enqueue(
                db,
                policy,
                kind,
                identity(response.get("raw_teacher_receipt", response)),
                revision,
                data,
                digest=digest,
            )
            db.execute("INSERT INTO request_judgments VALUES (?,?)", (rid, key))
            db.execute("UPDATE requests SET state='judge_queued' WHERE id=?", (rid,))
    return len(requests)


def apply(db, policy):
    with db:
        rows = db.execute(
            "SELECT r.id,r.batch,r.encoded,r.verified,j.kind,j.outcome "
            "FROM requests r JOIN request_judgments q ON q.request=r.id "
            "JOIN judgments j ON j.id=q.judgment "
            "WHERE r.state='judge_queued' AND j.state='done' LIMIT 256"
        ).fetchall()
        for rid, batch, encoded, tokens, kind, outcome in rows:
            status = disposition(policy, kind, json.loads(outcome))
            checked = (
                Verified(status, encoded, len(encoded) // 4, tokens)
                if status == "accepted"
                else Verified(status, None, 0, 0)
            )
            store_verified(db, rid, None, checked, "judge_queued", batch=batch)
    return len(rows)


class CampaignJudges:
    def __init__(self, db, policy):
        self.db, self.policy = db, policy
        self.digest = policy_hash(policy)
        self.dispatcher = judge_queue.Dispatcher(db, policy)

    def tick(self, *, dispatch):
        more = stage(self.db, self.policy, self.digest) == 256
        self.dispatcher.tick(dispatch=dispatch)
        return apply(self.db, self.policy) == 256 or more

    def close(self):
        self.dispatcher.close()
        while self.tick(dispatch=False):
            pass
