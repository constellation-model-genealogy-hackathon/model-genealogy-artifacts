"""Stage Decisions work from committed text-pilot teacher receipts."""

import json
import os
import sqlite3
from contextlib import closing

from . import judge_queue
from .campaign import writer
from .judge_policy import (
    disposition,
    evidence,
    judge_key,
    policy_hash,
    reference_evidence,
    reference_key,
)
from .recipe import checksum, identity, read_json, require_approval
from .responses import provider_reasoning
from .text_cost_pilot import grade, tokenizer_for

ROUTED = {
    "math": {"ungradable", "verifier_rejection"},
    "if": {"format_usable"},
    "reasoning": {"format_usable"},
}


def case_for_policy(case, policy):
    if case["kind"] != "math":
        return case
    if not policy.get("corrections"):
        return case
    key = reference_key(
        case["dataset"], case["revision"], case["row"].split(":", 1)[0], case["family"]
    )
    correction = policy["corrections"].get(key)
    revision, reference = reference_evidence(
        case["revision"],
        case["reference"],
        correction,
        key,
    )
    return {**case, "reference": reference, "revision": revision}


def candidate(case, receipt, result):
    kind = case["kind"]
    if result["status"] not in ROUTED[kind]:
        return None
    body = receipt["body"]
    msg = body["choices"][0]["message"]
    native = provider_reasoning(msg)
    data = evidence(
        kind,
        case["messages"],
        msg["content"],
        case["reference"],
        extracted=result.get("extracted_final"),
        reasoning=native,
    )
    return kind, identity(body), case["revision"], data


def read_policy(manifest, path):
    policy = read_json(path) if path else manifest.get("judge_policy")
    if path and "judge_policy" in manifest and manifest["judge_policy"] != policy:
        raise ValueError("Judge policy differs from the pinned pilot policy")
    if policy is not None:
        policy_hash(policy)
        if (
            not {case["kind"] for case in manifest["cases"]}
            <= policy["datasets"].keys()
        ):
            raise ValueError("Judge policy does not cover the text pilot datasets")
    return policy


def judge_path(manifest_path):
    return manifest_path.parent / "judgments.sqlite3"


def outcome(db, policy, digest, case, receipt, result):
    args = candidate(case, receipt, result)
    if args is None:
        return None, None
    key = judge_key(*args, digest)
    record = judge_queue.lookup(db, key) if db is not None else None
    status = disposition(
        policy,
        case["kind"],
        record["outcome"] if record and record["state"] == "done" else None,
    )
    return record, status


def stage_quote(
    repo,
    manifest_path,
    policy_path=None,
    *,
    approved_quote_sha256=None,
    seconds=300,
):
    manifest = read_json(manifest_path)
    policy = read_policy(manifest, policy_path)
    if policy is None:
        raise ValueError("Provide a versioned judge policy")
    digest = policy_hash(policy)
    tokenizer, hashes = tokenizer_for(repo)
    if hashes != manifest["tokenizer_hashes"]:
        raise ValueError("Tokenizer differs from the approved manifest")
    path = judge_path(manifest_path)
    with writer(manifest_path.parent), closing(judge_queue.connect(path)) as queue:
        teacher_path = manifest_path.parent / "ledger.sqlite3"
        with closing(
            sqlite3.connect(teacher_path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            (recorded,) = db.execute(
                "SELECT value FROM meta WHERE key='manifest'"
            ).fetchone()
            require_approval(checksum(manifest_path), recorded)
            receipts = {
                rid: json.loads(raw)
                for rid, raw in db.execute(
                    "SELECT id,receipt FROM requests WHERE receipt IS NOT NULL"
                )
            }
        with queue:
            for original in manifest["cases"]:
                receipt = receipts.get(original["id"])
                if receipt is None:
                    continue
                case = case_for_policy(original, policy)
                result = grade(
                    case, receipt, manifest["routes"][case["teacher"]], tokenizer
                )
                if prepared := candidate(case, receipt, result):
                    judge_queue.enqueue(queue, policy, *prepared, digest=digest)
        groups = dict(
            queue.execute(
                "SELECT kind,COUNT(*) FROM judgments WHERE policy=? GROUP BY kind",
                (digest,),
            )
        )
        upper = queue.execute(
            "SELECT COALESCE(SUM(bound),0) FROM judgments WHERE policy=?", (digest,)
        ).fetchone()[0]
        quote = {
            "policy_sha256": digest,
            "manifest_sha256": checksum(manifest_path),
            "requests": groups,
            "judgments_sha256": identity(
                [
                    row[0]
                    for row in queue.execute(
                        "SELECT id FROM judgments WHERE policy=? ORDER BY id", (digest,)
                    )
                ]
            ),
            "max_usd": min(upper, policy["max_usd"]),
            "max_calls": policy["max_calls"],
        }
        quote_digest = identity(quote)
        if approved_quote_sha256:
            require_approval(quote_digest, approved_quote_sha256)
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("Missing OPENAI_API_KEY")
            if seconds <= 0:
                raise ValueError("Set a positive dispatch window")
            quote["decisions"] = judge_queue.run_available(
                path, policy, seconds=seconds
            )
        return {**quote, "quote_sha256": quote_digest}


def judge(args):
    quote = stage_quote(
        args.repo,
        args.manifest,
        args.judge_policy,
        approved_quote_sha256=args.approved_quote_sha256,
        seconds=args.seconds,
    )
    print(json.dumps(quote, indent=2))
