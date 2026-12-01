"""Account for the text-pilot strata and add measured agentic pairs."""

import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
from statistics import median

from .judge_policy import policy_hash, summarize_judges
from .recipe import canonical, checksum, identity, read_json, require_approval
from .responses import provider_reasoning
from .text_cost_pilot import (
    CONTEXTS,
    grade,
    jsonl,
    legacy_json,
    new_json,
    tokenizer_for,
)
from .text_pilot_judges import case_for_policy, judge_path, outcome, read_policy

USABLE = {"math_verified", "format_usable"}
AGENTIC_DATASETS = {
    "dolci": "Dolci Instruct Tool Use",
    "scienceworld": "ScienceWorld",
}


def receipt_cost(receipt, route):
    usage = (receipt.get("body") or {}).get("usage") or {}
    if usage.get("cost") is not None:
        return Decimal(str(usage["cost"])), "reported"
    if receipt.get("status") in {"route_failure", "batch_row_failure"}:
        return Decimal(0), "request_rejected"
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        cost = usage["prompt_tokens"] * Decimal(route["input_price"]) + usage[
            "completion_tokens"
        ] * Decimal(route["output_price"])
        return cost, "pinned_token_rates"
    return None, "unreconciled"


def score_cases(manifest, receipts, tokenizer, math_review, *, policy=None, queue=None):
    by_pool = defaultdict(list)
    used_reviews = set()
    digest = policy_hash(policy) if policy is not None else None
    for original in manifest["cases"]:
        case = case_for_policy(original, policy) if policy is not None else original
        rid = case["id"]
        route = manifest["routes"][case["teacher"]]
        receipt = receipts.get(rid, {"status": "not_dispatched"})
        result = grade(case, receipt, route, tokenizer)
        if rid in math_review:
            audit_status = (
                result
                if case == original
                else grade(original, receipt, route, tokenizer)
            )["status"]
            if case["kind"] != "math" or audit_status not in {
                "verifier_rejection",
                "ungradable",
            }:
                raise ValueError(f"Math audit requires a deterministic non-pass: {rid}")
            result["math_audit"] = math_review[rid]
            used_reviews.add(rid)
        judge_record, judge_status = (None, None)
        if policy is not None:
            judge_record, judge_status = outcome(
                queue, policy, digest, case, receipt, result
            )
        if result.get("math_audit") == "bad_reference" and (
            policy is None or case["revision"] == original["revision"]
        ):
            judge_status = "reference_issue"
        result.update(
            accepted=(
                result["status"] == "math_verified"
                and judge_status != "reference_issue"
            )
            or judge_status == "accepted",
            judge=judge_record,
            judge_disposition=judge_status,
        )
        cost, billing = receipt_cost(receipt, route)
        usage = (receipt.get("body") or {}).get("usage") or {}
        result.update(
            id=rid,
            stratum=case["stratum"],
            billing=billing,
            cost=cost,
            canary=case["canary"],
            target_tokens=case["target_tokens"],
            seconds=receipt.get("seconds"),
            input_tokens=usage.get("prompt_tokens") or 0,
            output_tokens=usage.get("completion_tokens") or 0,
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )
            or 0,
            rate_limit_retries=receipt.get("rate_limit_retries", 0),
        )
        if result["status"] == "format_usable":
            msg = receipt["body"]["choices"][0]["message"]["content"]
            final = json.loads(msg)["final"] if legacy_json(case) else msg
            result["audit"] = {
                "id": rid,
                "kind": case["kind"],
                "messages": case["messages"],
                "reference": case["reference"],
                "final": final,
            }
        by_pool[case["pool"]].append(result)
    if used_reviews != math_review.keys():
        raise ValueError("Math audit includes an unknown request ID")
    return by_pool


def allocate_batch_cost(grouped, receipts, jobs):
    by_wave = defaultdict(list)
    for group in grouped.values():
        for row in group:
            if wave := receipts.get(row["id"], {}).get("wave"):
                by_wave[wave].append(row)
    for wave, meta in jobs.items():
        total = (meta.get("usage") or {}).get("cost")
        rows = by_wave[wave]
        if total is None or not rows or any(r["cost"] is None for r in rows):
            continue
        base = sum(r["cost"] for r in rows)
        if base:
            for row in rows:
                row["cost"] *= Decimal(str(total)) / base
                row["billing"] = "settled_batch_total_allocated_by_usage"


def audit_packet(rows):
    chosen = []
    for stratum in range(1, 5):
        eligible = sorted(
            (r["audit"] for r in rows if r["stratum"] == stratum and "audit" in r),
            key=lambda r: r["id"],
        )
        chosen.extend(eligible[:2])
    return chosen


def semantic_tokens(rows, reviewed, selected):
    total = Decimal(0)
    for stratum in range(1, 5):
        usable = [
            r
            for r in rows
            if r["stratum"] == stratum and r["status"] == "format_usable"
        ]
        if not usable:
            continue
        audit = [r for r in usable if r["id"] in selected]
        if any(r["id"] not in reviewed for r in audit) or not audit:
            return None
        passed = sum(
            r["supervised_tokens"] for r in audit if reviewed[r["id"]] == "pass"
        )
        total += (
            Decimal(passed)
            * sum(r["supervised_tokens"] for r in usable)
            / sum(r["supervised_tokens"] for r in audit)
        )
    return total


def admitted(row, *, judged):
    return row["accepted"] if judged else row["status"] in USABLE


def cost_interval(rows, tokens_needed, *, judged=False):
    groups = [[r for r in rows if r["stratum"] == s] for s in range(1, 5)]
    rng = random.Random(19)
    results = []
    for _ in range(600):
        sample = [r for group in groups for r in rng.choices(group, k=len(group))]
        retained = sum(
            r.get("supervised_tokens", 0) for r in sample if admitted(r, judged=judged)
        )
        if retained:
            results.append(
                float(sum(r["cost"] for r in sample) * tokens_needed / retained)
            )
    results.sort()
    if not results:
        return None
    return {
        "lower_usd": round(results[int((len(results) - 1) * 0.025)], 2),
        "upper_usd": round(results[int((len(results) - 1) * 0.975)], 2),
        "zero_yield_fraction": (600 - len(results)) / 600,
    }


def context_yield(rows, context, *, judged=False):
    retained = [
        row
        for row in rows
        if admitted(row, judged=judged) and row["sequence_tokens"] <= context
    ]
    return {
        "rows": len(retained),
        "tokens": sum(row["supervised_tokens"] for row in retained),
    }


def summarize(pool, rows, reviewed, packet, *, judged=False, collection_window=None):
    statuses = Counter(r["status"] for r in rows)
    canaries = [r for r in rows if r["canary"]]
    approved = all(
        r["status"] in USABLE | {"verifier_rejection", "ungradable", "over_context"}
        for r in canaries
    ) and any(r["status"] in USABLE for r in canaries)
    seen = sum(r["status"] != "not_dispatched" for r in rows)
    target = rows[0]["target_tokens"]
    retained = sum(
        r.get("supervised_tokens", 0) for r in rows if admitted(r, judged=judged)
    )
    billed = sum(r["cost"] for r in rows if r["cost"] is not None)
    semantic = semantic_tokens(rows, reviewed, {r["id"] for r in packet})
    latencies = [r["seconds"] for r in rows if r["seconds"] is not None]
    output = {
        "pool": pool,
        "target_tokens": target,
        "planned": len(rows),
        "attempted": seen,
        "status": dict(statuses),
        "canaries_passed": approved,
        "priced_receipts": sum(r["cost"] is not None for r in rows),
        "measured_or_token_rate_usd": str(billed),
        "retained_tokens": retained,
        "billed_input_tokens": sum(r["input_tokens"] for r in rows),
        "billed_output_tokens": sum(r["output_tokens"] for r in rows),
        "provider_reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
        "rate_limit_retries": sum(r["rate_limit_retries"] for r in rows),
        "math_audit_recoveries": dict(
            Counter(r["math_audit"] for r in rows if "math_audit" in r)
        ),
        "median_live_seconds": round(median(latencies), 2) if latencies else None,
        "native_reasoning_returns": sum(
            bool(r.get("native_reasoning_returned")) for r in rows
        ),
        "sampled_semantic_verdicts": dict(
            Counter(reviewed[item["id"]] for item in packet if item["id"] in reviewed)
        ),
        "yield_by_context": {
            str(context): context_yield(rows, context, judged=judged)
            for context in CONTEXTS
        },
        "projection_usd": None,
        "semantic_projection_usd": None,
    }
    if (
        approved
        and seen == len(rows)
        and retained
        and all(r["cost"] is not None for r in rows)
    ):
        output["usd_per_million_retained"] = round(
            float(billed * 1_000_000 / retained), 2
        )
        output["projection_usd"] = round(float(billed * target / retained), 2)
        output["sample_interval_95"] = cost_interval(rows, target, judged=judged)
        if semantic and not pool.endswith("/math"):
            output["semantic_projection_usd"] = round(
                float(billed * target / semantic), 2
            )
    if judged:
        accepted = retained
        pieces = {r["judge"]["id"]: r["judge"] for r in rows if r.get("judge")}
        elapsed = None
        if collection_window:
            start, end = collection_window
            end = (
                max(end, *(r.get("completed") or 0 for r in pieces.values()))
                if pieces
                else end
            )
            elapsed = end - start if end > start else None
        metrics = summarize_judges(pieces.values(), accepted, elapsed)
        metrics["not_queued"] = sum(
            r.get("judge_disposition") == "judge_unresolved" and not r.get("judge")
            for r in rows
        )
        metrics["backlog"] += metrics["not_queued"]
        output["judges"] = metrics
        output["qualified_projection"] = True
        output["projection_usd"] = (
            round(float(billed * target / accepted), 2)
            if accepted
            and seen == len(rows)
            and all(r["cost"] is not None for r in rows)
            else None
        )
        output["projected_direct_judge_usd"] = (
            round(metrics["judge_usd"] * target / accepted, 2)
            if output["projection_usd"] is not None
            and metrics["backlog"] == 0
            and metrics["unpriced"] == 0
            else None
        )
        output["semantic_projection_usd"] = None
        output["known_cost_usd_per_accepted_token"] = (
            (float(billed) + metrics["judge_usd"]) / accepted if accepted else None
        )
    return output


def combine(pools, workbook, agentic):
    """Keep the workbook's allowances explicit for pairs awaiting receipts."""
    estimates = {p["pool"]: p for p in pools}
    observations = {}
    for row in agentic:
        if (
            row["qualified"] is not True
            or row["student_tokens"] <= 0
            or row["attempted"] < 2
        ):
            continue
        key = row["teacher"], row["dataset"]
        if key in observations or Decimal(str(row["billed_usd"])) < 0:
            raise ValueError("Invalid agentic cost input")
        observations[key] = row
    result = []
    for pair in workbook["pairs"]:
        key = pair["teacher"], pair["dataset"]
        target = pair["estimated_accepted_tokens"]
        pool = estimates.get(f"{key[0]}/{pair['domain']}", {})
        projection = pool.get("semantic_projection_usd")
        basis = "text_semantic_audit"
        if projection is None:
            projection = pool.get("projection_usd")
            basis = (
                "text_math_verified"
                if pair["domain"] == "math"
                else "text_format_usable"
            )
        if pool.get("qualified_projection"):
            basis = "text_qualified_admission"
        if pair["domain"] == "agentic" and (obs := observations.get(key)):
            projection = float(
                Decimal(str(obs["billed_usd"])) * target / obs["student_tokens"]
            )
            basis = "verified_agentic_pilot"
        if projection is None:
            projection = pair["estimated_inference_usd"]
            if key[0] == "medium":
                projection /= 2
            basis = "workbook_allowance_batch_rates"
        result.append(
            {
                **pair,
                "projection_usd": round(projection, 2),
                "basis": basis,
                "projected_direct_judge_usd": pool.get("projected_direct_judge_usd"),
            }
        )
    categorized = defaultdict(Decimal)
    for row in result:
        categorized[row["basis"]] += Decimal(str(row["projection_usd"]))
    total = sum(categorized.values())
    fee = total * Decimal(str(workbook["budget"]["credit_fee_rate"]))
    direct = sum(Decimal(str(row["projected_direct_judge_usd"] or 0)) for row in result)
    return {
        "pairs": result,
        "projected_inference_usd_by_basis": {k: str(v) for k, v in categorized.items()},
        "projected_inference_usd": str(round(total, 2)),
        "credit_purchase_fee_usd": str(round(fee, 2)),
        "total_with_workbook_credit_fee_usd": str(round(total + fee, 2)),
        "projected_direct_judge_usd_priced_pairs": str(round(direct, 2)),
        "combined_priced_estimate_usd": str(round(total + fee + direct, 2)),
        "judge_projection_missing_pairs": [
            [row["teacher"], row["dataset"]]
            for row in result
            if (pool := estimates.get(f"{row['teacher']}/{row['domain']}", {}))
            and pool.get("qualified_projection")
            and row["projected_direct_judge_usd"] is None
        ],
    }


def archive_record(raw, **fields):
    choices = raw.get("choices") if isinstance(raw, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    message = message if isinstance(message, dict) else {}
    return {
        **fields,
        "content": message.get("content"),
        "native_reasoning": provider_reasoning(message),
    }


def archive_rows(manifest, receipts, grouped, reviewed, agentic_ledger=None):
    cases = {case["id"]: case for case in manifest["cases"]}
    for pool, rows in grouped.items():
        for scored in rows:
            rid, status = scored["id"], scored["status"]
            receipt = receipts.get(rid)
            if receipt is None:
                continue
            case = cases[rid]
            verdict = reviewed.get(rid)
            yield archive_record(
                receipt.get("body"),
                id=rid,
                pool=pool,
                kind=case["kind"],
                messages=case["messages"],
                accepted=scored.get("accepted", status == "math_verified"),
                judge=scored.get("judge"),
                judge_disposition=scored.get("judge_disposition"),
                status=status,
                semantic_verdict=verdict,
                receipt=receipt,
            )
    if agentic_ledger is not None:
        yield from agentic_archive_rows(agentic_ledger)


def agentic_archive_rows(path):
    from .agentic.ledger import read_events

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        spec = json.loads(db.execute("SELECT spec FROM config").fetchone()[0])
        if spec["mode"] != "canary":
            raise ValueError("The response archive requires live agentic receipts")
        for eid, teacher, source in db.execute(
            "SELECT id,teacher,source FROM episodes"
        ):
            events = read_events(db, eid)
            verdict = events[-1][1] if events and events[-1][0] == "verdict" else None
            accepted = verdict is not None and verdict["success"] is True
            replies = {
                receipt["id"]: receipt
                for kind, receipt, _ in events
                if kind in {"receipt", "settlement"} and receipt.get("raw") is not None
            }
            status = (
                "episode_verified"
                if accepted
                else ("episode_rejected" if verdict is not None else "episode_pending")
            )
            for rid, receipt in replies.items():
                yield archive_record(
                    receipt["raw"],
                    id=rid,
                    episode_id=eid,
                    pool=f"{teacher}/{source}",
                    kind="agentic",
                    accepted=accepted,
                    status=status,
                    episode_verdict=verdict,
                    receipt=receipt,
                )


def agentic_cost(args):
    from .agentic.ledger import read_events, spending, unsettled_requests

    frozen = read_json(args.frozen / "freeze.json")
    if frozen["mode"] != "canary":
        raise ValueError("The estimate requires live canary receipts")
    require_approval(
        checksum(args.frozen / "trajectories.jsonl"), frozen["trajectories_sha256"]
    )
    results = {}
    with closing(
        sqlite3.connect(args.ledger.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        spec = json.loads(db.execute("SELECT spec FROM config").fetchone()[0])
        require_approval(identity(spec), frozen["spec_sha256"])
        if spec["mode"] != "canary" or any(unsettled_requests(db)):
            raise ValueError("All live agentic receipts must be reconciled")
        for eid, teacher, source in db.execute(
            "SELECT id,teacher,source FROM episodes WHERE partition='primary'"
        ):
            row = results.setdefault(
                (teacher, source),
                {
                    "attempted": 0,
                    "verified_episodes": 0,
                    "model_calls": 0,
                    "billed_usd": Decimal(0),
                },
            )
            history = read_events(db, eid)
            calls = sum(kind in {"receipt", "settlement"} for kind, _, _ in history)
            if not calls or history[-1][0] != "verdict":
                continue
            row["attempted"] += 1
            row["verified_episodes"] += history[-1][1]["success"]
            row["model_calls"] += calls
            row["billed_usd"] += spending(db, eid)
    with args.out.open("x", encoding="utf-8") as output:
        for (teacher, source), row in sorted(results.items()):
            view = frozen["views"][f"apertus-8b-{teacher}"]
            labels = view["tokens_by_pair"].get(f"{teacher}/{source}", 0)
            output.write(
                canonical(
                    {
                        **row,
                        "teacher": teacher,
                        "dataset": AGENTIC_DATASETS[source],
                        "student_tokens": labels,
                        "billed_usd": str(row["billed_usd"]),
                        "qualified": row["attempted"] >= 2 and labels > 0,
                        "spec_sha256": frozen["spec_sha256"],
                        "view_sha256": view["recipe_sha256"],
                    }
                )
                + "\n"
            )


def report(args):
    manifest = read_json(args.manifest)
    digest = checksum(args.manifest)
    workbook = read_json(args.workbook)
    require_approval(manifest["workbook_sha256"], workbook["sheet_sha256"])
    tokenizer, hashes = tokenizer_for(args.repo)
    if hashes != manifest["tokenizer_hashes"]:
        raise ValueError("Tokenizer differs from the approved manifest")
    ledger = args.manifest.parent / "ledger.sqlite3"
    with closing(
        sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        metadata = dict(db.execute("SELECT key,value FROM meta"))
        require_approval(digest, metadata["manifest"])
        receipts = {
            rid: json.loads(body)
            if body is not None
            else {"status": "pending_or_ambiguous"}
            for rid, body in db.execute("SELECT id,receipt FROM requests")
        }
        jobs = {
            wave: json.loads(meta)
            for wave, meta in db.execute(
                "SELECT wave,terminal FROM batches WHERE terminal IS NOT NULL"
            )
        }
    math_review = {}
    if args.math_audit:
        for line in jsonl(args.math_audit):
            rid, verdict = line["id"], line["verdict"]
            if rid in math_review or verdict not in {
                "equivalent_final",
                "bad_reference",
            }:
                raise ValueError(f"Invalid or duplicate math audit entry {rid}")
            math_review[rid] = verdict
    policy = read_policy(manifest, args.judge_policy)
    path = judge_path(args.manifest)
    if policy is not None and path.is_file():
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as queue:
            queue.row_factory = sqlite3.Row
            rows = score_cases(
                manifest, receipts, tokenizer, math_review, policy=policy, queue=queue
            )
    else:
        rows = score_cases(manifest, receipts, tokenizer, math_review, policy=policy)
    allocate_batch_cost(rows, receipts, jobs)
    packets = {pool: audit_packet(replies) for pool, replies in rows.items()}
    admitted = {r["id"] for packet in packets.values() for r in packet}
    reviewed = {}
    if args.audit:
        for line in jsonl(args.audit):
            rid, verdict = line["id"], line["verdict"]
            if (
                rid not in admitted
                or rid in reviewed
                or verdict not in {"pass", "fail", "ungradable"}
            ):
                raise ValueError(f"Invalid or duplicate audit entry {rid}")
            reviewed[rid] = verdict
    window = (
        (
            json.loads(metadata["collection_started_at"]),
            json.loads(metadata["collection_finished_at"]),
        )
        if {"collection_finished_at", "collection_started_at"} <= metadata.keys()
        else None
    )
    summaries = [
        summarize(
            pool,
            group,
            reviewed,
            packets[pool],
            judged=policy is not None,
            collection_window=window,
        )
        for pool, group in sorted(rows.items())
    ]
    args.out.mkdir(mode=0o700)
    with (args.out / "responses.jsonl").open("x", encoding="utf-8") as output:
        for record in archive_rows(
            manifest, receipts, rows, reviewed, args.agentic_ledger
        ):
            output.write(canonical(record) + "\n")
    new_json(
        args.out / "audit-packet.json",
        sorted(
            (row for packet in packets.values() for row in packet),
            key=lambda r: r["id"],
        ),
    )
    new_json(
        args.out / "scored.json",
        {
            pool: [
                {
                    k: str(v) if isinstance(v, Decimal) else v
                    for k, v in row.items()
                    if k != "audit"
                }
                for row in group
            ]
            for pool, group in rows.items()
        },
    )
    new_json(
        args.out / "estimate.json",
        {
            "manifest_sha256": digest,
            "pools": summaries,
            "account_usage": {
                k: json.loads(metadata[k])
                for k in ("usage_before", "usage_after")
                if k in metadata
            },
            "combined": combine(
                summaries, workbook, jsonl(args.agentic) if args.agentic else []
            ),
        },
    )
    for row in summaries:
        print(row["pool"], row["attempted"], row["status"], row["projection_usd"])
