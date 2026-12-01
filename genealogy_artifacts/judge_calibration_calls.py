"""Prepare quotes and run the direct OpenAI calibration calls."""

import json
import math
import os
from collections import Counter
from contextlib import closing
from pathlib import Path

import requests

from . import judge_queue
from .campaign import writer
from .judge_calibration import (
    above,
    index,
    private_review,
    register_qualification,
    split_role,
    validate_luna_results,
    write_jsonl,
)
from .judge_policy import (
    CHOICES,
    CONTRACT,
    RUBRICS,
    UNTRUSTED,
    decision_body,
    input_bound,
    luna_bound_usd,
    policy_hash,
    qualifies,
    summarize_judges,
    verdict_certificate,
)
from .recipe import (
    canonical,
    checksum,
    identity,
    new_directory,
    read_json,
    require_approval,
)
from .text_cost_pilot import jsonl, new_json

ROOT = "https://api.openai.com/v1"
SOL = "gpt-6.2-sol"
SOL_OUTPUT = 4096
TERMINAL = {"completed", "failed", "cancelled", "expired"}


def sol_batch_row(row, max_output_tokens=SOL_OUTPUT):
    kind = row["kind"]
    properties = {
        "verdict": {"type": "string", "enum": CHOICES[kind]},
        "defect_type": {
            "type": "string",
            "enum": [
                "none",
                "incorrect",
                "incomplete",
                "unsupported_reasoning",
                "instruction_violation",
                "ambiguous",
                "reference_issue",
            ],
        },
        "evidence": {"type": "string"},
    }
    return {
        "custom_id": row["id"],
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": SOL,
            "reasoning": {"effort": "high"},
            "max_output_tokens": max_output_tokens,
            "instructions": (
                f"{UNTRUSTED} {RUBRICS[kind]} Give short evidence for the verdict."
            ),
            "input": canonical(row["evidence"]),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "reference_verdict",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                }
            },
        },
    }


def sol_label(row, kind):
    response = row.get("response")
    response = response if isinstance(response, dict) else {}
    raw = response.get("body")
    raw = raw if isinstance(raw, dict) else {}
    label = {
        "id": row["custom_id"],
        "status": "incomplete",
        "verdict": None,
        "usage": raw.get("usage"),
    }
    if raw.get("status") != "completed" or response.get("status_code") != 200:
        return label
    actual_model = raw.get("model", "")
    if not isinstance(actual_model, str) or (
        actual_model != SOL and not actual_model.startswith(SOL + "-")
    ):
        return {**label, "status": "model_mismatch"}
    try:
        content = [
            part
            for output in raw["output"]
            if output.get("type") == "message"
            for part in output.get("content", [])
        ]
        if any(not isinstance(part, dict) for part in content):
            raise ValueError("Invalid Responses content")
        if any(part.get("type") == "refusal" for part in content):
            return {**label, "status": "refusal"}
        (answer,) = [
            json.loads(part["text"])
            for part in content
            if part["type"] == "output_text"
        ]
        properties = sol_batch_row({"id": "", "kind": kind, "evidence": {}})["body"][
            "text"
        ]["format"]["schema"]["properties"]
        if (
            set(answer) == set(properties)
            and answer["verdict"] in CHOICES[kind]
            and answer["defect_type"] in properties["defect_type"]["enum"]
            and isinstance(answer["evidence"], str)
            and answer["evidence"].strip()
        ):
            return {**label, **answer, "status": "completed"}
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return {**label, "status": "malformed"}


def sol_cost(usage, *, upper=False):
    if not isinstance(usage, dict):
        return None
    inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    details = usage.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens", 0)
    writes = details.get("cache_write_tokens", 0)
    if (
        any(type(n) is not int or n < 0 for n in (inputs, outputs, cached, writes))
        or cached + writes > inputs
    ):
        return None
    long = inputs > 272_000
    input_cost = (
        inputs * 1.25
        if upper
        else inputs - cached - writes + 0.05 * cached + 1.25 * writes
    )
    return (
        (input_cost * (2 if long else 1) + outputs * (7.5 if long else 5))
        * (1.10 if upper else 1)
        / 1e6
    )


def stage_reference(args):
    cases = list(jsonl(args.split))
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Reference split must contain distinct cases")
    role = split_role(args.split, cases)
    qualification = None
    if role == "qualification":
        if args.lock is None:
            raise ValueError("Qualification reference calls require the cutoff lock")
        lock = read_json(args.lock)
        require_approval(lock["qualification_sha256"], checksum(args.split))
        require_approval(lock["contract"], identity(CONTRACT))
        qualification = {
            "split_path": str(args.split.resolve()),
            "lock_path": str(args.lock.resolve()),
            "lock_sha256": checksum(args.lock),
        }
    elif role != "development" or args.lock is not None:
        raise ValueError("Sol Batch labels a development or locked qualification split")
    output_limit = args.max_output_tokens
    if not 256 <= output_limit <= 128_000:
        raise ValueError("Invalid Sol output limit")
    rows = [sol_batch_row(row, output_limit) for row in cases]
    input_sizes = [input_bound(row["body"]) for row in rows]
    maximum = (
        math.ceil(
            sum(
                sol_cost({"input_tokens": n, "output_tokens": output_limit}, upper=True)
                for n in input_sizes
            )
            * 1e6
        )
        / 1e6
    )
    if args.max_usd is not None and not 0 < maximum <= args.max_usd < math.inf:
        raise ValueError(f"Sol quote ${maximum:.6f} exceeds the specified cap")
    with new_directory(args.out) as staging:
        requests_path = staging / "requests.jsonl"
        write_jsonl(requests_path, rows)
        if len(rows) > 50_000 or requests_path.stat().st_size > 200_000_000:
            raise ValueError("Split reference work into provider-sized batches")
        quote = {
            "model": SOL,
            "effort": "high",
            "requests": len(rows),
            "input_tokens_upper_estimate": sum(input_sizes),
            "output_tokens_maximum": len(rows) * output_limit,
            "max_usd": maximum,
            "split_sha256": checksum(args.split),
            "requests_sha256": checksum(requests_path),
        }
        if qualification is not None:
            quote["qualification"] = qualification
        new_json(staging / "quote.json", quote)
    print(canonical(quote | {"quote_sha256": checksum(args.out / "quote.json")}))


def api(method, endpoint, **kwargs):
    response = requests.request(
        method,
        ROOT + endpoint,
        timeout=(5, 120),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        **kwargs,
    )
    response.raise_for_status()
    return response


def submit_reference(args):
    directory = args.directory
    quote_path = directory / "quote.json"
    require_approval(checksum(quote_path), args.approved_quote_sha256)
    quote = read_json(quote_path)
    input_path = directory / "requests.jsonl"
    require_approval(quote["requests_sha256"], checksum(input_path))
    if qualification := quote.get("qualification"):
        split, lock = (
            Path(qualification["split_path"]),
            Path(qualification["lock_path"]),
        )
        require_approval(quote["split_sha256"], checksum(split))
        require_approval(qualification["lock_sha256"], checksum(lock))
        register_qualification(split, lock, dispatch=True)
    with writer(directory):
        upload = directory / "file.json"
        if upload.is_file():
            file_id = read_json(upload)["id"]
        else:
            with input_path.open("rb") as stream:
                uploaded = api(
                    "POST",
                    "/files",
                    files={"file": ("requests.jsonl", stream)},
                    data={"purpose": "batch"},
                ).json()
            new_json(upload, uploaded)
            file_id = uploaded["id"]
        # Keep the claim if submission times out after the server receives it.
        claim = directory / "batch-claim.json"
        if claim.exists():
            raise ValueError(
                "Batch submission already claimed. Reconcile its provider ID."
            )
        new_json(claim, {"file_id": file_id, "quote_sha256": checksum(quote_path)})
        receipt = api(
            "POST",
            "/batches",
            json={
                "input_file_id": file_id,
                "endpoint": "/v1/responses",
                "completion_window": "24h",
                "metadata": {
                    "quote_sha256": checksum(quote_path),
                },
            },
        ).json()
        new_json(directory / "batch.json", receipt)
        print(canonical({"id": receipt["id"], "status": receipt["status"]}))


def collect_reference(args):
    directory = args.directory
    quote = read_json(directory / "quote.json")
    require_approval(quote["split_sha256"], checksum(args.split))
    claim = read_json(directory / "batch-claim.json")
    batch_id = args.batch_id or read_json(directory / "batch.json")["id"]
    if not batch_id.startswith("batch_") or not batch_id[6:].isalnum():
        raise ValueError("Invalid provider batch ID")
    receipt = api("GET", f"/batches/{batch_id}").json()
    if (
        receipt["input_file_id"] != claim["file_id"]
        or (receipt.get("metadata") or {}).get("quote_sha256") != claim["quote_sha256"]
    ):
        raise ValueError("Batch provenance differs from the submitted claim")
    if receipt["status"] not in TERMINAL:
        print(canonical({"id": batch_id, "status": receipt["status"]}))
        return
    cases = list(jsonl(args.split))
    kinds = {row["id"]: row["kind"] for row in cases}
    with new_directory(args.out) as staging:
        new_json(staging / "batch.json", receipt)
        records = {}
        for channel in ("output_file_id", "error_file_id"):
            if file_id := receipt.get(channel):
                raw = api("GET", f"/files/{file_id}/content").content
                (staging / f"{channel}.jsonl").write_bytes(raw)
                for line in raw.splitlines():
                    row = json.loads(line)
                    rid = row["custom_id"]
                    if rid not in kinds or (rid in records and records[rid] != row):
                        raise ValueError(f"Unexpected or conflicting Sol result {rid}")
                    records[rid] = row
        labels = [
            sol_label(records[rid], kind)
            if rid in records
            else {"id": rid, "status": "missing", "verdict": None, "usage": None}
            for rid, kind in kinds.items()
        ]
        for row in labels:
            row["estimated_cost_usd"] = sol_cost(row["usage"])
        write_jsonl(staging / "labels.jsonl", labels)
        write_jsonl(staging / "blinded-review.jsonl", private_review(cases, labels))
        new_json(
            staging / "manifest.json",
            {
                "split_sha256": checksum(args.split),
                "labels_sha256": checksum(staging / "labels.jsonl"),
                "review_sha256": checksum(staging / "blinded-review.jsonl"),
                "status": dict(Counter(row["status"] for row in labels)),
                "estimated_cost_usd": sum(
                    row["estimated_cost_usd"] or 0 for row in labels
                ),
                "unpriced_cases": sum(
                    row["estimated_cost_usd"] is None for row in labels
                ),
                "quoted_max_usd": quote["max_usd"],
            },
        )


def freeze_reference(args):
    cases = list(jsonl(args.split))
    meta = read_json(args.directory / "manifest.json")
    source = args.directory / "labels.jsonl"
    packet = args.directory / "blinded-review.jsonl"
    require_approval(meta["split_sha256"], checksum(args.split))
    require_approval(meta["labels_sha256"], checksum(source))
    require_approval(meta["review_sha256"], checksum(packet))
    reviews = index(args.reviews, "review")
    required = {row["id"] for row in jsonl(packet)}
    if required - reviews.keys():
        raise ValueError("The blinded reference spot check is incomplete")
    raw_labels = {row["id"]: row for row in jsonl(source)}
    if reviews.keys() - raw_labels.keys():
        raise ValueError("Review has an unknown calibration response")
    # A Luna flag can trigger review. The reviewer sees the case and no judge output.
    if args.math_issues:
        issues = {row["id"] for row in jsonl(args.math_issues)}
        if issues - reviews.keys():
            raise ValueError("Review suspected math keys before freezing labels")
    labels = []
    for case in cases:
        row = raw_labels[case["id"]]
        verdict = row["verdict"]
        review = reviews.get(row["id"])
        if row["id"] in reviews:
            if (
                not isinstance(review, dict)
                or not all(
                    isinstance(review.get(key), str) and review[key].strip()
                    for key in ("reviewer", "evidence")
                )
                or "verdict" not in review
                or review["verdict"] not in (*CHOICES[case["kind"]], None)
            ):
                raise ValueError("Invalid blinded review entry")
            verdict = review["verdict"]
        labels.append(
            {
                "id": row["id"],
                "verdict": verdict,
                "reference_state": "resolved" if verdict else "unresolved",
                "sol_status": row["status"],
                "review": review,
                "defect_type": row.get("defect_type"),
                "evidence": row.get("evidence"),
            }
        )
    write_jsonl(args.out, labels)
    new_json(
        args.out.with_suffix(".json"),
        {
            "split_sha256": checksum(args.split),
            "labels_sha256": checksum(args.out),
            "review_sha256": checksum(args.reviews),
            "sol_status": dict(Counter(row["sol_status"] for row in labels)),
            "unresolved": sum(row["verdict"] is None for row in labels),
        },
    )


def shadow_policy(max_usd, max_calls, workers):
    return {
        "version": 1,
        "contract": identity(CONTRACT),
        "datasets": {kind: {} for kind in CHOICES},
        "max_usd": max_usd,
        "max_calls": max_calls,
        "workers": workers,
    }


def lock_for(args):
    if args.phase == "development":
        if args.lock:
            raise ValueError("Development decisions precede the cutoff lock")
        return None
    if not args.lock:
        raise ValueError("Qualification and shadow require a frozen cutoff lock")
    lock = read_json(args.lock)
    if lock["contract"] != identity(CONTRACT):
        raise ValueError("The frozen rubric has changed")
    if args.phase == "qualification" and lock["qualification_sha256"] != checksum(
        args.split
    ):
        raise ValueError("The qualification split differs from the lock")
    return checksum(args.lock)


def luna_command(args):
    cases = list(jsonl(args.split))
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Luna split must contain distinct cases")
    if split_role(args.split, cases) != args.phase:
        raise ValueError("Luna phase differs from the registered split role")
    lock_sha = lock_for(args)
    maximum = sum(
        luna_bound_usd(input_bound(decision_body(row["kind"], row["evidence"])))
        for row in cases
    )
    max_usd = (math.ceil(maximum * 1e6) + 1) / 1e6
    if args.max_usd is not None and not 0 < max_usd <= args.max_usd < math.inf:
        raise ValueError(f"Luna quote ${max_usd:.6f} exceeds the specified cap")
    policy = shadow_policy(max_usd, 4 * len(cases), args.workers)
    if lock_sha:
        policy["calibration_binding"] = {"phase": args.phase, "lock_sha256": lock_sha}
    digest = policy_hash(policy)
    quote = {
        "split_sha256": checksum(args.split),
        "lock_sha256": lock_sha,
        "phase": args.phase,
        "requests": dict(Counter(row["kind"] for row in cases)),
        "policy_sha256": digest,
        "max_usd": max_usd,
        "max_http_calls": policy["max_calls"],
    }
    quote_sha = identity(quote)
    if args.approved_quote_sha256 is None:
        print(canonical(quote | {"quote_sha256": quote_sha}))
        return
    require_approval(quote_sha, args.approved_quote_sha256)
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY")
    if args.seconds <= 0:
        raise ValueError("Set a positive dispatch window")
    for artifact in (
        args.out,
        args.out.with_suffix(".json"),
        args.out.with_name(args.out.stem + "-math-review.jsonl"),
    ):
        if artifact.exists():
            raise FileExistsError(artifact)
    if args.phase == "qualification":
        register_qualification(args.split, args.lock, dispatch=True)
    args.directory.mkdir(mode=0o700, exist_ok=True)
    ledger = args.directory / "judgments.sqlite3"
    with writer(args.directory), closing(judge_queue.connect(ledger)) as db:
        with db:
            keys = {
                row["id"]: judge_queue.enqueue(
                    db,
                    policy,
                    row["kind"],
                    row["response_hash"],
                    row["revision"],
                    row["evidence"],
                    digest=digest,
                )
                for row in cases
            }
        judge_queue.run_available(ledger, policy, seconds=args.seconds)
        records = [
            dict(
                id=row["id"],
                **{
                    k: v
                    for k, v in judge_queue.lookup(db, keys[row["id"]]).items()
                    if k != "id"
                },
            )
            for row in cases
        ]
        # Keep raw receipts beside the stable result export, including undecided calls.
        out = args.out
        write_jsonl(out, records)
        new_json(
            out.with_suffix(".json"),
            {
                **quote,
                "results_sha256": checksum(out),
                "judge_stats": summarize_judges(records),
            },
        )
        write_jsonl(
            out.with_name(out.stem + "-math-review.jsonl"),
            [
                {"id": case["id"], "kind": case["kind"], "evidence": case["evidence"]}
                for case, result in zip(cases, records, strict=True)
                if isinstance(result["outcome"], dict)
                and result["outcome"]["verdict"] == "reference_issue"
            ],
        )
    print(canonical(quote | {"quote_sha256": quote_sha}))


def promote(args):
    lock, qualification = read_json(args.lock), read_json(args.qualification)
    require_approval(qualification["lock_sha256"], checksum(args.lock))
    require_approval(qualification["split_sha256"], lock["qualification_sha256"])
    require_approval(lock["development_sha256"], checksum(args.development))
    dev = list(jsonl(args.development))
    shadow = list(jsonl(args.shadow))
    held = set(qualification["families"]) | {row["family"] for row in dev}
    if (
        not shadow
        or any(
            row["history"] or not row["matched"] or row["family"] in held
            for row in shadow
        )
        or set(CHOICES) - {row["kind"] for row in shadow}
    ):
        raise ValueError("Rollout needs a fresh shadow shard for each dataset")
    outcomes = validate_luna_results(args.luna, args.shadow, args.lock)
    if split_role(args.shadow, shadow) != "shadow":
        raise ValueError("Promotion requires a registered shadow shard")
    if read_json(args.luna.with_suffix(".json"))["phase"] != "shadow":
        raise ValueError("Luna results must be recorded in shadow phase")
    if {
        row["kind"] for row in shadow if isinstance(outcomes.get(row["id"]), dict)
    } != set(CHOICES):
        raise ValueError("Shadow rollout needs completed Decisions for each dataset")
    policy = shadow_policy(args.max_usd, args.max_calls, args.workers)
    policy.update(
        lock_sha256=checksum(args.lock),
        qualification_sha256=checksum(args.qualification),
    )
    for kind, cutoffs in lock["datasets"].items():
        for verdict, cutoff in cutoffs.items():
            result = qualification["datasets"][kind]["verdicts"][verdict]
            observed = sum(
                above(
                    outcomes.get(row["id"]),
                    verdict,
                    cutoff["probability"],
                    cutoff["confidence"],
                )
                for row in shadow
                if row["kind"] == kind
            )
            entry = {
                **cutoff,
                "qualification": result,
                "enabled": qualifies(result),
                "shadow_sha256": checksum(args.luna),
                "shadow_observations": observed,
            }
            entry["certificate"] = verdict_certificate(policy, kind, verdict, entry)
            policy["datasets"][kind][verdict] = entry
    policy_hash(policy)
    new_json(args.out, policy)


def add_commands(commands):
    for name, action, fields in (
        ("sol-quote", stage_reference, ("split", "out")),
        ("sol-submit", submit_reference, ("directory",)),
        ("sol-collect", collect_reference, ("split", "directory", "out")),
        ("freeze-labels", freeze_reference, ("split", "directory", "reviews", "out")),
        ("luna", luna_command, ("split", "directory", "out")),
        (
            "promote",
            promote,
            ("lock", "development", "qualification", "shadow", "luna", "out"),
        ),
    ):
        cmd = commands.add_parser(name)
        for field in fields:
            cmd.add_argument(f"--{field}", required=True, type=Path)
        cmd.set_defaults(action=action)
        if name in {"sol-quote", "luna"}:
            cmd.add_argument("--max-usd", type=float)
        if name == "sol-quote":
            cmd.add_argument("--max-output-tokens", type=int, default=SOL_OUTPUT)
            cmd.add_argument("--lock", type=Path)
        if name in {"sol-submit", "luna"}:
            cmd.add_argument("--approved-quote-sha256", required=name == "sol-submit")
        if name == "sol-collect":
            cmd.add_argument("--batch-id")
        if name == "freeze-labels":
            cmd.add_argument("--math-issues", type=Path)
        if name == "luna":
            cmd.add_argument(
                "--phase",
                required=True,
                choices=["development", "qualification", "shadow"],
            )
            cmd.add_argument("--lock", type=Path)
            cmd.add_argument("--seconds", type=int, default=300)
        if name in {"luna", "promote"}:
            cmd.add_argument("--workers", type=int, default=8)
        if name == "promote":
            cmd.add_argument("--max-usd", type=float, required=True)
            cmd.add_argument("--max-calls", type=int, required=True)
