"""Validate a content-addressed campaign specification and stage its disk queue."""

import hashlib
import json
import math
import re
import shutil
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from .campaign_store import (
    ELIGIBLE,
    SCHEMA,
    bucket_demands,
    bucket_progress,
    connect,
    get,
    put,
    record_group,
)
from .campaign_transport import BATCHES, batch_body
from .judge_policy import (
    SOURCE_KINDS,
    campaign_reference_key,
    policy_hash,
    reference_evidence,
)
from .prompts import validate_manifest_row
from .recipe import (
    allocate,
    canonical,
    checksum,
    new_directory,
    require_approval,
)
from .responses import (
    independent_response,
    validate_reasoning_parameters,
    validate_route,
)
from .tokenization import load_recipe_tokenizer

COLLECTION_SECONDS = 105 * 60
FINALIZATION_SECONDS = 15 * 60
LIVE_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def number(value, field, *, minimum=0, integer=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < minimum
        or (integer and type(value) is not int)
    ):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def limits(spec):
    return (
        spec.get("collection_seconds", COLLECTION_SECONDS),
        spec.get("finalization_seconds", FINALIZATION_SECONDS),
    )


def price(value):
    return Decimal(str(number(value, "price")))


def validate_spec(spec, config, digest):
    if spec["version"] != 1 or spec["scope"] not in {"pilot", "cohort"}:
        raise ValueError("Expected version 1 and scope pilot or cohort")
    require_approval(digest, spec["recipe_sha256"])
    expected = {
        name
        for name, recipe in config["recipes"].items()
        if recipe["mix"] and recipe["split"] != "evaluation"
    }
    names = set(spec["manifests"])
    if (
        not names
        or not names <= expected
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names)
    ):
        raise ValueError(
            "Campaign must name training recipes with safe directory names"
        )
    for group in config.get("shared_family_groups", []):
        if names.intersection(group) and not names.issuperset(group):
            raise ValueError(f"Campaign requires every matched group member: {group}")
    if spec["scope"] == "cohort" and (
        names != expected
        or any(config["recipes"][name]["supervised_tokens"] != 10**9 for name in names)
        or limits(spec) != (COLLECTION_SECONDS, FINALIZATION_SECONDS)
    ):
        raise ValueError(
            "Cohort requires all training recipes at 1B tokens and 105+15 min"
        )

    judge_kinds = {
        SOURCE_KINDS[config["sources"][domain]["dataset"]]
        for name in names
        for domain, teacher, _ in config["recipes"][name]["mix"]
        if config["sources"][domain]["dataset"] in SOURCE_KINDS
        and teacher != "independent"
    }
    if any(
        teacher == "independent"
        and config["sources"][domain]["dataset"] in SOURCE_KINDS
        for name in names
        for domain, teacher, _ in config["recipes"][name]["mix"]
    ):
        raise ValueError("Judged campaign cells require archived teacher replies")
    judge = spec.get("judge_policy")
    if judge_kinds:
        if judge is None or not judge_kinds <= judge["datasets"].keys():
            raise ValueError("Campaign requires a judge policy for each judged dataset")
        policy_hash(judge)
    elif judge is not None:
        raise ValueError("Campaign judge policy requires judged teacher sources")

    number(spec["account_concurrency"], "account_concurrency", minimum=1, integer=True)
    number(spec.get("shard_rows", 4096), "shard_rows", minimum=1, integer=True)
    number(spec.get("finalize_workers", 2), "finalize_workers", minimum=1, integer=True)
    number(spec.get("poll_seconds", 30), "poll_seconds", minimum=0.01)
    for limit in limits(spec):
        number(limit, "time budget", minimum=1)
    number(spec.get("storage_budget_bytes", 0), "storage budget", integer=True)
    price(spec["spend_cap_usd"])
    needed = {
        teacher
        for name in names
        for _, teacher, _ in config["recipes"][name]["mix"]
        if teacher != "independent"
    }
    if set(spec["routes"]) != needed:
        raise ValueError(
            f"Campaign route keys must match the manifest teachers: {needed}"
        )
    pinned_routes = set()
    for teacher, settings in spec["routes"].items():
        route = config["teachers"][teacher]
        parameters = route["parameters"]
        route_key = (route["model"], route["provider"])
        if route_key in pinned_routes:
            raise ValueError(
                f"Multiple teacher names refer to the same route: {route_key}"
            )
        pinned_routes.add(route_key)
        text_parameters = {
            "max_tokens",
            "temperature",
            "seed",
            "top_p",
            "top_k",
            "min_p",
            "top_a",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "response_format",
            "reasoning",
            "include_reasoning",
        }
        if (
            route["endpoint"] != LIVE_ENDPOINT
            or parameters.keys() - text_parameters
            or parameters.get("response_format", {"type": "text"})
            not in ({"type": "text"}, {"type": "json_object"})
        ):
            raise ValueError(
                f"{teacher}: campaign supports budgeted text chat parameters"
            )
        number(parameters["max_tokens"], "max_tokens", minimum=1, integer=True)
        validate_reasoning_parameters(parameters)
        reasoning = parameters.get("reasoning", {})
        if "max_tokens" in reasoning and (
            number(
                reasoning["max_tokens"], "reasoning.max_tokens", minimum=1, integer=True
            )
            > parameters["max_tokens"]
        ):
            raise ValueError(f"{teacher}: reasoning.max_tokens exceeds max_tokens")
        number(
            settings["live_concurrency"], "live_concurrency", minimum=1, integer=True
        )
        if "live_read_timeout_seconds" in settings:
            number(
                settings["live_read_timeout_seconds"],
                "live_read_timeout_seconds",
                minimum=1,
            )
        number(settings["input_overhead"], "input_overhead", minimum=1, integer=True)
        price(settings["live_input_usd_per_million"])
        price(settings["live_output_usd_per_million"])
        number(settings.get("live_tokens_per_second", 0), "live_tokens_per_second")
        number(settings.get("tokens_per_prompt", 0), "tokens_per_prompt")
        number(settings.get("live_requests_per_second", 0), "live_requests_per_second")
        if batch := settings.get("batch"):
            if route["model"] == "meta-llama/llama-4-maverick":
                raise ValueError("Maverick is live-only in this campaign")
            if not batch["provider"] or not batch["provider_name"]:
                raise ValueError(f"{teacher}: Batch requires a pinned provider")
            if "metadata_model" in batch:
                model = batch["metadata_model"]
                if not isinstance(model, str) or not model or model != model.strip():
                    raise ValueError(
                        f"{teacher}: Batch metadata_model must be a model ID"
                    )
            number(batch["chunk_rows"], "chunk_rows", minimum=1, integer=True)
            number(batch["max_pending"], "max_pending", minimum=1, integer=True)
            for field in ("submit_concurrency", "poll_concurrency"):
                number(batch.get(field, 1), field, minimum=1, integer=True)
            if (
                batch["chunk_rows"] > 10_000
                or not 1024 <= batch["chunk_bytes"] <= 8 << 20
            ):
                raise ValueError(f"{teacher}: Batch chunks exceed collector bounds")
            number(batch["chunk_bytes"], "chunk_bytes", integer=True)
            number(
                batch.get("qualified_requests", 0), "qualified_requests", integer=True
            )
            number(batch.get("qualified_tokens", 0), "qualified_tokens", integer=True)
            number(batch.get("turnaround_seconds", 0), "turnaround_seconds")
            price(batch["input_usd_per_million"])
            price(batch["output_usd_per_million"])
    for identifier, measured in spec.get("bucket_measurements", {}).items():
        number(measured["tokens_per_prompt"], f"{identifier} yield", minimum=0.01)
        number(measured["live_tokens_per_second"], f"{identifier} rate", minimum=0.01)
    if "qualification" in spec:
        qualification = spec["qualification"]
        if not qualification["evidence"]:
            raise ValueError("Qualification requires a pilot evidence reference")
        number(qualification["shared_live_tokens_per_second"], "shared live rate")
        number(qualification["freeze_seconds"], "qualified freeze time")
        for field in (
            "offline_teacher_tokens_per_second",
            "offline_dataset_tokens_per_second",
            "offline_finalize_tokens_per_second",
        ):
            number(qualification.get(field, 0), field)


def stage_inventory(db, config, spec, spec_path):
    shared = {
        name: group[0]
        for group in config.get("shared_family_groups", [])
        for name in group
    }
    for name, shards in sorted(spec["manifests"].items()):
        recipe = config["recipes"][name]
        mix = recipe["mix"]
        buckets = {}
        for (domain, teacher, _), examples, quota in zip(
            mix,
            allocate(recipe["candidate_prompts"], mix),
            allocate(recipe["supervised_tokens"], mix),
            strict=True,
        ):
            bucket = shared[name] if name in shared else f"{name}/{domain}/{teacher}"
            buckets[domain, teacher] = bucket
            db.execute(
                "INSERT OR IGNORE INTO buckets (id,quota) VALUES (?,?)", (bucket, quota)
            )
            db.execute(
                "INSERT INTO cells VALUES (?,?,?,?,?)",
                (
                    name,
                    domain,
                    teacher,
                    bucket,
                    examples,
                ),
            )
        for reserve, category in enumerate(("primary", "reserve")):
            for shard in shards.get(category, []):
                path = spec_path.parent / shard["path"]
                with path.open("rb") as stream:
                    digest = hashlib.sha256()
                    lines = iter(lambda: stream.readline(128 * 1024 + 1), b"")
                    for index, line in enumerate(lines):
                        digest.update(line)
                        if len(line) > 128 * 1024:
                            raise ValueError(f"{path}: prompt row exceeds 128 KiB")
                        row = json.loads(line)
                        validate_manifest_row(config, recipe, row, buckets)
                        add_prompt(
                            db, config, name, recipe, buckets, reserve, row, spec
                        )
                        if index % 4096 == 4095:
                            db.commit()
                    if digest.hexdigest() != shard["sha256"]:
                        raise ValueError(f"Manifest shard checksum differs: {path}")
    mismatch = db.execute(
        "SELECT a.bucket,a.family FROM availability a "
        "WHERE a.pending != (SELECT COUNT(*) FROM cells c WHERE c.bucket=a.bucket) "
        "LIMIT 1"
    ).fetchone()
    if mismatch:
        raise ValueError(
            f"Matched families differ in {mismatch['bucket']}: {mismatch['family']}"
        )
    for cell in db.execute("SELECT * FROM cells"):
        count = db.execute(
            "SELECT COUNT(*) FROM members m "
            "JOIN availability a ON a.bucket=m.bucket AND a.family=m.family "
            "JOIN requests r ON r.id=m.request "
            "WHERE m.recipe=? AND m.bucket=? AND r.teacher=? AND a.reserve=0",
            (cell["recipe"], cell["bucket"], cell["teacher"]),
        ).fetchone()[0]
        if count != cell["primary_count"]:
            raise ValueError(
                f"{cell['recipe']}/{cell['domain']}/{cell['teacher']} has {count} "
                f"primary families, expected {cell['primary_count']}"
            )


def add_prompt(db, config, name, recipe, buckets, reserve, row, spec):
    teacher = row["teacher"]
    request_id, family = row["request_id"], row["family_id"]
    bucket = buckets[row["domain"], teacher]
    if row.get("judge_kind") == "math":
        key = campaign_reference_key(row)
        correction = spec.get("judge_policy", {}).get("corrections", {}).get(key)
        if correction is not None:
            reference_evidence(
                row["reference_revision"],
                row["reference_final"],
                correction,
                key,
            )
            row = {**row, "reference_correction": correction}
    serialized = canonical(row)
    batch = spec["routes"].get(teacher, {}).get("batch")
    if not reserve and batch:
        overhead = (
            len(canonical(config["teachers"][teacher]["parameters"]).encode())
            + len(canonical(batch["provider"]).encode())
            + 512
        )
        if len(serialized.encode()) + overhead >= batch["chunk_bytes"]:
            batch_body(
                config["teachers"][teacher],
                batch,
                [{"row": serialized, "id": request_id}],
            )
    db.execute("INSERT OR IGNORE INTO families VALUES (?,?)", (family, reserve))
    if (
        db.execute("SELECT reserve FROM families WHERE id=?", (family,)).fetchone()[0]
        != reserve
    ):
        raise ValueError(f"Primary and reserve families must be disjoint: {family}")
    settings = spec["routes"].get(teacher, {})
    text = canonical(row["messages"]) if "messages" in row else row["message"]
    inputs = len(text.encode()) + settings.get("input_overhead", 0)
    result = db.execute(
        "INSERT OR IGNORE INTO requests(id,teacher,reserve,row,input_bound) "
        "VALUES (?,?,?,?,?)",
        (request_id, teacher, reserve, serialized, inputs),
    )
    if (
        not result.rowcount
        and db.execute("SELECT row FROM requests WHERE id=?", (request_id,)).fetchone()[
            0
        ]
        != serialized
    ):
        raise ValueError(f"Conflicting prompt metadata for request {request_id}")
    try:
        db.execute(
            "INSERT INTO members VALUES (?,?,?,?,?)",
            (name, family, bucket, request_id, recipe["context"]),
        )
    except sqlite3.IntegrityError as error:
        raise ValueError(f"{name}: duplicate prompt family {family}") from error
    db.execute(
        "INSERT INTO availability(bucket,family,reserve,pending) VALUES (?,?,?,1) "
        "ON CONFLICT(bucket,family) DO UPDATE SET pending=pending+1",
        (bucket, family, reserve),
    )


def import_pool(db, config, spec, spec_path, tokenizer):
    for entry in spec.get("reuse_pools", []):
        source = (spec_path.parent / entry["path"] / "ledger.sqlite3").resolve()
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as pool:
            require_approval(get(pool, "approval"), entry["campaign_sha256"])
            candidates = pool.execute(
                "SELECT id,row,payload FROM requests "
                "WHERE state='done' AND verified>0 AND teacher!='independent'"
            )
            while rows := candidates.fetchmany(256):
                accepted = []
                for request_id, raw, payload in rows:
                    target = db.execute(
                        "SELECT row,teacher FROM requests WHERE id=? AND state='ready'",
                        (request_id,),
                    ).fetchone()
                    if target is None or target["row"] != raw:
                        continue
                    teacher = target["teacher"]
                    route = config["teachers"][teacher]
                    response = json.loads(payload)
                    if response["generation"].get("transport") == "batch":
                        batch = spec["routes"][teacher].get("batch")
                        if not batch:
                            continue
                        route = {
                            **route,
                            "endpoint": BATCHES,
                            "provider": batch["provider"],
                            "provider_name": batch["provider_name"],
                            "model": batch.get("result_model", route["model"]),
                        }
                    try:
                        validate_route(route, {"request_id": request_id}, response)
                    except ValueError:
                        continue
                    accepted.append((request_id, json.loads(raw), response, None))
                with db:
                    record_group(db, accepted, tokenizer, "ready")


def sign_inventory(db):
    """Hash each ordered, complete eligibility set, including matched peers."""
    for (bucket,) in db.execute("SELECT id FROM buckets"):
        digest = hashlib.sha256()
        for row in db.execute(
            "SELECT m.family,m.request,m.context FROM members m "
            "WHERE m.bucket=? ORDER BY m.family,m.request,m.context",
            (bucket,),
        ):
            digest.update(canonical(list(row)).encode() + b"\n")
        db.execute(
            "UPDATE buckets SET inventory=? WHERE id=?", (digest.hexdigest(), bucket)
        )


def teacher_demand(db, config, shortfalls):
    """Lower bound assuming maximal reuse within a split, cell and format."""
    cells = {}
    for cell in db.execute("SELECT * FROM cells WHERE teacher!='independent'"):
        recipe = config["recipes"][cell["recipe"]]
        key = (
            cell["teacher"],
            cell["domain"],
            recipe["split"],
            recipe["response_format"],
        )
        cells[key] = max(cells.get(key, 0), shortfalls[cell["bucket"]])
    totals = defaultdict(int)
    for (teacher, *_), count in cells.items():
        totals[teacher] += count
    return dict(totals)


def measurements(db, spec, bucket):
    explicit = spec.get("bucket_measurements", {}).get(bucket)
    if explicit:
        return explicit
    teachers = [
        spec["routes"][row[0]]
        for row in db.execute(
            "SELECT teacher FROM cells WHERE bucket=? AND teacher!='independent'",
            (bucket,),
        )
    ]
    return {
        key: min((settings.get(key, 0) for settings in teachers), default=0)
        for key in ("tokens_per_prompt", "live_tokens_per_second")
    }


def report_plan(db, config, spec):
    collection, finalization = limits(spec)
    progress = bucket_progress(db)
    quotas = {bucket: quota for bucket, (quota, _) in progress.items()}
    demand = teacher_demand(db, config, quotas)
    remaining = {bucket: quota - usable for bucket, (quota, usable) in progress.items()}
    planned = bucket_demands(db, remaining)
    teachers = {}
    estimated = Decimal(0)
    blockers = []
    for teacher, settings in spec["routes"].items():
        cost = Decimal(0)
        entries = {}
        output_limit = config["teachers"][teacher]["parameters"]["max_tokens"]
        for reserve, count, inputs, reused in db.execute(
            "SELECT reserve,COUNT(*),SUM(input_bound),SUM(state='done') "
            "FROM requests WHERE teacher=? GROUP BY reserve",
            (teacher,),
        ):
            entries["reserve" if reserve else "primary"] = {
                "unique_requests": count,
                "input_token_budget": inputs,
                "reused_requests": reused,
            }
        collect_all = spec["scope"] == "pilot" and spec.get(
            "collect_all_primary", False
        )
        for reserve, pending, pending_inputs in db.execute(
            "SELECT reserve,COUNT(*),SUM(input_bound) FROM requests r WHERE teacher=? "
            f"AND state='ready' AND (? OR (? AND reserve=0) OR {ELIGIBLE}) "
            "GROUP BY reserve",
            (teacher, "judge_policy" in spec, collect_all),
        ):
            batch = settings.get("batch") if not reserve else None
            input_price = (
                batch["input_usd_per_million"]
                if batch
                else settings["live_input_usd_per_million"]
            )
            output_price = (
                batch["output_usd_per_million"]
                if batch
                else settings["live_output_usd_per_million"]
            )
            if batch and "judge_policy" in spec:
                input_price = max(input_price, settings["live_input_usd_per_million"])
                output_price = max(
                    output_price, settings["live_output_usd_per_million"]
                )
            cost += (
                pending_inputs * price(input_price)
                + pending * output_limit * price(output_price)
            ) / 10**6
            entries["reserve" if reserve else "primary"][
                "eligible_pending_requests"
            ] = pending
        required = planned.get(teacher, 0)
        rate = settings.get("live_tokens_per_second", 0)
        teachers[teacher] = {
            **entries,
            "minimum_unique_accepted_tokens": demand.get(teacher, 0),
            "planned_remaining_unique_tokens": required,
            "required_tokens_per_second": required / collection,
            "measured_live_tokens_per_second": rate or None,
            "live_projection_seconds": required / rate if rate else None,
            "live_capacity_shortfall": max(0, math.ceil(required - rate * collection)),
            "estimated_spend_usd": str(cost),
        }
        estimated += cost
    fees = estimated * price(spec.get("credit_fee_rate", 0))
    judge_max = price(spec.get("judge_policy", {}).get("max_usd", 0))
    combined = estimated + fees + judge_max
    if combined > price(spec["spend_cap_usd"]):
        blockers.append(f"Combined estimate {combined} exceeds the approved spend cap")

    datasets = {}
    for cell in db.execute("SELECT * FROM cells ORDER BY recipe,domain,teacher"):
        bucket = cell["bucket"]
        if cell["recipe"] not in datasets:
            target = config["recipes"][cell["recipe"]]["supervised_tokens"]
            datasets[cell["recipe"]] = {
                "required_tokens": target,
                "required_tokens_per_second": target / collection,
                "cells": [],
            }
        counts = dict(
            db.execute(
                "SELECT reserve,COUNT(*) FROM availability "
                "WHERE bucket=? GROUP BY reserve",
                (bucket,),
            )
        )
        datasets[cell["recipe"]]["cells"].append(
            {
                "domain": cell["domain"],
                "teacher": cell["teacher"],
                "bucket": bucket,
                "quota": quotas[bucket],
                "primary_families": counts.get(0, 0),
                "reserve_families": counts.get(1, 0),
            }
        )
    for dataset in datasets.values():
        dataset["remaining_required_tokens_per_second"] = (
            sum(remaining[cell["bucket"]] for cell in dataset["cells"]) / collection
        )
    if spec["scope"] == "cohort":
        qualifications(
            db,
            spec,
            progress,
            teachers,
            datasets,
            blockers,
            collection,
            finalization,
        )
    return {
        "scope": spec["scope"],
        "collection_seconds": collection,
        "finalization_seconds": finalization,
        "datasets": datasets,
        "teachers": teachers,
        "minimum_unique_teacher_tokens": sum(demand.values()),
        "planned_remaining_unique_teacher_tokens": sum(planned.values()),
        "required_cohort_teacher_tokens_per_second": sum(planned.values()) / collection,
        "estimated_spend_usd": str(estimated),
        **(
            {
                "judge_max_usd": spec["judge_policy"]["max_usd"],
                "judge_policy_sha256": policy_hash(spec["judge_policy"]),
                "openrouter_credit_fee_usd": str(fees),
                "combined_upper_estimate_usd": str(combined),
            }
            if "judge_policy" in spec
            else {}
        ),
        "blockers": blockers,
    }


def qualifications(
    db, spec, progress, teachers, datasets, blockers, collection, finalization
):
    q = spec.get("qualification")
    if not q:
        blockers.append("Concurrent provider pilot and freeze evidence are required")
    else:
        if (
            sum(t["required_tokens_per_second"] for t in teachers.values())
            > q["shared_live_tokens_per_second"]
        ):
            blockers.append("Measured shared live capacity falls below cohort demand")
        if q["freeze_seconds"] > finalization:
            blockers.append("Measured freeze time exceeds the finalization budget")
        if q.get("offline_teacher_tokens_per_second", 0) < sum(
            t["required_tokens_per_second"] for t in teachers.values()
        ):
            blockers.append("Offline verified throughput falls below cohort demand")
        if q.get("offline_dataset_tokens_per_second", 0) < max(
            d["remaining_required_tokens_per_second"] for d in datasets.values()
        ):
            blockers.append(
                "Offline verified throughput falls below per-dataset demand"
            )
        if (
            q.get("offline_finalize_tokens_per_second", 0)
            < sum(dataset["required_tokens"] for dataset in datasets.values())
            / finalization
        ):
            blockers.append(
                "Offline Parquet throughput falls below finalization demand"
            )
    for name, teacher in teachers.items():
        if teacher["live_capacity_shortfall"]:
            blockers.append(
                f"{name}: measured live capacity cannot cover the late-Batch case"
            )
        route = spec["routes"][name]
        batch = route.get("batch")
        primary = teacher.get("primary", {}).get("eligible_pending_requests", 0)
        reserve = teacher.get("reserve", {}).get("eligible_pending_requests", 0)
        required_live = reserve if batch else primary + reserve
        requests_per_second = route.get("live_requests_per_second", 0)
        if required_live > requests_per_second * collection:
            blockers.append(
                f"{name}: live request capacity falls short of the approved inventory"
            )
        if (
            batch
            and primary
            and (
                not batch.get("turnaround_seconds")
                or batch["turnaround_seconds"] > collection
                or batch.get("qualified_requests", 0) < primary
                or batch.get("qualified_tokens", 0)
                < teacher["planned_remaining_unique_tokens"]
            )
        ):
            blockers.append(
                f"{name}: Batch turnaround and volume require qualification"
            )
    for bucket, (quota, available) in progress.items():
        shortfall = quota - available
        if not shortfall:
            continue
        routes = list(db.execute("SELECT teacher FROM cells WHERE bucket=?", (bucket,)))
        if len(routes) > 1 and bucket not in spec.get("bucket_measurements", {}):
            blockers.append(
                f"{bucket}: measured joint matched-family yield and rate required"
            )
        if all(teacher == "independent" for (teacher,) in routes):
            blockers.append(f"{bucket}: insufficient verified independent responses")
            continue
        measured = measurements(db, spec, bucket)
        batch_backed = any(
            spec["routes"].get(teacher, {}).get("batch") for (teacher,) in routes
        )
        supply = dict(
            db.execute(
                "SELECT reserve,COUNT(*) FROM availability WHERE bucket=? "
                "AND pending>0 AND COALESCE(tokens,1)>0 GROUP BY reserve",
                (bucket,),
            )
        )
        primary, reserve = supply.get(0, 0), supply.get(1, 0)
        yield_per_prompt = measured["tokens_per_prompt"]
        if (primary + reserve) * yield_per_prompt < shortfall:
            blockers.append(f"{bucket}: projected verified supply falls short")
        if batch_backed and primary and reserve * yield_per_prompt < shortfall:
            blockers.append(
                f"{bucket}: reserve supply cannot cover the late-Batch case"
            )
        if measured["live_tokens_per_second"] * collection < shortfall:
            blockers.append(f"{bucket}: measured live rate falls below required rate")


def plan(path, spec_path, recipes_path, approved_sha256, tokenizer_cache):
    from .recipe import read_recipe

    spec_path = Path(spec_path)
    raw = spec_path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    require_approval(raw_sha, approved_sha256)
    spec = json.loads(raw)
    config, digest = read_recipe(recipes_path)
    validate_spec(spec, config, digest)
    destination = Path(path)
    ancestor = next(
        p
        for p in (destination.absolute(), *destination.absolute().parents)
        if p.exists()
    )
    budget = spec.get("storage_budget_bytes", 0)
    if spec["scope"] == "cohort" and not budget:
        raise ValueError("Cohort requires an approved peak storage budget")
    if budget > shutil.disk_usage(ancestor).free:
        raise ValueError(
            f"Campaign storage budget exceeds available bytes at {ancestor}"
        )
    tokenizer, hashes = load_recipe_tokenizer(config, tokenizer_cache)
    with new_directory(destination) as staging:
        (staging / "approved-campaign.json").write_bytes(raw)
        shutil.copyfile(recipes_path, staging / "recipes.yaml")
        require_approval(checksum(staging / "recipes.yaml"), digest)
        with closing(connect(staging, create=True)) as db:
            db.executescript(SCHEMA)
            with db:
                put(db, "spec", spec)
                put(db, "approval", raw_sha)
                put(db, "tokenizer", hashes)
                stage_inventory(db, config, spec, spec_path)
                sign_inventory(db)
            cursor = 0
            while chunk := db.execute(
                "SELECT rowid,id,row FROM requests NOT INDEXED "
                "WHERE rowid>? AND teacher='independent' AND reserve=0 "
                "ORDER BY rowid LIMIT 256",
                (cursor,),
            ).fetchall():
                cursor = chunk[-1][0]
                entries = []
                for _, request_id, raw in chunk:
                    row = json.loads(raw)
                    entries.append(
                        (request_id, row, independent_response(row, config), None)
                    )
                with db:
                    record_group(db, entries, tokenizer, "ready")
            import_pool(db, config, spec, spec_path, tokenizer)
            with db:
                result = report_plan(db, config, spec)
                put(db, "plan", result)
    return result


def load_config(path, db):
    from .recipe import read_recipe

    spec = get(db, "spec")
    approved = (Path(path) / "approved-campaign.json").read_bytes()
    require_approval(hashlib.sha256(approved).hexdigest(), get(db, "approval"))
    if json.loads(approved) != spec:
        raise ValueError(
            "Campaign ledger settings differ from the approved specification"
        )
    config, digest = read_recipe(Path(path) / "recipes.yaml")
    require_approval(digest, spec["recipe_sha256"])
    return config, spec
