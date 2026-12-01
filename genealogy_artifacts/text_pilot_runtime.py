"""Dispatch a reviewed pilot once and retain its complete inference receipts."""

import hashlib
import json
import os
import re
import shlex
import sqlite3
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from decimal import Decimal

import requests

from . import campaign_transport as batch
from .recipe import canonical, require_approval
from .responses import bounded_json, validate_reasoning_parameters
from .text_cost_pilot import API, LIVE, catalog, catalog_route, grade, tokenizer_for

KEY_NAME = "GENEALOGY_TEXT_PILOT_KEY"
PAGE_BYTES = 32 << 20
SAFE_CANARIES = {
    "math_verified",
    "format_usable",
    "verifier_rejection",
    "ungradable",
    "over_context",
    "deterministic_if_fail",
}
LIVE_WORKERS = 12


def credential(env_file):
    for line in env_file.read_text().splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() == "OPENROUTER_API_KEY":
            fields = shlex.split(value, comments=True)
            if len(fields) == 1 and fields[0]:
                return fields[0]
    raise ValueError("Missing the designated OpenRouter credential")


def key_usage(key):
    with requests.get(
        f"{API}/key", headers={"Authorization": f"Bearer {key}"}, timeout=15
    ) as response:
        response.raise_for_status()
        data = response.json()["data"]
    return {field: data[field] for field in ("usage", "limit", "limit_remaining")}


class Ledger:
    def __init__(self, directory, digest):
        self.db = sqlite3.connect(directory / "ledger.sqlite3", timeout=30)
        try:
            with self.db:
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
                    CREATE TABLE IF NOT EXISTS requests (
                        id TEXT PRIMARY KEY, receipt TEXT
                    );
                    CREATE TABLE IF NOT EXISTS batches (
                        wave TEXT PRIMARY KEY, ids TEXT NOT NULL,
                        created REAL NOT NULL, provider_id TEXT,
                        cursor TEXT, terminal TEXT
                    );
                """)
                self.db.execute(
                    "INSERT OR IGNORE INTO meta VALUES ('manifest', ?)", (digest,)
                )
            (bound,) = self.db.execute(
                "SELECT value FROM meta WHERE key='manifest'"
            ).fetchone()
            require_approval(digest, bound)
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def value(self, name, data):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO meta VALUES (?, ?)", (name, canonical(data))
            )

    def receipts(self):
        return {
            rid: json.loads(receipt) if receipt is not None else {"status": "ambiguous"}
            for rid, receipt in self.db.execute("SELECT id,receipt FROM requests")
        }

    def claim(self, rid, *, resume_rate_limit=False):
        with self.db:
            if (
                self.db.execute(
                    "INSERT OR IGNORE INTO requests VALUES (?, NULL)", (rid,)
                ).rowcount
                == 1
            ):
                return 1
            if resume_rate_limit:
                (raw,) = self.db.execute(
                    "SELECT receipt FROM requests WHERE id=?", (rid,)
                ).fetchone()
                receipt = json.loads(raw) if raw else {}
                if (
                    receipt.get("http") == 429
                    and receipt.get("status") == "route_failure"
                    and not receipt.get("rate_limit_retries")
                    and self.db.execute(
                        "INSERT OR IGNORE INTO meta VALUES (?, ?)",
                        (f"rate_limit:{rid}", raw),
                    ).rowcount
                ):
                    self.db.execute(
                        "UPDATE requests SET receipt=NULL WHERE id=?", (rid,)
                    )
                    return 2
            return 0

    def save(self, rid, receipt):
        with self.db:
            self.db.execute(
                "UPDATE requests SET receipt=? WHERE id=? AND receipt IS NULL",
                (canonical(receipt), rid),
            )


def live_body(case, route):
    parameters = case["parameters"]
    validate_reasoning_parameters(parameters)
    return {
        **parameters,
        "model": route["model"],
        "provider": {
            "only": [route["provider"]],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {
                "prompt": float(Decimal(route["input_price"]) * 1_000_000),
                "completion": float(Decimal(route["output_price"]) * 1_000_000),
            },
        },
    }


def error_detail(response):
    try:
        error = json.loads(response.raw.read(64 * 1024)).get("error", {})
        value = error.get("message") if isinstance(error, dict) else error
        text = str(value or "")
    except (AttributeError, ValueError, TypeError):
        text = "Response error body is unavailable"
    return re.sub(r"sk-or-[A-Za-z0-9_-]+", "[redacted]", text)[:800]


def send_live(case, route, key):
    started = time.monotonic()
    try:
        with requests.post(
            LIVE,
            json=live_body(case, route),
            headers={"Authorization": f"Bearer {key}", "X-Request-ID": case["id"]},
            timeout=(8, 1800),
            stream=True,
        ) as reply:
            if reply.ok:
                cap = 16 * 1024 + 128 * case["parameters"]["max_tokens"]
                result = {"http": reply.status_code, "body": bounded_json(reply, cap)}
            else:
                result = {
                    "http": reply.status_code,
                    "error": error_detail(reply),
                    "status": "route_failure"
                    if reply.status_code < 500
                    else "ambiguous",
                }
                if reply.status_code == 429:
                    result["retry_after"] = batch.retry_after(reply, 15)
    except (requests.RequestException, OSError, ValueError) as error:
        result = {"status": "ambiguous", "error": type(error).__name__}
    return {**result, "seconds": time.monotonic() - started}


def send_with_rate_limit_retry(case, route, key, resumed):
    started = time.monotonic()
    result = send_live(case, route, key)
    if resumed:
        result["rate_limit_retries"] = 1
    elif result.get("http") == 429 and result["retry_after"] <= 60:
        time.sleep(result["retry_after"])
        result = send_live(case, route, key)
        result["rate_limit_retries"] = 1
        result["seconds"] = time.monotonic() - started
    return result


def run_live(ledger, cases, routes, key, *, after_receipt=None):
    groups = {
        teacher: deque(case for case in cases if case["teacher"] == teacher)
        for teacher in routes
    }
    active = Counter()
    with ThreadPoolExecutor(max_workers=LIVE_WORKERS) as pool:
        pending = {}

        def fill():
            for teacher, queue in groups.items():
                route_limit = 1 if teacher == "muse" else 4
                while (
                    queue
                    and active[teacher] < route_limit
                    and len(pending) < LIVE_WORKERS
                ):
                    case = queue.popleft()
                    claim = ledger.claim(case["id"], resume_rate_limit=case["canary"])
                    if claim:
                        future = pool.submit(
                            send_with_rate_limit_retry,
                            case,
                            routes[teacher],
                            key,
                            claim == 2,
                        )
                        pending[future] = case
                        active[teacher] += 1

        fill()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                case = pending.pop(future)
                active[case["teacher"]] -= 1
                ledger.save(case["id"], future.result())
                if after_receipt is not None:
                    for followup in after_receipt(case):
                        groups[followup["teacher"]].append(followup)
            fill()


def batch_payload(route, cases):
    for case in cases:
        validate_reasoning_parameters(case["parameters"])
    return {
        "endpoint": batch.CHAT,
        "model": route["model"],
        "provider": {"only": [route["provider"]], "allow_fallbacks": False},
        "requests": [
            {"custom_id": case["id"], "body": case["parameters"]} for case in cases
        ],
    }


def submit_batch(ledger, wave, routes, cases):
    if not cases:
        return
    ids = canonical([case["id"] for case in cases])
    route = {**routes["medium"], "api_key_env": KEY_NAME}
    with ledger.db:
        ledger.db.execute("BEGIN IMMEDIATE")
        existing = ledger.db.execute(
            "SELECT ids FROM batches WHERE wave=?", (wave,)
        ).fetchone()
        if existing:
            if existing[0] != ids:
                raise ValueError(f"Changed case roster for Batch wave {wave}")
            return
        for case in cases:
            ledger.db.execute("INSERT INTO requests VALUES (?,NULL)", (case["id"],))
        ledger.db.execute(
            "INSERT INTO batches (wave,ids,created) VALUES (?,?,?)",
            (wave, ids, time.time()),
        )
    params = batch_payload(route, cases)
    with requests.Session() as session:
        ack = batch.submit(
            session,
            route,
            canonical(params).encode(),
            (8, 45),
            response_limit=128 << 10,
        )
    # Keep the receipt even if the acknowledgement fails the pinned identity check.
    ledger.value(f"{wave}_batch_ack", ack)
    provider_id = batch.batch_id(ack["id"])
    batch.validate_metadata(ack, route, route, provider_id, len(cases))
    with ledger.db:
        ledger.db.execute(
            "UPDATE batches SET provider_id=? WHERE wave=?", (provider_id, wave)
        )


def collect_batch(ledger, wave, routes, wait_seconds, *, page_limit=500):
    job = ledger.db.execute(
        "SELECT ids,created,provider_id,cursor,terminal FROM batches WHERE wave=?",
        (wave,),
    ).fetchone()
    if job is None or job[-1]:
        return
    ids, created, provider_id, cursor, _ = job
    if provider_id is None:
        raise ValueError(f"Batch wave {wave} needs acknowledgement reconciliation")
    ids = set(json.loads(ids))
    route = {**routes["medium"], "api_key_env": KEY_NAME}
    deadline = time.monotonic() + wait_seconds
    with requests.Session() as session:
        while time.monotonic() < deadline:
            try:
                page, meta = batch.poll(
                    session,
                    route,
                    {
                        "created": created,
                        "provider_id": provider_id,
                        "cursor": cursor,
                        "provider_name": route["provider_name"],
                    },
                    (8, 45),
                    response_limit=PAGE_BYTES,
                    page_limit=page_limit,
                )
            except requests.HTTPError as error:
                if error.response.status_code not in {404, 409, 429} and (
                    error.response.status_code < 500
                ):
                    raise
                delay = batch.retry_after(error.response, 30)
                time.sleep(min(delay, max(0, deadline - time.monotonic())))
                continue
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(min(30, max(0, deadline - time.monotonic())))
                continue
            if meta is not None:
                batch.validate_metadata(meta, route, route, provider_id, len(ids))
            if any(item["custom_id"] not in ids for item in page["data"]):
                raise ValueError("Batch returned an unclaimed request ID")
            for item in page["data"]:
                rid = item["custom_id"]
                response = item.get("response") or {}
                body = response.get("body")
                if response.get("status_code") == 200 and isinstance(body, dict):
                    body = dict(body)
                    if body.get("provider") is None:
                        body["provider"] = route["provider_name"]
                    ledger.save(rid, {"body": body, "http": 200, "wave": wave})
                else:
                    ledger.save(
                        rid,
                        {
                            "status": "batch_row_failure",
                            "wave": wave,
                            "http": response.get("status_code"),
                            "error": item.get("error"),
                        },
                    )
            if page["has_more"]:
                next_cursor = page["next_cursor"]
                if not next_cursor or next_cursor == cursor:
                    raise ValueError("Batch cursor did not progress")
                cursor = next_cursor
                with ledger.db:
                    ledger.db.execute(
                        "UPDATE batches SET cursor=? WHERE wave=?", (cursor, wave)
                    )
                continue
            if meta and meta["status"] in batch.FINAL:
                missing = ids.intersection(
                    rid
                    for (rid,) in ledger.db.execute(
                        "SELECT id FROM requests WHERE receipt IS NULL"
                    )
                )
                if meta["status"] != "completed" or not missing:
                    for rid in missing:
                        ledger.save(
                            rid, {"status": f"batch_{meta['status']}", "wave": wave}
                        )
                    with ledger.db:
                        ledger.db.execute(
                            "UPDATE batches SET terminal=? WHERE wave=?",
                            (canonical(meta), wave),
                        )
                    return
            cursor = None
            with ledger.db:
                ledger.db.execute(
                    "UPDATE batches SET cursor=NULL WHERE wave=?", (wave,)
                )
            time.sleep(min(30, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"Batch wave {wave} is still pending; resume this manifest")


def approved_pools(cases, receipts, routes, tokenizer, transport, *, calibration=False):
    safe = set()
    for pool in {
        c["pool"] for c in cases if routes[c["teacher"]]["transport"] == transport
    }:
        canaries = [c for c in cases if c["pool"] == pool and c["canary"]]
        outcomes = {
            grade(
                case,
                receipts.get(case["id"], {"status": "pending"}),
                routes[case["teacher"]],
                tokenizer,
            )["status"]
            for case in canaries
        }
        useful = {"math_verified", "format_usable"}
        if calibration:
            useful |= {"verifier_rejection", "ungradable"}
        if outcomes <= SAFE_CANARIES and outcomes & useful:
            safe.add(pool)
    return safe


def run_live_waves(
    ledger, cases, routes, tokenizer, key, canaries_only, *, calibration=False
):
    pools = {}
    for case in cases:
        pools.setdefault(case["pool"], []).append(case)
    qualified = set()

    def admit(pool):
        if pool in qualified or not approved_pools(
            pools[pool],
            ledger.receipts(),
            routes,
            tokenizer,
            "live",
            calibration=calibration,
        ):
            return []
        qualified.add(pool)
        print(f"Live canaries qualified {pool}", flush=True)
        return [c for c in pools[pool] if not c["canary"] and not canaries_only]

    pending = [c for c in cases if c["canary"]]
    for pool in pools:
        pending.extend(admit(pool))
    run_live(
        ledger,
        pending,
        routes,
        key,
        after_receipt=lambda case: admit(case["pool"]) if case["canary"] else [],
    )
    return qualified


def run_batch_waves(
    args, digest, routes, cases, *, provider_max=False, calibration=False
):
    tokenizer, _ = tokenizer_for(args.repo)
    page_limit = 1 if provider_max else 500
    with closing(Ledger(args.manifest.parent, digest)) as ledger:
        submit_batch(
            ledger, "canary", routes, [case for case in cases if case["canary"]]
        )
        collect_batch(
            ledger, "canary", routes, args.batch_wait_seconds, page_limit=page_limit
        )
        qualified = approved_pools(
            cases,
            ledger.receipts(),
            routes,
            tokenizer,
            "batch",
            calibration=calibration,
        )
        print(f"Batch canaries qualified {', '.join(sorted(qualified))}", flush=True)
        if not args.canaries_only:
            submit_batch(
                ledger,
                "sample",
                routes,
                [
                    case
                    for case in cases
                    if not case["canary"] and case["pool"] in qualified
                ],
            )
            collect_batch(
                ledger, "sample", routes, args.batch_wait_seconds, page_limit=page_limit
            )
        return qualified


def run(args):
    source = args.manifest.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    require_approval(digest, args.approved_sha256)
    manifest = json.loads(source)
    max_usd = Decimal(manifest["max_usd"])
    quote = Decimal(manifest["quote_usd"])
    completion_policy = manifest.get("completion_policy", "64k")
    from .judge_teacher_sample import PROFILE, validate_batch_routes
    from .text_pilot_judges import read_policy, stage_quote

    policy = read_policy(manifest, None)

    profile, cases = manifest["profile"], manifest["cases"]
    if (
        profile not in {"text-cost-v1", PROFILE}
        or (profile == "text-cost-v1" and len(cases) != 264)
        or (profile == PROFILE and not cases)
        or len({case["id"] for case in cases}) != len(cases)
        or completion_policy not in {"64k", "provider_max"}
        or not max_usd.is_finite()
        or not quote.is_finite()
        or not 0 < quote <= max_usd
        or sum(Decimal(case["upper_usd"]) for case in manifest["cases"]) != quote
    ):
        raise ValueError("Invalid reviewed scope or quote")
    routes = manifest["routes"]
    validate_batch_routes(routes)
    if profile == PROFILE:
        with ThreadPoolExecutor(max_workers=len(routes)) as workers:
            live_catalog = dict(
                zip(
                    routes,
                    workers.map(
                        lambda name: catalog_route(
                            name,
                            (routes[name]["catalog_model"], routes[name]["provider"]),
                        ),
                        routes,
                    ),
                    strict=True,
                )
            )
    else:
        live_catalog = catalog()
    if routes != live_catalog:
        raise ValueError("Pinned catalog terms changed; review a new manifest")
    tokenizer, hashes = tokenizer_for(args.repo)
    if hashes != manifest["tokenizer_hashes"]:
        raise ValueError("The tokenizer differs from the approved manifest")
    key = credential(args.env_file)
    usage = key_usage(key)
    if (
        usage["limit_remaining"] is not None
        and Decimal(str(usage["limit_remaining"])) < quote
    ):
        raise ValueError("Insufficient remaining OpenRouter key allowance")
    os.environ[KEY_NAME] = key
    cases = manifest["cases"]
    live = [c for c in cases if routes[c["teacher"]]["transport"] == "live"]
    medium = [c for c in cases if routes[c["teacher"]]["transport"] == "batch"]
    with (
        closing(Ledger(args.manifest.parent, digest)) as ledger,
        ThreadPoolExecutor(max_workers=1) as batch_worker,
    ):
        if not ledger.db.execute(
            "SELECT 1 FROM meta WHERE key='usage_before'"
        ).fetchone():
            ledger.value("usage_before", usage)
            ledger.value("collection_started_at", time.time())
        batch_result = batch_worker.submit(
            run_batch_waves,
            args,
            digest,
            routes,
            medium,
            provider_max=completion_policy == "provider_max",
            calibration=profile == PROFILE,
        )
        live_pools = run_live_waves(
            ledger,
            live,
            routes,
            tokenizer,
            key,
            args.canaries_only,
            calibration=profile == PROFILE,
        )
        ledger.value("qualified_pools", sorted(live_pools))
        try:
            batch_pools = batch_result.result()
            ledger.value("qualified_pools", sorted(live_pools | batch_pools))
        finally:
            ledger.value("usage_after", key_usage(key))
            ledger.value("collection_finished_at", time.time())
    if policy is not None:
        print(canonical(stage_quote(args.repo, args.manifest)))
