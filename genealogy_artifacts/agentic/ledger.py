"""Commit receipts before actions and replay committed events after interruption."""

import asyncio
import os
import sqlite3
import time
from contextlib import closing, contextmanager, nullcontext
from datetime import date
from decimal import Decimal, InvalidOperation
from math import inf, isfinite, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import requests

from ..campaign_transport import auth, retry_after
from ..judge_policy import KNOWLEDGE_AGENT
from ..recipe import canonical, checksum, identity, read_json, require_approval
from ..responses import bounded_json
from .sources import (
    CURRICULA,
    LOGGED,
    SOURCES,
    areal_database,
    canary_provenance,
    normalized_prompt,
    strict_json,
    validate_calls,
    validate_tools,
)
from .workers import RUNNERS, Worker, WorkerError

TEACHERS = {
    "large": ("mistralai/mistral-large-4-0", "mistral/zdr", "Mistral"),
    "inkling": (
        "thinkingmachines/inkling-2-small",
        "primeintellect/fp4",
        "PrimeIntellect",
    ),
}
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
SCHEMA = """
CREATE TABLE config (spec TEXT NOT NULL);
CREATE TABLE material (payload TEXT NOT NULL);
CREATE TABLE episodes (
    id TEXT PRIMARY KEY, teacher TEXT NOT NULL, source TEXT NOT NULL,
    family TEXT NOT NULL, partition TEXT NOT NULL, task TEXT NOT NULL,
    UNIQUE(teacher, source, family, task)
);
CREATE TABLE billing (
    request TEXT PRIMARY KEY, episode TEXT NOT NULL REFERENCES episodes(id),
    metadata TEXT NOT NULL
);
CREATE TABLE events (
    episode TEXT NOT NULL REFERENCES episodes(id), seq INTEGER NOT NULL,
    kind TEXT NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY(episode, seq)
) WITHOUT ROWID;
"""


def implementation_pin():
    root = Path(__file__).parent
    dependencies = (
        "campaign_transport.py",
        "judge_policy.py",
        "judge_queue.py",
        "recipe.py",
        "responses.py",
        "frozen.py",
        "posttrain_cache.py",
        "posttrain_data.py",
        "tokenization.py",
    )
    files = [*root.glob("*.py"), *(root.parent / name for name in dependencies)]
    return identity(
        {str(path.relative_to(root.parent)): checksum(path) for path in sorted(files)}
    )


def open_ledger(path):
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA synchronous=FULL")
    return db


def event(db, episode, kind, body):
    prev = db.execute(
        "SELECT seq,digest FROM events WHERE episode=? ORDER BY seq DESC LIMIT 1",
        (episode,),
    ).fetchone()
    seq, parent = (prev["seq"] + 1, prev["digest"]) if prev else (0, episode)
    digest = identity([parent, seq, kind, body])
    with db:
        db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?)",
            (episode, seq, kind, canonical(body), digest),
        )
    return digest


def read_events(db, episode):
    parent = episode
    result = []
    for seq, row in enumerate(
        db.execute(
            "SELECT seq,kind,body,digest FROM events WHERE episode=? ORDER BY seq",
            (episode,),
        )
    ):
        body = strict_json(row["body"])
        digest = identity([parent, seq, row["kind"], body])
        if row["seq"] != seq or row["digest"] != digest:
            raise ValueError(f"Broken event chain for {episode} at sequence {seq}")
        result.append((row["kind"], body, digest))
        parent = digest
    return result


def inventory(spec, manifest, held_out, references):
    if (spec["version"], manifest["version"], held_out["version"]) != (1, 1, 1):
        raise ValueError("Unsupported agentic contract version")
    for name, value in (
        ("manifest", manifest),
        ("held_out", held_out),
        ("references", references),
    ):
        require_approval(identity(value), spec[f"{name}_sha256"])
    date.fromisoformat(spec["template_date"])
    if spec["mode"] not in {"offline", "canary"}:
        raise ValueError("Unsupported agentic run mode")
    for name, maximum in (
        ("max_tokens", 8192),
        ("max_turns", 512),
        ("timeout", 3600),
        ("max_request_bytes", 4 << 20),
        ("max_observation_bytes", 4 << 20),
    ):
        if type(spec[name]) is not int or not 0 < spec[name] <= maximum:
            raise ValueError(f"Invalid {name}")
    exclusions = {
        field: set(held_out[field])
        for field in ("families", "upstream_ids", "prompt_sha256")
    }
    tasks = manifest["tasks"]
    ids, partitions = set(), {}
    counts, prompt_families, logged_prefixes = {}, {}, set()
    for task in tasks:
        source, family, partition = (task[k] for k in ("source", "family", "partition"))
        if source not in SOURCES or partition not in {"primary", "reserve"}:
            raise ValueError("Unknown source or partition")
        task_id = task["id"]
        if (
            not all(
                isinstance(task[k], str) and task[k]
                for k in ("id", "upstream_id", "family", "prompt_sha256")
            )
            or task_id in ids
        ):
            raise ValueError("Missing or duplicate task identity")
        if family in partitions and partitions[family] != (source, partition):
            raise ValueError("Family overlaps sources or primary/reserve manifests")
        partitions[family] = source, partition
        fingerprint = task["prompt_sha256"]
        previous_family = prompt_families.setdefault(fingerprint, family)
        if previous_family != family:
            raise ValueError("A normalized prompt appears under multiple families")
        limit = 3 if source == "knowledge-agent" else 1
        counts[family] = counts.get(family, 0) + 1
        if counts[family] > limit:
            raise ValueError("Family exceeds the eligible prefix limit")
        if (
            family in exclusions["families"]
            or task["upstream_id"] in exclusions["upstream_ids"]
            or task["prompt_sha256"] in exclusions["prompt_sha256"]
        ):
            raise ValueError(f"Held-out task {task_id}")
        if source == "areal-rl":
            start = task["start"]
            areal_database(start, start["data_root"], start["db_sha256"])
        if source in LOGGED:
            if normalized_prompt(task["start"]["messages"]) != task["prompt_sha256"]:
                raise ValueError("Logged prompt fingerprint differs")
            if task_id not in references:
                raise ValueError("Missing verifier reference")
            prefix = identity(
                [source, task["start"]["messages"], task["start"]["tools"]]
            )
            if prefix in logged_prefixes:
                raise ValueError("Duplicate logged prefix")
            logged_prefixes.add(prefix)
            validate_tools(task["start"]["tools"])
        ids.add(task_id)
    if set(references) - ids:
        raise ValueError("Unexpected verifier reference")
    return tasks


def validate_canary_path(path, spec):
    approved = Path(spec["ledger_path"])
    if not approved.is_absolute() or approved != path.resolve():
        raise ValueError("Canary ledger path differs from the approved campaign")


def plan(path, spec_path, manifest_path, held_out_path, references_path, approval):
    spec, manifest, held_out, references = [
        read_json(p) for p in (spec_path, manifest_path, held_out_path, references_path)
    ]
    tasks = inventory(spec, manifest, held_out, references)
    digest = identity(spec)
    report = {
        "spec_sha256": digest,
        "mode": spec["mode"],
        "implementation_sha256": implementation_pin(),
        "candidate_counts": {s: sum(t["source"] == s for t in tasks) for s in SOURCES},
        "qualified_for_launch": False,
        "quotas_per_teacher": {s: tokens for s, (_, tokens) in SOURCES.items()},
        "curricula": CURRICULA,
        "missing_runners": sorted(SOURCES.keys() - RUNNERS),
        "offline_qualified_sources": ["dolci", "scienceworld"],
    }
    if approval is None:
        return report
    require_approval(digest, approval)
    if path.exists():
        raise FileExistsError(path)
    if not tasks or any(task["source"] not in RUNNERS for task in tasks):
        raise ValueError("Approved manifest has no tasks or an unavailable runner")
    if spec["mode"] == "canary":
        validate_canary_path(path, spec)
        require_approval(implementation_pin(), spec["implementation_sha256"])
        if not any(
            held_out[field] for field in ("families", "upstream_ids", "prompt_sha256")
        ):
            raise ValueError("Canary requires the approved held-out inventory")
        for task in tasks:
            if task["source"] not in report["offline_qualified_sources"]:
                raise ValueError(
                    f"Source has yet to pass offline qualification: {task['source']}"
                )
            revision = SOURCES[task["source"]][0]
            if not revision or task.get("source_revision") != revision:
                raise ValueError(
                    f"Missing or mismatched source revision for {task['id']}"
                )
            canary_provenance(task, references.get(task["id"]))
        if any(
            sum(t["source"] == source and t["partition"] == "primary" for t in tasks)
            > 2
            for source in SOURCES
        ):
            raise ValueError("Initial canary allows at most two cases per pair")
        duration = spec["max_episode_seconds"]
        if type(duration) is not int or not 0 < duration <= 3600:
            raise ValueError("Invalid canary episode duration")
        for key in ("max_total_usd", "max_episode_usd"):
            positive_decimal(spec[key])
        for teacher in TEACHERS:
            for key in ("prompt", "completion"):
                positive_decimal(spec["prices"][teacher][key])
        with requests.Session() as session:
            verify_routes(session, spec)
    for task in tasks:
        with Worker(timeout=spec["timeout"]) as worker:
            worker.call("health", source=task["source"])
            initial = worker.call(
                "reset",
                source=task["source"],
                start=task["start"],
                reference=references.get(task["id"]),
            )
            if spec["mode"] == "canary":
                prompt_digest = normalized_prompt(initial["messages"])
                if prompt_digest != task["prompt_sha256"]:
                    raise ValueError(
                        f"Native prompt fingerprint differs for {task['id']}"
                    )
                if identity(initial["tools"]) != task["schema_sha256"]:
                    raise ValueError(
                        f"Native schema fingerprint differs for {task['id']}"
                    )
    with TemporaryDirectory(dir=path.parent) as scratch:
        pending = Path(scratch) / "ledger.sqlite"
        pending.touch(mode=0o600)
        create_ledger(
            pending,
            spec,
            digest,
            tasks,
            references,
            material=(manifest, held_out, references),
        )
        os.link(pending, path)
    return report


def episode_rows(digest, tasks, references):
    for task in tasks:
        for teacher in TEACHERS:
            yield (
                identity([digest, teacher, task["id"]]),
                teacher,
                task["source"],
                task["family"],
                task["partition"],
                canonical({**task, "reference": references.get(task["id"])}),
            )


def approved_roster(db, spec, *, verify_sources=False):
    # Pre-review offline evidence used the original ledger shape.
    has_material = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='material'"
    ).fetchone()
    material = (
        db.execute("SELECT payload FROM material").fetchone() if has_material else None
    )
    rows = list(db.execute("SELECT * FROM episodes ORDER BY partition,source,id"))
    if material is None:
        if spec["mode"] != "offline" or has_material:
            raise ValueError("Missing approved ledger material")
        return rows
    manifest, held_out, references = strict_json(material[0])
    tasks = inventory(spec, manifest, held_out, references)
    if verify_sources and spec["mode"] == "canary":
        for task in tasks:
            if task.get("source_revision") != SOURCES[task["source"]][0]:
                raise ValueError("Ledger source revision differs from the release lock")
            canary_provenance(task, references.get(task["id"]))
    expected = {
        item[0]: item for item in episode_rows(identity(spec), tasks, references)
    }
    if {row["id"]: tuple(row) for row in rows} != expected:
        raise ValueError(
            "Ledger roster or private references differ from the approved manifest"
        )
    return rows


def create_ledger(path, spec, digest, tasks, references, *, material=None):
    with closing(open_ledger(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
        db.execute("INSERT INTO config VALUES (?)", (canonical(spec),))
        if material is not None:
            db.execute("INSERT INTO material VALUES (?)", (canonical(material),))
        db.executemany(
            "INSERT INTO episodes VALUES (?,?,?,?,?,?)",
            episode_rows(digest, tasks, references),
        )
        db.commit()


def positive_decimal(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Expected a finite billing limit") from error
    if not amount.is_finite() or amount <= 0:
        raise ValueError("Expected a positive finite billing limit")
    return amount


def reserved_usd(spec, teacher, body):
    if spec["mode"] == "offline":
        return Decimal(0)
    model, _, _ = TEACHERS[teacher]
    # Reserve the pinned provider context ceiling rather than estimating BPE usage.
    input_ceiling = {
        "mistralai/mistral-large-4-0": 1_048_576,
        "thinkingmachines/inkling-2-small": 1_048_576,
    }[model]
    price = spec["prices"][teacher]
    return Decimal(input_ceiling) * positive_decimal(price["prompt"]) + Decimal(
        body["max_tokens"]
    ) * positive_decimal(price["completion"])


def response_cost(response, reserved=None):
    usage = response.get("usage")
    if not isinstance(usage, dict) or usage.get("cost") is None:
        return reserved
    try:
        amount = Decimal(str(usage["cost"]))
    except InvalidOperation:
        return reserved
    return amount if amount.is_finite() and amount >= 0 else reserved


def receipt_cost(response, teacher):
    model, _, provider = TEACHERS[teacher]
    if response.get("model") == model and response.get("provider") == provider:
        return response_cost(response)
    return None


def spending(db, episode=None):
    sql = """
        SELECT e.episode,p.teacher,e.kind,e.body FROM events e
        JOIN episodes p ON p.id=e.episode
        WHERE e.kind IN ('request','receipt','rate_limit','not_sent','settlement')
    """
    parameters = ()
    if episode is not None:
        sql += " AND e.episode=?"
        parameters = (episode,)
    balances = {}
    for key, teacher, kind, raw in db.execute(
        sql + " ORDER BY e.episode,e.seq", parameters
    ):
        body = strict_json(raw)
        identifier = key, body["id"]
        if kind == "request":
            balances[identifier] = Decimal(body["reserved_usd"])
        elif kind in {"rate_limit", "not_sent"}:
            balances.pop(identifier)
        elif kind == "receipt":
            cost = receipt_cost(body["raw"], teacher)
            if cost is not None:
                balances[identifier] = cost
        else:
            balances[identifier] = Decimal(body["metadata"]["total_cost"])
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='billing'").fetchone():
        for key, request, metadata in db.execute(
            "SELECT episode,request,metadata FROM billing"
        ):
            if (key, request) in balances:
                balances[key, request] = Decimal(strict_json(metadata)["total_cost"])
    return sum(balances.values(), Decimal(0))


class RateLimited(Exception):
    def __init__(self, delay):
        self.delay = delay


def verify_routes(session, spec):
    for teacher, (model, route, provider) in TEACHERS.items():
        response = session.get(
            f"https://openrouter.ai/api/v1/models/{model}/endpoints",
            timeout=30,
            stream=True,
        )
        endpoints = bounded_json(response, 1 << 20)["data"]["endpoints"]
        matching = [entry for entry in endpoints if entry["tag"] == route]
        if len(matching) != 1:
            raise ValueError(f"Pinned route is unavailable for {teacher}")
        (endpoint,) = matching
        if (
            endpoint["name"] != spec["prices"][teacher]["endpoint_name"]
            or endpoint["provider_name"] != provider
            or endpoint["context_length"] > 1_048_576
            or endpoint["max_completion_tokens"] < spec["max_tokens"]
            or not {"tools", "tool_choice", "include_reasoning"}.issubset(
                endpoint["supported_parameters"]
            )
        ):
            raise ValueError(f"Pinned endpoint capability differs for {teacher}")
        for component, raw in endpoint["pricing"].items():
            if component in {"prompt", "completion", "discount"} or raw is None:
                continue
            try:
                amount = Decimal(str(raw))
            except InvalidOperation as error:
                raise ValueError(
                    f"Unrecognized route price component {component}"
                ) from error
            ceiling = (
                positive_decimal(spec["prices"][teacher]["prompt"])
                if component == "input_cache_read"
                else Decimal(0)
            )
            if not amount.is_finite() or not 0 <= amount <= ceiling:
                raise ValueError(
                    f"Unreserved price component {component} for {teacher}"
                )
        for key in ("prompt", "completion"):
            if positive_decimal(endpoint["pricing"][key]) > positive_decimal(
                spec["prices"][teacher][key]
            ):
                raise ValueError(f"Pinned {key} price increased for {teacher}")


def live_transport(headers, request_id, body, timeout):
    async def completion():
        async with (
            asyncio.timeout(timeout),
            httpx.AsyncClient(timeout=timeout) as client,
        ):
            async with client.stream(
                "POST",
                ENDPOINT,
                json=body,
                headers={**headers, "X-Request-ID": request_id},
            ) as response:
                if response.status_code == 429:
                    raise RateLimited(retry_after(response, 30))
                response.raise_for_status()
                payload = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    if len(payload) + len(chunk) > 2 << 20:
                        raise ValueError(
                            "OpenRouter response exceeds the decoded byte limit"
                        )
                    payload.extend(chunk)
                return strict_json(payload)

    try:
        return asyncio.run(completion())
    except (httpx.HTTPError, TimeoutError) as error:
        raise requests.RequestException(
            "OpenRouter request outcome is unconfirmed"
        ) from error


def unsettled_requests(db):
    pending, receipts = {}, {}
    for episode, teacher, kind, raw in db.execute("""
        SELECT p.id,p.teacher,e.kind,e.body FROM events e
        JOIN episodes p ON p.id=e.episode
        WHERE e.kind IN ('request','rate_limit','not_sent','receipt','settlement')
        ORDER BY p.id,e.seq
    """):
        body = strict_json(raw)
        key = body["id"]
        if kind == "request":
            pending[key] = (episode, teacher, None)
        else:
            pending.pop(key, None)
            if kind == "receipt" and receipt_cost(body["raw"], teacher) is None:
                receipts[key] = (episode, teacher, body["raw"].get("id"))
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='billing'").fetchone():
        for (key,) in db.execute("SELECT request FROM billing"):
            receipts.pop(key, None)
    return pending, receipts


def settle_ambiguous(db, session, entries, *, headers=None):
    """Settle provider costs independently of grading."""
    pending, receipts = unsettled_requests(db)
    candidates = pending | receipts
    if set(entries) - candidates.keys():
        raise ValueError(
            "Reconciliation includes a request that does not need settlement"
        )
    for request_id, entry in entries.items():
        episode, teacher, known_generation = candidates[request_id]
        model, _, provider = TEACHERS[teacher]
        if set(entry) != {"generation_id"}:
            raise ValueError("Reconciliation accepts only a provider generation ID")
        generation_id = entry["generation_id"]
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("Missing provider generation ID")
        if known_generation is not None and known_generation != generation_id:
            raise ValueError("Generation ID differs from the durable response")
        response = session.get(
            "https://openrouter.ai/api/v1/generation",
            params={"id": generation_id},
            headers=headers if headers is not None else live_headers(),
            timeout=30,
            stream=True,
            allow_redirects=False,
        )
        metadata = bounded_json(response, 1 << 20)["data"]
        if (
            metadata["id"] != generation_id
            or metadata["external_user"] != request_id
            or metadata["model"] != model
            or metadata["provider_name"] != provider
        ):
            raise ValueError("Generation metadata does not match the pending request")
        try:
            amount = Decimal(str(metadata["total_cost"]))
        except InvalidOperation as error:
            raise ValueError("Generation cost has not settled") from error
        if not amount.is_finite() or amount < 0:
            raise ValueError("Generation cost has not settled")
        metadata["total_cost"] = str(amount)
        if request_id in pending:
            event(
                db,
                episode,
                "settlement",
                {"id": request_id, "metadata": metadata, "raw": None},
            )
        else:
            with db:
                db.execute(
                    "INSERT INTO billing VALUES (?,?,?)",
                    (request_id, episode, canonical(metadata)),
                )
    return len(entries)


def live_headers():
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise ValueError("Set OPENROUTER_API_KEY before running an approved canary")
    return auth({"api_key_env": "OPENROUTER_API_KEY"})


def message_and_actions(raw, teacher, schemas, seen, max_tokens):
    model, _, provider = TEACHERS[teacher]
    if raw.get("model") != model or raw.get("provider") != provider:
        raise ValueError("Receipt does not match the pinned teacher route")
    if not isinstance(raw.get("id"), str) or not raw["id"]:
        raise ValueError("Receipt lacks a provider generation ID")
    if len(raw["choices"]) != 1:
        raise ValueError("Expected one teacher choice")
    choice = raw["choices"][0]
    if choice["finish_reason"] not in {"stop", "tool_calls"}:
        raise ValueError("Incomplete teacher generation")
    usage = raw.get("usage") or {}
    if usage.get("completion_tokens", 0) > max_tokens:
        raise ValueError("Provider exceeded the completion limit")
    source = choice["message"]
    message = {
        key: source[key]
        for key in (
            "role",
            "content",
            "tool_calls",
            "reasoning",
            "reasoning_content",
            "reasoning_details",
        )
        if key in source
    }
    content = message.get("content")
    if message["role"] != "assistant" or (
        content is not None and not isinstance(content, str)
    ):
        raise ValueError("Invalid assistant message")
    actions = validate_calls(message.get("tool_calls", []), schemas, seen)
    if not actions and not content:
        raise ValueError("Empty assistant message")
    return message, actions


def teacher_body(teacher, messages, tools, max_tokens):
    model, route, _ = TEACHERS[teacher]
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "include_reasoning": True,
        "provider": {
            "order": [route],
            "only": [route],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        **({"tools": tools, "tool_choice": "auto"} if tools else {}),
    }


def limit_provider_price(body, prices):
    maximum = {"request": 0, "image": 0}
    for component in ("prompt", "completion"):
        booked = positive_decimal(prices[component]) * 1_000_000
        number = float(booked)
        if not isfinite(number) or number <= 0:
            raise ValueError("Approved price is outside the provider's numeric range")
        if Decimal(str(number)) > booked:
            number = nextafter(number, -inf)
        maximum[component] = number
    body["provider"]["max_price"] = maximum


def advance(worker, actions, content, spec, source):
    result = worker.call("step", actions=actions, content=content)
    tool_ids = [
        msg["tool_call_id"] for msg in result["messages"] if msg["role"] == "tool"
    ]
    expected = [] if source in LOGGED else [action["id"] for action in actions]
    skipped = result.get("unexecuted", [])
    if skipped:
        if source in LOGGED or not result["terminal"] or tool_ids + skipped != expected:
            raise WorkerError("Worker returned invalid partial tool results")
    elif tool_ids != expected:
        raise WorkerError("Worker did not return the expected tool call IDs")
    if len(canonical(result).encode()) > spec["max_observation_bytes"]:
        raise ValueError("Environment result exceeded observation size limit")
    return result


class ReplayDiverged(ValueError):
    pass


@contextmanager
def route_permit(slot, deadline):
    if slot is None or deadline is None:
        with slot or nullcontext():
            yield True
        return
    remaining = deadline - time.time()
    acquired = remaining > 0 and slot.acquire(timeout=remaining)
    try:
        yield acquired
    finally:
        if acquired:
            slot.release()


def expire_episode(db, key):
    event(db, key, "verdict", {"success": False, "disposition": "episode_time_limit"})
    return "finished"


def run_episode(
    db, spec, episode, transport, *, worker_factory=Worker, route_slot=None
):
    key = episode["id"]
    history = read_events(db, key)
    if history and history[-1][0] == "verdict":
        return "finished"
    if history and history[-1][0] == "judge_pending":
        return "judge_pending"
    if history and history[-1][0] == "request":
        return "ambiguous_request"
    if history and history[-1][0] == "settlement" and history[-1][1]["raw"] is None:
        event(
            db, key, "verdict", {"success": False, "disposition": "receipt_unavailable"}
        )
        return "finished"
    if (
        history
        and history[-1][0] == "rate_limit"
        and history[-1][1]["retry_at"] > time.time()
    ):
        return "rate_limited"

    task = strict_json(episode["task"])
    teacher = episode["teacher"]
    deadline = None
    if spec["mode"] == "canary":
        first = next(
            (body["started_at"] for kind, body, _ in history if kind == "request"),
            time.time(),
        )
        deadline = first + spec["max_episode_seconds"]
    try:
        with worker_factory(timeout=spec["timeout"]) as worker:
            initial = worker.call(
                "reset",
                source=episode["source"],
                start=task["start"],
                reference=task["reference"],
            )
            if spec["mode"] == "canary" and (
                identity(initial["tools"]) != task["schema_sha256"]
                or normalized_prompt(initial["messages"]) != task["prompt_sha256"]
            ):
                raise ReplayDiverged("Live worker differs from approved start contract")
            if history:
                if history[0][:2] != ("reset", initial):
                    raise ReplayDiverged("Replay diverged at reset")
            else:
                event(db, key, "reset", initial)
            messages, tools = list(initial["messages"]), initial["tools"]
            schemas = validate_tools(tools)
            seen = {
                call["id"] for msg in messages for call in msg.get("tool_calls", [])
            }
            target_indexes = []
            pending = None
            result = {"terminal": False}
            for kind, body, _ in history[1:]:
                if kind in {"receipt", "settlement"}:
                    pending = body
                elif kind == "step":
                    msg, actions = message_and_actions(
                        pending["raw"], teacher, schemas, seen, spec["max_tokens"]
                    )
                    result = advance(
                        worker, actions, msg.get("content"), spec, episode["source"]
                    )
                    if result != body:
                        raise ReplayDiverged("Replay diverged at action observation")
                    target_indexes.append(len(messages))
                    messages.extend([msg, *result["messages"]])
                    seen.update(action["id"] for action in actions)
                    pending = None

            while not result["terminal"]:
                ordinal = len(target_indexes)
                if ordinal >= spec["max_turns"]:
                    event(
                        db,
                        key,
                        "verdict",
                        {"success": False, "disposition": "turn_limit"},
                    )
                    return "finished"
                if pending is None:
                    with route_permit(route_slot, deadline) as admitted:
                        if not admitted or (
                            deadline is not None and time.time() >= deadline
                        ):
                            return expire_episode(db, key)
                        body = teacher_body(
                            teacher, messages, tools, spec["max_tokens"]
                        )
                        request_id = identity([key, ordinal])
                        if spec["mode"] == "canary":
                            body["user"] = request_id
                            limit_provider_price(body, spec["prices"][teacher])
                        if len(canonical(body).encode()) > spec["max_request_bytes"]:
                            raise ValueError("Teacher request exceeded the byte limit")
                        reserve = reserved_usd(spec, teacher, body)
                        with db:
                            db.execute("BEGIN IMMEDIATE")
                            if spec["mode"] == "canary" and (
                                spending(db) + reserve
                                > positive_decimal(spec["max_total_usd"])
                                or spending(db, key) + reserve
                                > positive_decimal(spec["max_episode_usd"])
                            ):
                                return "budget_limit"
                            event(
                                db,
                                key,
                                "request",
                                {
                                    "id": request_id,
                                    "sha256": identity(body),
                                    "reserved_usd": str(reserve),
                                    **(
                                        {"started_at": first}
                                        if deadline is not None
                                        else {}
                                    ),
                                },
                            )
                        timeout = spec["timeout"]
                        if deadline is not None:
                            timeout = min(timeout, deadline - time.time())
                            if timeout <= 0:
                                event(db, key, "not_sent", {"id": request_id})
                                return expire_episode(db, key)
                        try:
                            raw = strict_json(
                                canonical(transport(request_id, body, timeout))
                            )
                        except RateLimited as error:
                            event(
                                db,
                                key,
                                "rate_limit",
                                {
                                    "id": request_id,
                                    "retry_at": time.time() + error.delay,
                                },
                            )
                            return "rate_limited"
                        except (requests.RequestException, ValueError):
                            return "ambiguous_request"
                        if not isinstance(raw, dict):
                            return "ambiguous_request"
                        pending = {"id": request_id, "raw": raw}
                        event(db, key, "receipt", pending)

                msg, actions = message_and_actions(
                    pending["raw"], teacher, schemas, seen, spec["max_tokens"]
                )
                result = advance(
                    worker, actions, msg.get("content"), spec, episode["source"]
                )
                event(db, key, "step", result)
                target_indexes.append(len(messages))
                messages.extend([msg, *result["messages"]])
                seen.update(action["id"] for action in actions)
                pending = None

            if result.get("unexecuted"):
                verdict = {"success": False, "disposition": "post_terminal_calls"}
            elif episode["source"] == KNOWLEDGE_AGENT:
                event(db, key, "judge_pending", {"kind": KNOWLEDGE_AGENT})
                return "judge_pending"
            else:
                verdict = worker.call("grade")
            if (
                not isinstance(verdict, dict)
                or type(verdict.get("success")) is not bool
            ):
                raise WorkerError("Verifier returned no conclusive verdict")
            event(db, key, "verdict", verdict)
            return "finished"
    except WorkerError:
        # A receipt or completed action remains replayable after a process crash.
        return "worker_unavailable"
    except (KeyError, TypeError, ValueError) as error:
        event(
            db,
            key,
            "verdict",
            {
                "success": False,
                "detail": str(error),
                "disposition": (
                    "replay_diverged"
                    if isinstance(error, ReplayDiverged)
                    else "invalid_episode"
                ),
            },
        )
        return "finished"
