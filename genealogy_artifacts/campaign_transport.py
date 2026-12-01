"""OpenRouter Batch requests and durable result reconciliation."""

import json
import os
import re
import time
from email.utils import parsedate_to_datetime
from typing import NamedTuple

from requests import RequestException

from .campaign_store import record, record_group
from .recipe import canonical
from .responses import bounded_json, chat_request, parse_chat_response

BATCHES = "https://openrouter.ai/api/v1/batches"
CHAT = "/v1/chat/completions"
FINAL = {"completed", "failed", "cancelled", "expired"}


def retry_after(response, default):
    try:
        raw = response.headers["Retry-After"]
        delay = (
            float(raw)
            if raw.isdecimal()
            else parsedate_to_datetime(raw).timestamp() - time.time()
        )
        return max(delay, 0.01)
    except (KeyError, ValueError, TypeError, OverflowError):
        return default


def auth(route):
    return {"Authorization": f"Bearer {os.environ[route['api_key_env']]}"}


def batch_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value):
        raise ValueError("Invalid OpenRouter batch ID")
    return value


def batch_body(route, settings, candidates):
    body = {
        "endpoint": CHAT,
        "model": route["model"],
        "provider": {"only": [settings["provider"]], "allow_fallbacks": False},
        "requests": [],
    }
    size = len(canonical(body).encode())
    ids = []
    for request in candidates:
        row = json.loads(request["row"])
        item = {"custom_id": request["id"], "body": chat_request(route, row)}
        item["body"].pop("model")
        size += len(canonical(item).encode()) + 1
        if size > settings["chunk_bytes"]:
            if not ids:
                raise ValueError(f"Batch request {request['id']} exceeds chunk_bytes")
            break
        ids.append(request["id"])
        body["requests"].append(item)
    return ids, canonical(body).encode()


def submit(session, route, body, timeout, *, response_limit=None):
    streaming = {"stream": True} if response_limit is not None else {}
    response = session.post(
        BATCHES,
        data=body,
        headers={**auth(route), "Content-Type": "application/json"},
        timeout=timeout,
        **streaming,
    )
    if response.status_code != 202:
        with response:
            response.raise_for_status()
            raise ValueError(
                f"Unexpected Batch submission response HTTP {response.status_code}"
            )
    return (
        response.json()
        if response_limit is None
        else bounded_json(response, response_limit)
    )


def find_metadata(session, route, provider_id, *, created, response_limit=None):
    """Look up a candidate without retrieving inline results."""
    params = {
        "limit": 100,
        "created_after": max(0, int(created) - 120),
        "created_before": int(created) + 180,
    }
    streaming = {"stream": True} if response_limit is not None else {}
    for _ in range(100):
        response = session.get(
            BATCHES,
            params=params,
            headers=auth(route),
            timeout=15,
            **streaming,
        )
        if response_limit is None:
            response.raise_for_status()
            page = response.json()
        else:
            page = bounded_json(response, response_limit)
        for entry in page["data"]:
            if entry["id"] == provider_id:
                return entry
        if not page["has_more"]:
            break
        params["after"] = page["last_id"]
    raise ValueError(
        f"Batch {provider_id} is outside the claim's reconciliation window"
    )


def inline_results(session, route, url, timeout):
    # OpenRouter offers inline results when a single row exceeds the page limit.
    # Keep this fallback bounded even when a job contains many such rows.
    with session.get(
        url, headers=auth(route), timeout=timeout, stream=True
    ) as response:
        response.raise_for_status()
        payload = bytearray()
        for chunk in response.iter_content(64 * 1024):
            if len(payload) + len(chunk) > 8 * 1024 * 1024:
                raise ValueError("Inline Batch results exceed the 8 MiB recovery limit")
            payload.extend(chunk)
    metadata = json.loads(payload)
    if not isinstance(metadata, dict):
        raise ValueError("Inline Batch response must be an object")
    return {
        "data": metadata.pop("results", None) or [],
        "has_more": False,
        "next_cursor": None,
    }, metadata


def poll(session, route, job, timeout, *, response_limit=None, page_limit=500):
    url = f"{BATCHES}/{batch_id(job['provider_id'])}"
    params = {"limit": page_limit}
    if job["cursor"]:
        params["cursor"] = job["cursor"]
    streaming = {"stream": True} if response_limit is not None else {}
    response = session.get(
        f"{url}/results",
        params=params,
        headers=auth(route),
        timeout=timeout,
        **streaming,
    )
    if response.status_code == 413:
        response.close()
        return inline_results(session, route, url, timeout)
    if response_limit is None:
        response.raise_for_status()
        page = response.json()
    else:
        page = bounded_json(response, response_limit)
    metadata = None
    metadata_limit = 1 << 20 if response_limit is not None else None
    if not job["provider_name"] or (
        not job["cursor"] and not page["data"] and not page["has_more"]
    ):
        if not page["data"]:
            inline_page, metadata = inline_results(session, route, url, timeout)
            if inline_page["data"]:
                page = inline_page
        else:
            metadata = find_metadata(
                session,
                route,
                job["provider_id"],
                created=job["created"],
                response_limit=metadata_limit,
            )
    if metadata is None and not page["has_more"]:
        try:
            candidate = find_metadata(
                session,
                route,
                job["provider_id"],
                created=job["created"],
                response_limit=metadata_limit,
            )
        except (RequestException, ValueError, KeyError, TypeError):
            # Settlement telemetry can lag result delivery. Retain the result page.
            pass
        else:
            if candidate.get("status") in FINAL:
                metadata = candidate
    return page, metadata


def validate_metadata(meta, route, settings, provider_id, count):
    metadata_model = settings.get("metadata_model")
    allowed_models = (
        {metadata_model}
        if metadata_model is not None
        else {route["model"], route["model"] + ":batch"}
    )
    if (
        batch_id(meta["id"]) != provider_id
        or meta["endpoint"] != CHAT
        or meta["model"] not in allowed_models
        or meta["request_counts"]["total"] != count
        or meta["provider"] not in (None, settings["provider_name"])
    ):
        raise ValueError(
            f"Batch metadata does not match pinned route or claim: {provider_id}"
        )


class ResultPage(NamedTuple):
    entries: list
    provider: str | None
    cursor: str | None
    has_more: bool
    metadata: dict | None


def prepare_page(db, job, route, settings, page, metadata):
    local_id = job["id"]
    provider = job["provider_name"]
    if metadata is not None:
        count = db.execute(
            "SELECT COUNT(*) FROM requests WHERE batch=?", (local_id,)
        ).fetchone()[0]
        validate_metadata(metadata, route, settings, job["provider_id"], count)
        provider = metadata["provider"]
        if metadata["status"] not in FINAL:
            return None
    cursor = page["next_cursor"]
    if page["has_more"] and (not cursor or cursor == job["cursor"]):
        raise ValueError("Batch result page is missing a progressing cursor")

    batch_route = {
        **route,
        "endpoint": BATCHES,
        "provider": settings["provider"],
        "provider_name": settings["provider_name"],
        "model": settings.get("result_model", route["model"]),
    }
    # Check every custom ID before accepting a provisional attachment or any row.
    entries = {}
    for item in page["data"]:
        entries.setdefault(item["custom_id"], item)
    requests = {}
    ids = list(entries)
    for offset in range(0, len(ids), 256):
        group = ids[offset : offset + 256]
        placeholders = ",".join("?" for _ in group)
        for request_id, state, response_format, judge_kind in db.execute(
            "SELECT id,state,json_extract(row,'$.response_format'),"
            "json_extract(row,'$.judge_kind') FROM requests "
            f"WHERE batch=? AND id IN ({placeholders})",
            (local_id, *group),
        ):
            item = entries[request_id]
            entries[request_id] = None
            if state == "batch":
                requests[request_id] = response_format, judge_kind, item
    if any(item is not None for item in entries.values()):
        raise ValueError("Batch returned an unclaimed request ID")
    if not job["confirmed"] and not requests:
        raise ValueError("Unconfirmed Batch has no matching results")
    verified = []
    for request_id in ids:
        if request_id not in requests:
            continue
        response_format, judge_kind, item = requests[request_id]
        payload = None
        error = "batch_row_error"
        row = {
            "request_id": request_id,
            "response_format": response_format,
            "judge_kind": judge_kind,
        }
        response = item.get("response") or {}
        if (
            not item.get("error")
            and isinstance(response, dict)
            and response.get("status_code") == 200
        ):
            try:
                body = dict(response["body"])
                if body.get("provider") is None:
                    body["provider"] = provider
                payload = parse_chat_response(batch_route, row, body, transport="batch")
                payload["generation"]["batch_id"] = job["provider_id"]
            except (TypeError, IndexError, KeyError, ValueError):
                error = "batch_invalid_response"
        # Keep prompt rows in SQLite until a verifier has room for them.
        verified.append((request_id, canonical(payload) if payload else None, error))
    if metadata is not None and not page["has_more"]:
        completed = metadata["request_counts"].get("completed", 0)
        if type(completed) is int and completed > 0:
            (received,) = db.execute(
                "SELECT COUNT(*) FROM requests WHERE batch=? "
                "AND (state IN ('done','judge_wait','judge_queued') "
                "OR disposition='batch_invalid_response')",
                (local_id,),
            ).fetchone()
            received += sum(
                payload is not None or error == "batch_invalid_response"
                for _, payload, error in verified
            )
            if received < completed:
                return None  # Results can lag the terminal metadata.
    return ResultPage(verified, provider, cursor, page["has_more"], metadata)


def finish_page(db, job, page, tokenizer):
    local_id = job["id"]
    if not job["confirmed"]:
        db.execute("UPDATE batches SET confirmed=1 WHERE id=?", (local_id,))
    metadata = page.metadata
    if page.has_more:
        db.execute(
            "UPDATE batches SET cursor=?,provider_name=?,next_poll=0 WHERE id=?",
            (page.cursor, page.provider, local_id),
        )
    else:
        if metadata:
            usage = metadata.get("usage")
            cost = usage.get("cost") if isinstance(usage, dict) else None
            if type(cost) in (int, float) and cost >= 0:
                db.execute("UPDATE batches SET cost=? WHERE id=?", (cost, local_id))
        finish_batch(
            db,
            local_id,
            tokenizer,
            f"batch_{metadata['status']}"
            if metadata and not page.entries
            else "batch_missing_result",
        )


def import_page(db, job, route, settings, page, metadata, tokenizer, *, metrics=None):
    prepared = prepare_page(db, job, route, settings, page, metadata)
    if prepared is None:
        return False
    entries = []
    for request_id, payload, error in prepared.entries:
        (raw,) = db.execute(
            "SELECT row FROM requests WHERE id=?", (request_id,)
        ).fetchone()
        entries.append(
            (
                request_id,
                json.loads(raw),
                json.loads(payload) if payload else None,
                error,
            )
        )
    record_group(db, entries, tokenizer, "batch", batch=job["id"], metrics=metrics)
    finish_page(db, job, prepared, tokenizer)
    return True


def finish_batch(db, local_id, tokenizer, reason):
    missing = False
    for request_id, raw in db.execute(
        "SELECT id,row FROM requests WHERE batch=? AND state='batch'",
        (local_id,),
    ):
        missing = True
        record(
            db,
            request_id,
            json.loads(raw),
            None,
            tokenizer,
            "batch",
            batch=local_id,
            error=reason,
        )
    db.execute(
        "UPDATE batches SET state='done',error=?,finished=? WHERE id=?",
        (reason if missing else None, time.time(), local_id),
    )
