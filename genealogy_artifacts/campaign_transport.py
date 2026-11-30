"""OpenRouter Batch requests and durable result reconciliation."""

import json
import os
import re
import time
from email.utils import parsedate_to_datetime

from requests import RequestException

from .campaign_store import record, record_group
from .recipe import canonical
from .responses import chat_request, parse_chat_response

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


def submit(session, route, body, timeout):
    response = session.post(
        BATCHES,
        data=body,
        headers={**auth(route), "Content-Type": "application/json"},
        timeout=timeout,
    )
    response.raise_for_status()
    if response.status_code != 202:
        raise ValueError(
            f"Unexpected Batch submission response HTTP {response.status_code}"
        )
    return response.json()


def find_metadata(session, route, provider_id, *, created):
    """Look up a candidate without retrieving inline results."""
    params = {
        "limit": 100,
        "created_after": max(0, int(created) - 120),
        "created_before": int(created) + 180,
    }
    for _ in range(100):
        response = session.get(BATCHES, params=params, headers=auth(route), timeout=15)
        response.raise_for_status()
        page = response.json()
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
    return {
        "data": metadata.pop("results", None) or [],
        "has_more": False,
        "next_cursor": None,
    }, metadata


def poll(session, route, job, timeout):
    url = f"{BATCHES}/{batch_id(job['provider_id'])}"
    params = {"limit": 500}
    if job["cursor"]:
        params["cursor"] = job["cursor"]
    response = session.get(
        f"{url}/results", params=params, headers=auth(route), timeout=timeout
    )
    if response.status_code == 413:
        return inline_results(session, route, url, timeout)
    response.raise_for_status()
    page = response.json()
    metadata = None
    if not job["provider_name"] or (
        not job["cursor"] and not page["data"] and not page["has_more"]
    ):
        if not page["data"]:
            response = session.get(url, headers=auth(route), timeout=timeout)
            response.raise_for_status()
            metadata = response.json()
        else:
            metadata = find_metadata(
                session, route, job["provider_id"], created=job["created"]
            )
    if metadata is None and not page["has_more"]:
        try:
            candidate = find_metadata(
                session, route, job["provider_id"], created=job["created"]
            )
        except (RequestException, ValueError, KeyError, TypeError):
            # Settlement telemetry can lag result delivery. Retain the result page.
            pass
        else:
            if candidate.get("status") in FINAL:
                metadata = candidate
    return page, metadata


def validate_metadata(meta, route, settings, provider_id, count):
    if (
        batch_id(meta["id"]) != provider_id
        or meta["endpoint"] != CHAT
        or meta["model"] not in {route["model"], route["model"] + ":batch"}
        or meta["request_counts"]["total"] != count
        or meta["provider"] not in (None, settings["provider_name"])
    ):
        raise ValueError(
            f"Batch metadata does not match pinned route or claim: {provider_id}"
        )


def import_page(db, job, route, settings, page, metadata, tokenizer):
    local_id = job["id"]
    provider = job["provider_name"]
    if metadata is not None:
        count = db.execute(
            "SELECT COUNT(*) FROM requests WHERE batch=?", (local_id,)
        ).fetchone()[0]
        validate_metadata(metadata, route, settings, job["provider_id"], count)
        provider = metadata["provider"]
        if metadata["status"] not in FINAL:
            return False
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
    entries = {}
    for item in page["data"]:
        request_id = item["custom_id"]
        request = db.execute(
            "SELECT row,state FROM requests WHERE id=? AND batch=?",
            (request_id, local_id),
        ).fetchone()
        if request is None:
            raise ValueError(f"Batch returned an unclaimed request ID: {request_id}")
        if request["state"] == "batch":
            entries.setdefault(request_id, (request["row"], item))
    if not job["confirmed"]:
        if not entries:
            raise ValueError("Unconfirmed Batch has no matching results")
        db.execute("UPDATE batches SET confirmed=1 WHERE id=?", (local_id,))
    verified = []
    for request_id, (raw, item) in entries.items():
        payload = None
        error = "batch_row_error"
        row = json.loads(raw)
        response = item.get("response") or {}
        if not item.get("error") and response.get("status_code") == 200:
            try:
                body = dict(response["body"])
                if body.get("provider") is None:
                    body["provider"] = provider
                payload = parse_chat_response(batch_route, row, body, transport="batch")
                payload["generation"]["batch_id"] = job["provider_id"]
            except (TypeError, IndexError, KeyError, ValueError):
                error = "batch_invalid_response"
        verified.append((request_id, row, payload, error))
    record_group(db, verified, tokenizer, "batch", batch=local_id)
    if page["has_more"]:
        db.execute(
            "UPDATE batches SET cursor=?,provider_name=?,next_poll=0 WHERE id=?",
            (cursor, provider, local_id),
        )
    else:
        if metadata:
            usage = metadata.get("usage") or {}
            cost = usage.get("cost")
            if type(cost) in (int, float) and cost >= 0:
                db.execute("UPDATE batches SET cost=? WHERE id=?", (cost, local_id))
        finish_batch(
            db,
            local_id,
            tokenizer,
            f"batch_{metadata['status']}"
            if metadata and not entries
            else "batch_missing_result",
        )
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
