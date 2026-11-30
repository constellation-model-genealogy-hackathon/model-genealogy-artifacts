"""Durable response collection with explicit handling of ambiguous API retries."""

import json
import os
import sqlite3
from decimal import Decimal, InvalidOperation

from .prompts import normalized
from .recipe import canonical


def response_store(path):
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS responses ("
        "request_id TEXT PRIMARY KEY, state TEXT NOT NULL, payload TEXT)"
    )
    return connection


def independent_response(row, config):
    return {
        "final": row["reference_final"],
        "visible_reasoning": row["reference_reasoning"],
        "actual_model": None,
        "actual_provider": None,
        "generation": {"source": config["sources"][row["domain"]]},
        "status": "complete",
    }


def validate_route(route, row, record):
    if record.get("actual_model") != route["model"]:
        raise ValueError(f"Model mismatch for {row['request_id']}")
    if record.get("actual_provider") != route["provider_name"]:
        raise ValueError(f"Provider mismatch for {row['request_id']}")
    generation = record.get("generation", {})
    if (
        generation.get("parameters") != route["parameters"]
        or generation.get("provider_route") != route["provider"]
        or generation.get("endpoint") != route["endpoint"]
    ):
        raise ValueError(f"Generation settings mismatch for {row['request_id']}")


def save_response(db, row, payload, expected_state=None):
    request_id = row["request_id"]
    serialized = canonical(payload)
    with db:
        if expected_state == "in_flight":
            result = db.execute(
                "UPDATE responses SET state='done', payload=? "
                "WHERE request_id=? AND state='in_flight'",
                (serialized, request_id),
            )
            if result.rowcount != 1:
                raise RuntimeError(f"Request {request_id} lost its in-flight claim")
        else:
            result = db.execute(
                "INSERT OR IGNORE INTO responses VALUES (?, 'done', ?)",
                (request_id, serialized),
            )
            if not result.rowcount:
                state, old = db.execute(
                    "SELECT state, payload FROM responses WHERE request_id=?",
                    (request_id,),
                ).fetchone()
                if state != "done" or old != serialized:
                    raise ValueError(f"Conflicting response for {request_id}")


def claim(db, request_id):
    with db:
        return (
            db.execute(
                "INSERT OR IGNORE INTO responses VALUES (?, 'in_flight', NULL)",
                (request_id,),
            ).rowcount
            == 1
        )


def clear_claim(db, request_id):
    with db:
        db.execute(
            "DELETE FROM responses WHERE request_id=? AND state='in_flight'",
            (request_id,),
        )


def chat_request(route, row):
    return {
        "model": route["model"],
        "messages": [{"role": "user", "content": row["message"]}],
        **route["parameters"],
    }


class ResponseTooLarge(ValueError):
    """A completed HTTP response exceeded the reserved decoded envelope."""


def bounded_json(response, limit):
    with response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_content(64 * 1024):
            if len(body) + len(chunk) > limit:
                raise ResponseTooLarge(
                    "HTTP result exceeds the reserved response bytes"
                )
            body.extend(chunk)
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        from requests.exceptions import JSONDecodeError

        raise JSONDecodeError(error.msg, error.doc, error.pos) from error


def api_response(session, route, row, timeout=180, *, response_limit=None):
    request = chat_request(route, row)
    request["provider"] = {
        "order": [route["provider"]],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    headers = {
        "Authorization": f"Bearer {os.environ[route['api_key_env']]}",
        "X-Request-ID": row["request_id"],
    }
    streaming = {"stream": True} if response_limit is not None else {}
    response = session.post(
        route["endpoint"],
        json=request,
        headers=headers,
        timeout=timeout,
        **streaming,
    )
    if response_limit is None:
        response.raise_for_status()
        raw = response.json()
    else:
        raw = bounded_json(response, response_limit)
    return parse_chat_response(route, row, raw)


def parse_chat_response(route, row, raw, *, transport="live"):
    choice = raw["choices"][0]
    message = choice["message"]
    if not isinstance(message, dict):
        raise ValueError("Chat completion message must be an object")
    payload = {
        "actual_model": raw.get("model"),
        "actual_provider": raw.get("provider"),
        "generation": {
            "parameters": route["parameters"],
            "provider_route": route["provider"],
            "endpoint": route["endpoint"],
            "provider_response_id": raw.get("id"),
            "finish_reason": choice.get("finish_reason"),
            "usage": raw.get("usage"),
        },
        "raw_final_channel": message.get("content"),
        "provider_visible_reasoning": message.get("reasoning"),
        "status": "complete" if choice.get("finish_reason") == "stop" else "incomplete",
    }
    try:
        body = json.loads(message["content"])
        if not isinstance(body, dict):
            raise ValueError("Expected JSON object")
        keys = {"final"}
        if row["response_format"] == "reasoning_and_final":
            keys.add("reasoning")
        if set(body) != keys or any(not isinstance(body[k], str) for k in keys):
            raise ValueError("Unexpected response fields")
        payload.update(final=body["final"], visible_reasoning=body.get("reasoning"))
    except (KeyError, TypeError, ValueError):
        payload.update(final=None, visible_reasoning=None, status="invalid_format")
    if transport == "batch":
        payload["generation"]["transport"] = transport
    validate_route(route, row, payload)
    # Reject values that cannot be stored in the SQLite JSON payload.
    json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return payload


def import_responses(db, rows, stream, config):
    by_id = {row["request_id"]: row for row in rows}
    for line in stream:
        payload = json.loads(line)
        request_id = payload.pop("request_id")
        row = by_id.get(request_id)
        if row is None or row["teacher"] == "independent":
            raise ValueError(f"Import does not match a teacher request {request_id}")
        if payload.get("status") not in {"complete", "incomplete", "invalid_format"}:
            raise ValueError(f"Import is missing collection status for {request_id}")
        validate_route(config["teachers"][row["teacher"]], row, payload)
        save_response(db, row, payload)


def lookup(db, row):
    record = db.execute(
        "SELECT payload FROM responses WHERE request_id=? AND state='done'",
        (row["request_id"],),
    ).fetchone()
    return json.loads(record[0]) if record else None


def verify(row, payload):
    if payload is None:
        return "missing"
    if payload["status"] != "complete":
        return payload["status"]
    final = payload.get("final")
    reasoning = payload.get("visible_reasoning")
    if not isinstance(final, str) or not final.strip():
        return "invalid_format"
    if row["response_format"] == "reasoning_and_final" and (
        not isinstance(reasoning, str) or not reasoning.strip()
    ):
        return "invalid_format"
    if any("<|" in text for text in (final, reasoning or "")):
        return "reserved_template_token"
    expected = row["reference_final"]
    if row["verifier"] == "numeric":
        try:
            actual = Decimal(final.strip().replace(",", ""))
            target = Decimal(expected.strip().replace(",", ""))
            correct = actual.is_finite() and actual == target
        except InvalidOperation:
            correct = False
    elif row["verifier"] == "text":
        correct = normalized(final).rstrip(".") == normalized(expected).rstrip(".")
    else:
        raise ValueError(f"Unknown verifier {row['verifier']}")
    return "accepted" if correct else "incorrect"
