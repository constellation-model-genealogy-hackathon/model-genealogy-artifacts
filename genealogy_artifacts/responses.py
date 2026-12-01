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


def validate_reasoning_parameters(parameters):
    reasoning = parameters.get("reasoning", {})
    if not isinstance(reasoning, dict):
        raise ValueError("Teacher reasoning settings must be an object")
    if (
        reasoning.get("exclude", False) is not False
        or reasoning.get("enabled", True) is not True
        or reasoning.get("effort") == "none"
        or parameters.get("reasoning_effort") == "none"
        or parameters.get("include_reasoning", True) is not True
    ):
        raise ValueError("Teacher collection requires returned reasoning to be enabled")


def chat_request(route, row):
    validate_reasoning_parameters(route["parameters"])
    return {
        "model": route["model"],
        "messages": row.get("messages")
        or [{"role": "user", "content": row["message"]}],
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


def provider_reasoning(message):
    """Use one provider representation, with summaries as a fallback."""
    blocks = {"reasoning.text": [], "reasoning.summary": []}
    details = message.get("reasoning_details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            kind = detail.get("type")
            if kind == "reasoning.text":
                value = detail.get("text")
            elif kind == "reasoning.summary":
                value = detail.get("summary")
            else:
                continue
            if isinstance(value, str) and value.strip() not in ("", "[REDACTED]"):
                blocks[kind].append(value)
    if blocks["reasoning.text"]:
        return "\n\n".join(blocks["reasoning.text"])
    for field in ("reasoning", "reasoning_content"):
        value = message.get(field)
        if isinstance(value, str) and value.strip() not in ("", "[REDACTED]"):
            return value
    return "\n\n".join(blocks["reasoning.summary"]) or None


def training_reasoning(row, payload):
    """Render native reasoning and any distinct answer-body explanation."""
    explanation = (
        payload.get("visible_reasoning")
        if row["response_format"] == "reasoning_and_final"
        else None
    )
    native = payload.get("native_reasoning")
    if native is None:
        return explanation
    if not isinstance(native, str):
        return native
    if not native.strip():
        return explanation
    if isinstance(explanation, str) and explanation.strip() not in ("", native.strip()):
        return f"{native}\n\n{explanation}"
    return native


def parse_chat_response(route, row, raw, *, transport="live"):
    judged = bool(row.get("judge_kind"))
    try:
        choice = raw["choices"][0]
        message = choice["message"]
    except (KeyError, TypeError, IndexError):
        if not judged:
            raise
        choice, message = {}, {}
    if judged and not isinstance(message, dict):
        message = {}

    if not isinstance(message, dict):
        raise ValueError("Chat completion message must be an object")
    native = provider_reasoning(message)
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
        # Older receipts used a diagnostic field that was never part of the target.
        "native_reasoning": native,
        "status": "complete" if choice.get("finish_reason") == "stop" else "incomplete",
    }
    if judged:
        payload["raw_teacher_receipt"] = raw
        if message.get("refusal") or choice.get("finish_reason") == "content_filter":
            payload["status"] = "teacher_refusal"
    try:
        if row["response_format"] == "native":
            body = {"final": message["content"]}
        else:
            body = json.loads(message["content"])
        if not isinstance(body, dict):
            raise ValueError("Expected JSON object")
        allowed = {"final"}
        if row["response_format"] == "reasoning_and_final":
            allowed.add("reasoning")
        required = {"final"} if native else allowed
        if not required <= body.keys() <= allowed or any(
            not isinstance(value, str) for value in body.values()
        ):
            raise ValueError("Unexpected response fields")
        payload.update(final=body["final"], visible_reasoning=body.get("reasoning"))
    except (KeyError, TypeError, ValueError):
        payload.update(final=None, visible_reasoning=None)
        if payload["status"] == "complete":
            payload["status"] = "invalid_format"
    if transport == "batch":
        payload["generation"]["transport"] = transport
    try:
        validate_route(route, row, payload)
    except ValueError:
        if not judged:
            raise
        payload["status"] = "provenance_mismatch"
    if judged and raw.get("error"):
        payload["status"] = "provider_error"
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
    reasoning = training_reasoning(row, payload)
    if not isinstance(final, str) or not final.strip():
        return "invalid_format"
    if reasoning is not None and not isinstance(reasoning, str):
        return "invalid_format"
    if row["response_format"] == "reasoning_and_final" and (
        not reasoning or not reasoning.strip()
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
