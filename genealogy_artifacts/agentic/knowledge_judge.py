"""Grade committed Knowledge Agent turns through the bounded Decisions queue."""

import os
from collections import Counter
from contextlib import closing
from itertools import chain

from .. import judge_queue
from ..judge_policy import (
    KNOWLEDGE_AGENT,
    KNOWLEDGE_CONTRACT,
    disposition,
    policy_hash,
)
from ..recipe import identity, require_approval
from .ledger import event, message_and_actions, read_events
from .sources import strict_json, validate_tools

MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def visible_message(message):
    return {key: message[key] for key in MESSAGE_KEYS if key in message}


def candidate(episode, history, max_tokens):
    # The durable step distinguishes an already parsed, complete turn from a
    # transport failure, partial generation, or malformed tool-call payload.
    if len(history) < 4 or history[0][0] != "reset":
        return None
    terminal = -2
    if history[-1][0] == "judge_pending" and history[terminal][0] == "verdict":
        terminal -= 1
    if history[terminal][0] != "step" or not history[terminal][1]["terminal"]:
        return None
    initial = history[0][1]
    tools = initial["tools"]
    schemas = validate_tools(tools)
    prefix = initial["messages"]
    seen = {call["id"] for msg in prefix for call in msg.get("tool_calls", [])}
    turns = []
    receipts = []
    for kind, body, digest in history[1 : terminal + 1]:
        if kind in {"receipt", "settlement"}:
            message, actions = message_and_actions(
                body["raw"], episode["teacher"], schemas, seen, max_tokens
            )
            seen.update(action["id"] for action in actions)
            turns.append(visible_message(message))
            receipts.append(digest)
        elif kind == "step":
            if body.get("unexecuted"):
                return None
            turns.extend(visible_message(msg) for msg in body["messages"])
    if not receipts:
        return None
    task = strict_json(episode["task"])
    reference = task["reference"]
    if "calls" in reference:
        recorded = {
            "calls": reference["calls"],
            "parallel": reference.get("unordered", False),
        }
    else:
        recorded = {
            turn: {
                "calls": reference[turn]["calls"],
                "parallel": reference[turn].get("unordered", False),
            }
            for turn in ("first", "second")
            if turn in reference
        }
    return (
        identity([episode["id"], receipts]),
        task.get("source_revision") or "",
        {
            "conversation_prefix": [visible_message(msg) for msg in prefix],
            "tools": tools,
            "candidate_turns": turns,
            "recorded_turn": recorded,
        },
    )


def candidates(db, spec, episodes, regrade_existing):
    for episode in episodes:
        if episode["source"] != KNOWLEDGE_AGENT or episode["partition"] != "primary":
            continue
        history = read_events(db, episode["id"])
        if not history:
            continue
        kind, last, _ = history[-1]
        legacy = kind == "verdict" and "judge_id" not in last
        if kind != "judge_pending" and not (legacy and regrade_existing):
            continue
        if inputs := candidate(episode, history, spec["max_tokens"]):
            yield episode["id"], legacy, inputs


def judge_knowledge(
    path,
    db,
    spec,
    episodes,
    *,
    workers,
    max_calls,
    max_usd,
    seconds,
    approved_policy=None,
    regrade_existing=False,
):
    policy = {
        "version": 1,
        "contract": identity(KNOWLEDGE_CONTRACT),
        "datasets": {KNOWLEDGE_AGENT: {}},
        "max_calls": max_calls,
        "max_usd": max_usd,
        "workers": workers,
        "spec_sha256": identity(spec),
        "regrade_existing": regrade_existing,
    }
    digest = policy_hash(policy)
    cases = candidates(db, spec, episodes, regrade_existing)
    report = {"judge_policy_sha256": digest, "judge_policy": policy}
    if approved_policy is None:
        return {**report, "eligible": sum(1 for _ in cases)}
    require_approval(digest, approved_policy)
    if (first := next(cases, None)) is None:
        return {**report, "eligible": 0}
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY for the approved Decisions queue")
    queue_path = path.with_suffix(path.suffix + ".knowledge-decisions.sqlite")
    if not queue_path.exists():
        queue_path.touch(mode=0o600, exist_ok=False)
    keys, legacy_episodes = {}, []
    with closing(judge_queue.connect(queue_path)) as queue, queue:
        if queue.execute(
            "SELECT 1 FROM judgments WHERE policy != ?", (digest,)
        ).fetchone():
            raise ValueError(
                "This ledger already has a different approved Knowledge Agent policy"
            )
        for episode, legacy, inputs in chain((first,), cases):
            keys[episode] = judge_queue.enqueue(
                queue, policy, KNOWLEDGE_AGENT, *inputs, digest=digest
            )
            if legacy:
                legacy_episodes.append(episode)
    for episode in legacy_episodes:
        event(db, episode, "judge_pending", {"kind": KNOWLEDGE_AGENT})
    stats = judge_queue.run_available(queue_path, policy, seconds=seconds)
    outcomes = Counter()
    with closing(judge_queue.connect(queue_path)) as queue:
        for episode, key in keys.items():
            record = judge_queue.lookup(queue, key)
            result = record["outcome"]
            if record["state"] != "done" or not isinstance(result, dict):
                outcomes[result or record["state"]] += 1
                continue
            outcome = disposition(policy, KNOWLEDGE_AGENT, result)
            if outcome not in {"accepted", "judge_rejected"}:
                outcomes[outcome] += 1
                continue
            event(
                db,
                episode,
                "verdict",
                {
                    "success": outcome == "accepted",
                    "disposition": outcome,
                    "judge_id": key,
                    "judge_policy_sha256": digest,
                    "judge_outcome": result,
                },
            )
            outcomes[outcome] += 1
    return {
        **report,
        "eligible": len(keys),
        "judge_outcomes": dict(outcomes),
        "decisions": stats,
    }
