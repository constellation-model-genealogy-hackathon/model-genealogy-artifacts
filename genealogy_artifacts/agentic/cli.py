"""CLI entry points for the agentic ledger."""

import fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore

import requests

from ..recipe import identity, read_json, require_approval
from .export import freeze
from .knowledge_judge import judge_knowledge
from .ledger import (
    TEACHERS,
    approved_roster,
    implementation_pin,
    live_headers,
    live_transport,
    open_ledger,
    plan,
    run_episode,
    settle_ambiguous,
    spending,
    strict_json,
    unsettled_requests,
    validate_canary_path,
    verify_routes,
)


def add_commands(parser):
    commands = parser.add_subparsers(dest="agentic_command", required=True)
    for name in ("plan", "run", "status", "freeze", "judge-knowledge"):
        command = commands.add_parser(name)
        command.add_argument("--ledger", type=Path, required=True)
        if name == "plan":
            for field in ("spec", "manifest", "held-out", "references"):
                command.add_argument(f"--{field}", type=Path, required=True)
            command.add_argument("--approved-spec-sha256")
        elif name == "run":
            command.add_argument("--approved-spec-sha256", required=True)
            inputs = command.add_mutually_exclusive_group()
            inputs.add_argument("--offline-replies", type=Path)
            inputs.add_argument("--reconcile-receipts", type=Path)
        elif name == "judge-knowledge":
            command.add_argument("--approved-spec-sha256", required=True)
            command.add_argument("--approved-judge-policy-sha256")
            command.add_argument("--max-calls", type=int, required=True)
            command.add_argument("--max-usd", type=float, required=True)
            command.add_argument("--workers", type=int, default=1)
            command.add_argument("--seconds", type=int, default=120)
            command.add_argument("--regrade-existing", action="store_true")
        elif name == "freeze":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument(
                "--view", action="append", required=True, metavar="STUDENT=TOKENIZER"
            )
            command.add_argument("--context", type=int, required=True)
            command.add_argument("--curricula", action="store_true")


def status(db):
    states = Counter()
    dispositions = Counter()
    ambiguous = []
    for teacher, source, kind, body in db.execute("""
        SELECT p.teacher,p.source,e.kind,e.body FROM episodes p LEFT JOIN events e
        ON e.episode=p.id AND e.seq=(
            SELECT MAX(z.seq) FROM events z WHERE z.episode=p.id
        )
    """):
        if kind == "verdict":
            verdict = strict_json(body)
            state = "accepted" if verdict["success"] else "rejected"
            if state == "rejected":
                dispositions[verdict.get("disposition", "failed_native_grade")] += 1
        else:
            state = "ambiguous_request" if kind == "request" else kind or "ready"
            if kind == "request":
                ambiguous.append(
                    {
                        "teacher": teacher,
                        "source": source,
                        "id": strict_json(body)["id"],
                    }
                )
        states[f"{teacher}/{source}/{state}"] += 1
    matched = dict(
        db.execute(
            """
        SELECT source, COUNT(DISTINCT family) FROM (
            SELECT p.source, p.family FROM episodes p JOIN events e ON e.episode=p.id
            WHERE e.kind='verdict' AND json_extract(e.body,'$.success')=1
            AND e.seq=(SELECT MAX(z.seq) FROM events z WHERE z.episode=p.id)
            GROUP BY p.source,p.family,json_extract(p.task,'$.id')
            HAVING COUNT(DISTINCT p.teacher)=?
        ) GROUP BY source
    """,
            (len(TEACHERS),),
        )
    )
    (config,) = db.execute("SELECT spec FROM config").fetchone()
    canary = strict_json(config)["mode"] == "canary"
    _, costs = unsettled_requests(db) if canary else ({}, {})
    return {
        "episodes": dict(states),
        "unsettled_receipts": sorted(costs),
        "matched_verified_families": matched,
        "rejections": dict(dispositions),
        "ambiguous_requests": ambiguous,
        "spent_or_reserved_usd": str(spending(db)),
    }


def offline_transport(
    replies, episode, teacher, task, max_turns, request_id, body, timeout
):
    for ordinal in range(max_turns):
        if identity([episode, ordinal]) == request_id:
            return replies.get(f"{teacher}/{task}/{ordinal}")
    raise ValueError("Unknown offline request")


def dispatch(args):
    path = args.ledger.resolve()
    if args.agentic_command == "plan":
        return plan(
            path,
            args.spec,
            args.manifest,
            args.held_out,
            args.references,
            args.approved_spec_sha256,
        )
    if not path.is_file():
        raise ValueError("Agentic ledger does not exist")
    if args.agentic_command == "freeze":
        views = dict(item.split("=", 1) for item in args.view)
        if len(views) != len(args.view):
            raise ValueError("Each student view must be unique")
        return freeze(path, args.out, views, args.context, curricula=args.curricula)
    if args.agentic_command == "status":
        with closing(open_ledger(path)) as db:
            db.execute("BEGIN")
            return status(db)
    # Hold a process lock including the network request and downstream state commits.
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(open_ledger(path)) as db, requests.Session() as session:
            (raw,) = db.execute("SELECT spec FROM config").fetchone()
            spec = strict_json(raw)
            require_approval(identity(spec), args.approved_spec_sha256)
            if args.agentic_command == "judge-knowledge":
                if not 0 < args.seconds <= 3600:
                    raise ValueError("Judge runtime must be between 1 and 3600 seconds")
                result = judge_knowledge(
                    path,
                    db,
                    spec,
                    approved_roster(db, spec),
                    workers=concurrency(args.workers),
                    max_calls=args.max_calls,
                    max_usd=args.max_usd,
                    seconds=args.seconds,
                    approved_policy=args.approved_judge_policy_sha256,
                    regrade_existing=args.regrade_existing,
                )
                return {**status(db), **result}
            episodes = approved_roster(
                db, spec, verify_sources=not args.reconcile_receipts
            )
            headers = None
            if spec["mode"] == "canary":
                if args.offline_replies:
                    raise ValueError(
                        "Canary ledgers require native OpenRouter receipts"
                    )
                headers = live_headers()
                if args.reconcile_receipts:
                    count = settle_ambiguous(
                        db, session, read_json(args.reconcile_receipts), headers=headers
                    )
                    return {**status(db), "reconciled_requests": count}
                validate_canary_path(path, spec)
                require_approval(implementation_pin(), spec["implementation_sha256"])
                verify_routes(session, spec)
                replies = None
            else:
                if args.offline_replies is None:
                    raise ValueError("Offline runs require pinned replies")
                replies = read_json(args.offline_replies)
                require_approval(identity(replies), spec["offline_replies_sha256"])
            outcomes = run_episodes(path, spec, episodes, replies, headers)
            return {**status(db), "run_outcomes": dict(outcomes)}


def run_episodes(path, spec, episodes, replies, headers=None):
    episodes = [row for row in episodes if row["partition"] == "primary"]
    max_workers = concurrency(spec.get("workers", 1))
    runner_slots = {
        source: BoundedSemaphore(
            concurrency(spec.get("runner_workers", {}).get(source, 1))
        )
        for source in {episode["source"] for episode in episodes}
    }
    route_slots = {
        teacher: BoundedSemaphore(
            concurrency(spec.get("route_workers", {}).get(teacher, 1))
        )
        for teacher in TEACHERS
    }

    def run(episode):
        teacher = episode["teacher"]
        with (
            runner_slots[episode["source"]],
            closing(open_ledger(path)) as db,
        ):
            if replies is not None:
                task_id = strict_json(episode["task"])["id"]
                transport = partial(
                    offline_transport,
                    replies,
                    episode["id"],
                    teacher,
                    task_id,
                    spec["max_turns"],
                )
            else:
                transport = partial(live_transport, headers)
            return run_episode(
                db, spec, episode, transport, route_slot=route_slots[teacher]
            )

    with ThreadPoolExecutor(max_workers=max_workers) as workers:
        return Counter(workers.map(run, episodes))


def concurrency(value):
    if type(value) is not int or not 1 <= value <= 32:
        raise ValueError("Agentic concurrency must be between 1 and 32")
    return value
