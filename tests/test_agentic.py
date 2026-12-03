"""Agentic verifier, receipt ordering, and recovery regressions."""

import argparse
import ast
import json
import os
from contextlib import closing
from types import SimpleNamespace

import pytest
import requests

from genealogy_artifacts import judge_queue
from genealogy_artifacts.agentic import cli
from genealogy_artifacts.agentic.export import trajectories
from genealogy_artifacts.agentic.ledger import (
    TEACHERS,
    create_ledger,
    event,
    inventory,
    open_ledger,
    read_events,
    run_episode,
    spending,
)
from genealogy_artifacts.agentic.sources import (
    areal_database,
    areal_target,
    dolci_target,
    knowledge_targets,
    normalized_prompt,
    tool_call,
    validate_calls,
    validate_tools,
    xlam_target,
)
from genealogy_artifacts.agentic.workers import LoggedTurn, Worker, WorkerError
from genealogy_artifacts.judge_policy import MODEL
from genealogy_artifacts.recipe import canonical, identity

TOOL = {
    "type": "function",
    "function": {
        "name": "sum_values",
        "description": "Compute a sum.",
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
            "additionalProperties": False,
        },
    },
}
USER = {"role": "user", "content": "Compute the reference sum."}
CALL = {"name": "sum_values", "arguments": {"n": 3}}
SOURCE_SPEC = {
    "version": 1,
    "mode": "offline",
    "template_date": "2026-11-30",
    "max_tokens": 8192,
    "max_turns": 8,
    "timeout": 20,
    "max_request_bytes": 1 << 20,
    "max_observation_bytes": 1 << 20,
}


@pytest.fixture
def dolci():
    return {
        "messages": [
            {"role": "system", "content": "Use tools", "functions": canonical([TOOL])},
            USER,
            {"role": "assistant", "content": None, "function_calls": "sum_values(n=3)"},
            {"role": "environment", "content": '{"results":[3]}'},
            {"role": "assistant", "content": "The sum is 3."},
        ]
    }


def source_material(dolci):
    start, reference = dolci_target(dolci)
    task = {
        "source": "dolci",
        "partition": "primary",
        "upstream_id": "upstream-1",
        "family": "family-1",
        "id": "task-1",
        "prompt_sha256": normalized_prompt(start["messages"]),
        "start": start,
    }
    return task, {task["id"]: reference}


def response(n=3):
    model, _, provider = TEACHERS["large"]
    return {
        "model": model,
        "provider": provider,
        "id": "offline-receipt",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call("sum_values", {"n": n}, "call-1")],
                    "reasoning_details": [
                        {"type": "reasoning.text", "text": "Use the sum."}
                    ],
                },
            }
        ],
    }


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        ({"type": "choice", "choice": "pass", "confidence": 0.15}, "accepted"),
        ({"type": "choice", "choice": "fail"}, "judge_rejected"),
        ({"type": "refusal"}, "judge_refusal"),
    ],
)
def test_knowledge_decisions_gate(tmp_path, monkeypatch, answer, outcome):
    target = {"role": "assistant", "tool_calls": [CALL], "content": ""}
    [(ordinal, start, reference)] = knowledge_targets(
        {"messages": [USER, target], "tools": [TOOL]}
    )
    assert ordinal == 1
    task = {
        "source": "knowledge-agent",
        "partition": "primary",
        "upstream_id": "synthetic-upstream",
        "family": "synthetic-family",
        "id": "synthetic-task",
        "prompt_sha256": normalized_prompt(start["messages"]),
        "start": start,
    }
    manifest = {"version": 1, "tasks": [task]}
    held_out = {"version": 1, "families": [], "upstream_ids": [], "prompt_sha256": []}
    references = {task["id"]: reference}
    spec = SOURCE_SPEC | {
        "manifest_sha256": identity(manifest),
        "held_out_sha256": identity(held_out),
        "references_sha256": identity(references),
    }
    path = tmp_path / "ledger.sqlite"
    create_ledger(
        path,
        spec,
        identity(spec),
        [task],
        references,
        material=(manifest, held_out, references),
    )
    raw = response()
    msg = raw["choices"][0]["message"]
    msg["tool_calls"].append(tool_call("sum_values", {"n": 4}, "call-2"))
    msg["content"] = "I will compute that."

    def unexpected_teacher_request(*_):
        pytest.fail("Judging a committed reply must not resend the teacher request")

    with closing(open_ledger(path)) as db:
        ep = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        assert run_episode(db, spec, ep, lambda *_: raw) == "judge_pending"
        assert run_episode(db, spec, ep, unexpected_teacher_request) == "judge_pending"
        assert list(trajectories(db, spec)) == []
        if outcome == "judge_refusal":
            # Model a previously rejected trace which is explicitly regraded.
            db.execute(
                "DELETE FROM events WHERE episode=? AND kind='judge_pending'",
                (ep["id"],),
            )
            event(db, ep["id"], "verdict", {"success": False})

    parser = argparse.ArgumentParser()
    cli.add_commands(parser)
    args = [
        "judge-knowledge",
        "--ledger",
        str(path),
        "--approved-spec-sha256",
        identity(spec),
        "--max-calls",
        "1",
        "--max-usd",
        "1",
    ]
    if outcome == "judge_refusal":
        args.append("--regrade-existing")
    preview = cli.dispatch(parser.parse_args(args))
    assert preview["eligible"] == 1
    assert list(tmp_path.glob("*.knowledge-decisions.sqlite")) == []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    sent = []

    def send(row):
        body = json.loads(row["body"])
        sent.append(body)
        data = body["input"][0]["content"][0]["data"]
        assert len(data["candidate_turns"][0]["tool_calls"]) == 2
        assert len(data["recorded_turn"]["calls"]) == 1
        assert "reasoning_details" not in data["candidate_turns"][0]
        assert [c["value"] for c in body["questions"][0]["choices"]] == ["pass", "fail"]
        receipt = {"model": MODEL, "answers": [{"name": "verdict", **answer}]}
        return "done", {"http": 200, "body": receipt}, 0, 0.1

    monkeypatch.setattr(judge_queue, "request", send)
    argv = [*args, "--approved-judge-policy-sha256", preview["judge_policy_sha256"]]
    assert cli.dispatch(parser.parse_args(argv))["judge_outcomes"] == {outcome: 1}
    cli.dispatch(parser.parse_args(argv))
    assert len(sent) == 1
    [queue] = tmp_path.glob("*.knowledge-decisions.sqlite")
    assert queue.stat().st_mode & 0o777 == 0o600
    with closing(open_ledger(path)) as db:
        history = read_events(db, ep["id"])
        if outcome == "judge_refusal":
            assert history[-1][0] == "judge_pending"
        else:
            assert history[-1][1]["judge_outcome"]["verdict"] == answer["choice"]
        assert len(list(trajectories(db, spec))) == int(outcome == "accepted")


def test_logged_sources_keep_reference_outside_prefix(dolci):
    start, reference = dolci_target(dolci)
    assert len(start["messages"]) == 2
    assert reference == {"calls": [CALL]}

    answer = {"role": "assistant", "tool_calls": [CALL], "content": ""}
    history = [
        USER,
        answer,
        {"role": "tool", "name": CALL["name"], "content": "3"},
        USER,
    ]
    start, reference = areal_target({"messages": history, "answer": answer}, [TOOL])
    assert (
        start["messages"][2]["tool_call_id"]
        == start["messages"][1]["tool_calls"][0]["id"]
    )
    assert reference["calls"] == [CALL]

    actual = list(knowledge_targets({"messages": [*history, answer], "tools": [TOOL]}))
    assert [idx for idx, _, _ in actual] == [1, 4]
    assert actual[1][2]["calls"] == [CALL]

    start, reference = xlam_target(
        {
            "query": USER["content"],
            "tools": canonical(
                [
                    {
                        "name": "math.sum",
                        "description": "Sum numbers.",
                        "parameters": {"n": {"type": "int", "required": True}},
                    }
                ]
            ),
            "answers": canonical([{"name": "math.sum", "arguments": {"n": 3}}]),
        }
    )
    assert reference["calls"][0]["name"] == start["name_map"]["math.sum"]


@pytest.mark.parametrize("value", ("3", 3.0, True))
def test_reject_type_coercion(value):
    with pytest.raises(ValueError, match="schema"):
        validate_calls(
            [tool_call("sum_values", {"n": value}, "id")], validate_tools([TOOL]), ()
        )


def test_held_out_exclusion(dolci):
    task, references = source_material(dolci)
    manifest = {"version": 1, "tasks": [task]}
    held_out = {
        "version": 1,
        "families": [],
        "upstream_ids": [],
        "prompt_sha256": [task["prompt_sha256"]],
    }
    spec = {
        **SOURCE_SPEC,
        "manifest_sha256": identity(manifest),
        "held_out_sha256": identity(held_out),
        "references_sha256": identity(references),
    }
    with pytest.raises(ValueError, match="Held-out"):
        inventory(spec, manifest, held_out, references)


@pytest.mark.parametrize("kill_at", ("reset", "before_step", "after_step", "grade"))
def test_worker_crash_recovery_matches_uninterrupted_ledger(tmp_path, dolci, kill_at):
    task, references = source_material(dolci)
    digest = identity(SOURCE_SPEC)
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    for path in (first, second):
        create_ledger(path, SOURCE_SPEC, digest, [task], references)

    class CrashingWorker(Worker):
        def call(self, method, **payload):
            if method == kill_at or (method == "step" and kill_at == "before_step"):
                self.process.kill()
                raise WorkerError("worker died before RPC result")
            result = super().call(method, **payload)
            if method == "step" and kill_at == "after_step":
                self.process.kill()
                raise WorkerError("worker died after executing action")
            return result

    calls = []

    def transport(request_id, body, timeout):
        calls.append(request_id)
        return response()

    with closing(open_ledger(first)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        assert (
            run_episode(
                db, SOURCE_SPEC, episode, transport, worker_factory=CrashingWorker
            )
            == "worker_unavailable"
        )
        assert run_episode(db, SOURCE_SPEC, episode, transport) == "finished"
        assert len(calls) == 1
        assert spending(db) == 0
        history = read_events(db, episode["id"])
        assert [kind for kind, _, _ in history] == [
            "reset",
            "request",
            "receipt",
            "step",
            "verdict",
        ]
        assert history[-1][1]["success"]

    with closing(open_ledger(second)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        assert run_episode(db, SOURCE_SPEC, episode, transport) == "finished"
        assert read_events(db, episode["id"]) == history


def test_ambiguous_receipt_is_never_redispatched(tmp_path, dolci):
    task, references = source_material(dolci)
    db_path = tmp_path / "pending.sqlite"
    create_ledger(db_path, SOURCE_SPEC, identity(SOURCE_SPEC), [task], references)
    calls = []

    def transport(request_id, body, timeout):
        calls.append(request_id)
        raise requests.Timeout

    with closing(open_ledger(db_path)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        for _ in range(2):
            assert (
                run_episode(db, SOURCE_SPEC, episode, transport) == "ambiguous_request"
            )
        assert len(calls) == 1
        assert read_events(db, episode["id"])[-1][0] == "request"


def test_two_native_scienceworld_sessions_and_terminal_state():
    pytest.importorskip("scienceworld")
    start = {"task": "find-plant", "variation": 0, "step_limit": 100}
    gold = [
        "open door to greenhouse",
        "go to greenhouse",
        "look around",
        "focus on adult apple tree",
        "pick up flower pot 6",
        "open door to outside",
        "go to outside",
        "open door to kitchen",
        "go to kitchen",
        "move flower pot 6 containing apple tree and soil in inventory to red box",
    ]
    with Worker() as passing, Worker() as failing:
        args = {"source": "scienceworld", "start": start}
        assert passing.call("reset", **args) == failing.call("reset", **args)
        for ordinal, action in enumerate(gold):
            result = passing.call(
                "step",
                content=None,
                actions=[
                    {
                        "id": str(ordinal),
                        "name": "scienceworld_action",
                        "arguments": {"action": action},
                    }
                ],
            )
            assert result["messages"][0]["tool_call_id"] == str(ordinal)
        assert result["terminal"]
        assert passing.call("grade")["success"]
        assert failing.call("grade") is None
        failing.call("step", content="Leave before completing the task.", actions=[])
        assert not failing.call("grade")["success"]


def test_missing_areal_snapshot_is_rejected_before_dispatch(tmp_path):
    row = {"db_path": "tau2_rl_database/tau2_airline_new_db_3.json"}
    with pytest.raises(ValueError, match="Missing exact AReaL snapshot"):
        areal_database(row, tmp_path, "unused")
    path = tmp_path / row["db_path"]
    path.parent.mkdir()
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum differs"):
        areal_database(row, tmp_path, "wrong")


def test_native_toolsandbox_milestone_and_minefield_grade():
    pytest.importorskip("tool_sandbox")
    pytest.importorskip("freezegun")
    start = {"scenario": "get_cellular", "clock": "2026-11-30T12:00:00Z", "seed": 71}
    for answer, accepted in (
        ("Cellular service is on", True),
        ("Cellular is off", False),
    ):
        with Worker() as worker:
            reset = worker.call("reset", source="toolsandbox", start=start)
            assert reset["messages"][-1]["content"] == "Is my cellular service on?"
            result = worker.call(
                "step",
                actions=[
                    {
                        "id": "cellular-1",
                        "name": "get_cellular_service_status",
                        "arguments": {},
                    }
                ],
                content=None,
            )
            assert result["messages"][0]["tool_call_id"] == "cellular-1"
            assert result["messages"][0]["content"] == "True"
            assert worker.call("step", actions=[], content=answer)["terminal"]
            verdict = worker.call("grade")
            assert verdict["success"] is accepted
            assert verdict["criteria"]["minefield_similarity"] == 0


def test_native_alfworld_game_grade():
    game = os.environ.get("AGENTIC_ALFWORLD_FIXTURE")
    if not game:
        pytest.skip("The pinned offline ALFWorld training game is unavailable")
    start = {
        "game": game,
        "game_sha256": (
            "6e85daeee4f34b17b6f707e2301dffb5c184a45459ba8b32e9bdd760fa3bb4b1"
        ),
        "step_limit": 50,
        "seed": 71,
    }
    gold = [
        "go to garbagecan 1",
        "take soapbar 1 from garbagecan 1",
        "go to cart 1",
        "move soapbar 1 to cart 1",
    ]
    with Worker() as passing, Worker() as failing:
        assert passing.call("reset", source="alfworld", start=start) == failing.call(
            "reset", source="alfworld", start=start
        )
        actions = [
            {"id": str(i), "name": "alfworld_action", "arguments": {"action": text}}
            for i, text in enumerate(gold)
        ]
        result = passing.call("step", actions=actions, content=None)
        assert result["terminal"]
        assert [msg["tool_call_id"] for msg in result["messages"]] == list(
            map(str, range(4))
        )
        assert passing.call("grade")["criteria"]["native_win"]
        failing.call("step", actions=[], content="Stop.")
        assert not failing.call("grade")["success"]


def test_rate_limit_keeps_request_available_without_cost(tmp_path, dolci, monkeypatch):
    from genealogy_artifacts.agentic import ledger

    task, references = source_material(dolci)
    db_path = tmp_path / "rate.sqlite"
    create_ledger(db_path, SOURCE_SPEC, identity(SOURCE_SPEC), [task], references)
    clock = iter([100, 101, 132])
    monkeypatch.setattr(ledger, "time", SimpleNamespace(time=lambda: next(clock)))

    def limited(request_id, body, timeout):
        raise ledger.RateLimited(30)

    def transport(request_id, body, timeout):
        return response()

    with closing(open_ledger(db_path)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        assert run_episode(db, SOURCE_SPEC, episode, limited) == "rate_limited"
        assert spending(db) == 0
        assert run_episode(db, SOURCE_SPEC, episode, transport) == "rate_limited"
        assert run_episode(db, SOURCE_SPEC, episode, transport) == "finished"
        history = read_events(db, episode["id"])
        requests = [body["id"] for kind, body, _ in history if kind == "request"]
        assert len(requests) == 2 and requests[0] == requests[1]


def test_native_appworld_grade():
    root = os.environ.get("AGENTIC_APPWORLD_DATA")
    if not root:
        pytest.skip("The pinned offline AppWorld train data is unavailable")
    start = {
        "root": root,
        "train_sha256": (
            "93d9fe71e7a2e3b7529803d4a20b604f4ebf5ae806f321081140238068189d37"
        ),
        "task": "82e2fac_1",
        "seed": 71,
        "step_limit": 256,
    }
    with Worker() as passing, Worker() as failing:
        reset = passing.call("reset", source="appworld", start=start)
        assert reset == failing.call("reset", source="appworld", start=start)
        schemas = validate_tools(reset["tools"])
        seen = set()

        def api(name, **kwargs):
            call_id = f"appworld-fixture-{len(seen)}"
            calls = [tool_call(name, kwargs, call_id)]
            actions = validate_calls(calls, schemas, seen)
            result = passing.call("step", actions=actions, content=None)
            (observation,) = result["messages"]
            assert observation["tool_call_id"] == call_id
            seen.add(call_id)
            try:
                return json.loads(observation["content"])
            except ValueError:
                return ast.literal_eval(observation["content"])

        profile = api("supervisor__show_profile")
        accounts = api("supervisor__show_account_passwords")
        spotify = next(
            item["password"] for item in accounts if item["account_name"] == "spotify"
        )
        token = api("spotify__login", username=profile["email"], password=spotify)[
            "access_token"
        ]
        song_ids = set()
        for page in range(10):
            for playlist in api(
                "spotify__show_playlist_library", page_index=page, access_token=token
            ):
                song_ids.update(playlist["song_ids"])
        songs = [
            api("spotify__show_song", song_id=song_id) for song_id in sorted(song_ids)
        ]
        answer = max(songs, key=lambda song: song["like_count"])["title"]
        api("supervisor__complete_task", status="success", answer=answer)
        assert passing.call("grade") == {
            "success": True,
            "criteria": {"passed": 2, "failed": 0, "tests": 2},
        }
        failing.call("step", actions=[], content="I have not completed the task.")
        assert not failing.call("grade")["success"]


def test_logged_text_requires_an_exact_reference_grounded_in_the_prefix():
    observation = "Computed result: 3."
    start = {"messages": [{"role": "tool", "content": observation}]}
    reference = {
        "exact_text": {
            "observation_sha256": identity(observation),
            "allowed_answers": ["The sum is 3."],
        }
    }
    for prefix, sidecar, text, expected in (
        (start, reference, "The sum is 3.", True),
        (start, reference, "The sum is 4.", False),
        (start, {}, "The sum is 3.", False),
        ({"messages": []}, reference, "The sum is 3.", False),
    ):
        verifier = LoggedTurn(prefix, sidecar)
        verifier.step([], text)
        assert verifier.grade()["success"] is expected


@pytest.mark.parametrize("response_received", [False, True])
def test_generation_can_be_reconciled_without_redispatch(
    tmp_path, dolci, monkeypatch, response_received
):
    from genealogy_artifacts.agentic.ledger import settle_ambiguous

    task, references = source_material(dolci)
    db_path = tmp_path / "reconcile.sqlite"
    create_ledger(db_path, SOURCE_SPEC, identity(SOURCE_SPEC), [task], references)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    raw = response()

    def interrupted(request_id, body, timeout):
        raise requests.Timeout

    def unexpected_dispatch(*args):
        pytest.fail("A reconciled generation must not be dispatched again")

    with closing(open_ledger(db_path)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        if response_received:
            assert (
                run_episode(db, SOURCE_SPEC, episode, lambda *args: raw) == "finished"
            )
        else:
            assert (
                run_episode(db, SOURCE_SPEC, episode, interrupted)
                == "ambiguous_request"
            )
        pending = next(
            body
            for kind, body, _ in read_events(db, episode["id"])
            if kind == "request"
        )

        class Session:
            def get(self, url, **kwargs):
                assert url.endswith("/generation")
                result = requests.Response()
                result.status_code = 200
                result._content = canonical(
                    {
                        "data": {
                            "id": raw["id"],
                            "external_user": pending["id"],
                            "model": raw["model"],
                            "provider_name": raw["provider"],
                            "total_cost": "0.001",
                        }
                    }
                ).encode()
                result._content_consumed = True
                return result

        assert (
            settle_ambiguous(
                db,
                Session(),
                {
                    pending["id"]: {"generation_id": raw["id"]},
                },
            )
            == 1
        )
        assert run_episode(db, SOURCE_SPEC, episode, unexpected_dispatch) == "finished"
        _, verdict, _ = read_events(db, episode["id"])[-1]
        if response_received:
            assert verdict["success"]
        else:
            assert verdict["disposition"] == "receipt_unavailable"
        assert str(spending(db)) == "0.001"


def test_approved_roster_rejects_tampered_reference(tmp_path, dolci):
    from genealogy_artifacts.agentic.ledger import approved_roster

    task, references = source_material(dolci)
    manifest, held_out = (
        {"version": 1, "tasks": [task]},
        {
            "version": 1,
            "families": [],
            "upstream_ids": [],
            "prompt_sha256": [],
        },
    )
    spec = {
        **SOURCE_SPEC,
        "manifest_sha256": identity(manifest),
        "held_out_sha256": identity(held_out),
        "references_sha256": identity(references),
    }
    path = tmp_path / "ledger.sqlite"
    create_ledger(
        path,
        spec,
        identity(spec),
        [task],
        references,
        material=(manifest, held_out, references),
    )
    with closing(open_ledger(path)) as db:
        assert len(approved_roster(db, spec)) == 2
        with db:
            db.execute("UPDATE episodes SET task=json_remove(task, '$.reference')")
        with pytest.raises(ValueError, match="differ from the approved manifest"):
            approved_roster(db, spec)


def test_native_batch_stops_at_terminal_action():
    from genealogy_artifacts.agentic.workers import execute_native_actions

    class TerminalRunner:
        def step(self, actions, content):
            assert [action["id"] for action in actions] == ["winning"]
            return {"terminal": True, "messages": [{"tool_call_id": "winning"}]}

    assert execute_native_actions(
        TerminalRunner(),
        [{"id": "winning"}, {"id": "extra"}],
        None,
    ) == {
        "terminal": True,
        "messages": [{"tool_call_id": "winning"}],
        "unexecuted": ["extra"],
    }


def test_gemma_followup_masks_logged_commentary_and_results():
    from genealogy_artifacts.agentic.export import project
    from genealogy_artifacts.posttrain_cache import load_tokenizer

    path = os.environ.get("AGENTIC_GEMMA_TOKENIZER")
    if not path:
        pytest.skip("The pinned local Gemma 4 tokenizer is unavailable")
    tokenizer = load_tokenizer(path)
    calls = [tool_call("sum_values", {"n": n}, f"history-{n}") for n in (1, 2)]
    trajectory = {
        "tools": [TOOL],
        "messages": [
            USER,
            {
                "role": "assistant",
                "reasoning": "Historical reasoning.",
                "content": "Historical commentary.",
                "tool_calls": calls,
            },
            {
                "role": "tool",
                "tool_call_id": "history-1",
                "name": "sum_values",
                "content": "Private observation alpha.",
            },
            {
                "role": "tool",
                "tool_call_id": "history-2",
                "name": "sum_values",
                "content": "Private observation beta.",
            },
            {
                "role": "assistant",
                "reasoning": "Only this reasoning is supervised.",
                "content": "The verified result is three.",
            },
        ],
    }
    (tokens, labels), reason = project(
        tokenizer, trajectory, 4, "gemma-4-12b", 8192, "2026-11-30"
    )
    assert reason is None
    text = tokenizer.decode([label for label in labels if label >= 0])
    assert "Only this reasoning is supervised." in text
    assert "The verified result is three." in text
    assert "Historical" not in text
    assert "Private observation" in tokenizer.decode(tokens)
    assert "Private observation" not in text


def test_canary_provenance_rejects_manufactured_source_record(tmp_path, dolci):
    from genealogy_artifacts.agentic.sources import canary_provenance

    task, references = source_material(dolci)
    path = tmp_path / "counterfeit.parquet"
    path.write_bytes(b"counterfeit shard")
    task["source_record"] = {"path": str(path), "shard": 0, "row": 0, "ordinal": 2}
    with pytest.raises(ValueError, match="differs from the release lock"):
        canary_provenance(task, references[task["id"]])


def test_route_wait_expiration_creates_no_paid_intent(tmp_path, dolci, monkeypatch):
    from genealogy_artifacts.agentic import ledger

    task, references = source_material(dolci)
    task["schema_sha256"] = identity(task["start"]["tools"])
    spec = {
        **SOURCE_SPEC,
        "mode": "canary",
        "max_episode_seconds": 1,
    }
    path = tmp_path / "episode.sqlite"
    create_ledger(path, spec, identity(spec), [task], references)
    now = [100.0]
    monkeypatch.setattr(ledger, "time", SimpleNamespace(time=lambda: now[0]))

    class Slot:
        def acquire(self, *, timeout):
            assert timeout == 1.0
            now[0] += 2.0
            return True

        def release(self):
            pass

    def unexpected_send(*args):
        pytest.fail("The route slot opened after the deadline")

    with closing(open_ledger(path)) as db:
        episode = db.execute("SELECT * FROM episodes WHERE teacher='large'").fetchone()
        assert (
            run_episode(db, spec, episode, unexpected_send, route_slot=Slot())
            == "finished"
        )
        history = read_events(db, episode["id"])
        assert [kind for kind, _, _ in history] == ["reset", "verdict"]
        assert history[-1][1]["disposition"] == "episode_time_limit"
        assert spending(db) == 0


def test_initial_dispatch_does_not_admit_reserves(monkeypatch):
    from genealogy_artifacts.agentic import cli

    def unexpected_send(*args, **kwargs):
        pytest.fail("Unadmitted reserve reached dispatch")

    monkeypatch.setattr(cli, "open_ledger", unexpected_send)
    assert not cli.run_episodes(None, SOURCE_SPEC, [{"partition": "reserve"}], {})


def test_dolci_derives_reference_from_pinned_parquet():
    import pyarrow.parquet as pq

    from genealogy_artifacts.agentic.sources import canary_provenance

    shard = os.getenv("AGENTIC_DOLCI_SHARD")
    if not shard:
        pytest.skip("The pinned Dolci training shard is unavailable")
    parquet = pq.ParquetFile(shard)
    sample = next(parquet.iter_batches(batch_size=1)).to_pylist()[0]
    start, reference = dolci_target(sample)
    ordinal = next(
        i for i, msg in enumerate(sample["messages"]) if msg.get("function_calls")
    )
    task = {
        "source": "dolci",
        "start": start,
        "source_record": {"path": shard, "shard": 0, "row": 0, "ordinal": ordinal},
        "upstream_id": "dolci:0:0",
        "family": f"dolci:{identity(sample['messages'])}",
    }
    canary_provenance(task, reference)
    with pytest.raises(ValueError, match="prefix or reference differs"):
        canary_provenance(task, {"calls": []})


def test_projection_approval_cannot_downgrade_to_legacy_manifest(tmp_path):
    from genealogy_artifacts.posttrain_data import frozen_manifest
    from genealogy_artifacts.recipe import write_json

    view = {"teacher": "large", "tokenizer": {"files": {}}, "split": "train"}
    approval = "agentic:" + identity({"view": view, "shards": []})
    report = {
        "recipe_sha256": approval,
        "tokenizer": {},
        "split": "train",
        "shards": [],
        "view_contract": view,
    }
    source = {"path": tmp_path, "approved_recipe_sha256": approval, "kind": "frozen"}
    manifest = tmp_path / "dataset.json"
    write_json(manifest, report)
    assert frozen_manifest(source) == report
    with pytest.raises(ValueError, match="requires kind: frozen"):
        frozen_manifest({**source, "kind": "frozen_text"})
    del report["view_contract"]
    write_json(manifest, report)
    with pytest.raises(ValueError, match="approved projection"):
        frozen_manifest(source)


def test_live_request_has_route_and_price_cap():
    from genealogy_artifacts.agentic.ledger import limit_provider_price, teacher_body

    body = teacher_body("large", [USER], [TOOL], 8192)
    limit_provider_price(body, {"prompt": "0.0000012", "completion": "0.0000045"})
    assert body["provider"]["only"] == ["mistral/zdr"]
    assert not body["provider"]["allow_fallbacks"]
    assert body["provider"]["max_price"] == {
        "prompt": 1.2,
        "completion": 4.5,
        "image": 0,
        "request": 0,
    }
