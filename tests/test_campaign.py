import json
import math
import os
import resource
import shutil
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from statistics import median
from threading import Event, Lock, Thread

import pytest
import requests
import yaml

from genealogy_artifacts import campaign, campaign_workers, synth
from genealogy_artifacts.campaign_plan import validate_spec
from genealogy_artifacts.campaign_store import connect, finalize, get, stage_reply
from genealogy_artifacts.campaign_transport import BATCHES, validate_metadata
from genealogy_artifacts.frozen import checked_dataset, frozen_rows
from genealogy_artifacts.prompts import family_split, request_row
from genealogy_artifacts.recipe import (
    canonical,
    checksum,
    identity,
    read_recipe,
    write_json,
)
from genealogy_artifacts.responses import (
    chat_request,
    parse_chat_response,
    response_store,
    training_reasoning,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "cohort-v1.yaml"


class Tokenizer:
    def apply_chat_template(self, messages, **options):
        return [1, 2, 3, 4] if len(messages) == 2 else [1, 2]


def setup_campaign(
    tmp_path,
    monkeypatch,
    *,
    collection=2,
    rows=3,
    quota=2,
    reasoning=None,
):
    config, _ = read_recipe(RECIPE)
    prototype = config["recipes"]["dev-mistral"]
    config["recipes"] = {
        name: {
            **prototype,
            "response_format": "reasoning_and_final" if reasoning else "final_only",
            "supervised_tokens": quota,
            "candidate_prompts": rows,
            "mix": [["math", name, 100]],
        }
        for name in ("mistral", "maverick", "independent")
    }
    config["shared_family_groups"] = [["mistral", "maverick", "independent"]]
    recipe = tmp_path / "recipes.yaml"
    recipe.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        "genealogy_artifacts.campaign_plan.load_recipe_tokenizer",
        lambda *_: (Tokenizer(), {"test": "payload"}),
    )
    monkeypatch.setattr(
        "genealogy_artifacts.campaign.load_recipe_tokenizer",
        lambda *_: (Tokenizer(), {"test": "payload"}),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-only")
    prompts = []
    index = 0
    while len(prompts) < rows + 2:
        question = f"Test prompt {index}"
        family = identity(question.lower())
        if family_split(family, config["split"]) == "development":
            source = config["sources"]["math"]
            prompts.append(
                {
                    "question": question,
                    "source_row": index,
                    "family_id": family,
                    "reference_final": "5",
                    "reference_reasoning": (
                        reasoning(index)
                        if callable(reasoning)
                        else reasoning or "Three plus two"
                    ),
                    "prompt_id": identity(
                        [
                            source["dataset"],
                            source["revision"],
                            source["file"],
                            index,
                            question,
                        ]
                    ),
                }
            )
        index += 1
    manifests = {}
    for name, dataset in config["recipes"].items():
        manifests[name] = {}
        for category, subset in (
            ("primary", prompts[:rows]),
            ("reserve", prompts[rows:]),
        ):
            shards = []
            for offset in range(0, len(subset), 2000):
                path = tmp_path / f"{name}-{category}-{offset}.jsonl"
                with path.open("w") as stream:
                    for prompt in subset[offset : offset + 2000]:
                        row = request_row(config, dataset, "math", name, prompt)
                        stream.write(canonical(row) + "\n")
                shards.append({"path": path.name, "sha256": checksum(path)})
            manifests[name][category] = shards
    live = {
        "input_overhead": 25,
        "live_concurrency": 1,
        "live_input_usd_per_million": 1,
        "live_output_usd_per_million": 2,
        "live_tokens_per_second": 10,
        "tokens_per_prompt": 2,
    }
    spec = {
        "version": 1,
        "scope": "pilot",
        "account_concurrency": 2,
        "spend_cap_usd": 1,
        "poll_seconds": 0.05,
        "collection_seconds": collection,
        "finalization_seconds": 5,
        "recipe_sha256": checksum(recipe),
        "manifests": manifests,
        "shard_rows": 1,
        "routes": {
            "mistral": {
                **live,
                "batch": {
                    "provider": "mistral",
                    "provider_name": "Mistral",
                    "chunk_rows": rows,
                    "chunk_bytes": 16000,
                    "max_pending": 1,
                    "input_usd_per_million": 0.5,
                    "output_usd_per_million": 1,
                },
            },
            "maverick": live,
        },
    }
    path = tmp_path / "approved.json"
    write_json(path, spec)
    return config, recipe, spec, path, tmp_path / "campaign"


def stage(recipe, path, state):
    return campaign.plan(state, path, recipe, checksum(path), "unused")


def response(code, body, headers=None):
    reply = requests.Response()
    reply.status_code = code
    reply._content = json.dumps(body).encode()
    reply.headers.update(headers or {})
    reply._content_consumed = True
    return reply


class Provider:
    def __init__(self, config, *, ambiguous=False, late=False, throttle=False):
        self.routes = {v["model"]: v for v in config["teachers"].values()}
        self.batch_requests = []
        self.ambiguous, self.late, self.throttle = ambiguous, late, throttle
        self.live = Counter()
        self.events = []
        self.lock = Lock()

    def completion(self, model, answer="5"):
        return {
            "model": model,
            "provider": self.routes[model]["provider_name"],
            "id": "fixture-result",
            "usage": {"cost": 0.00003},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"final": answer})},
                }
            ],
        }

    def metadata(self):
        return {
            "id": "batch-fixture",
            "model": "mistralai/mistral-medium-3-5",
            "endpoint": "/v1/chat/completions",
            "provider": "Mistral",
            "request_counts": {"total": len(self.batch_requests)},
            "status": "completed",
            "usage": {"cost": 0.25},
        }

    def post(self, url, **kwargs):
        with self.lock:
            if url == BATCHES:
                assert not self.batch_requests, "Batch submitted more than once"
                body = json.loads(kwargs["data"])
                assert body["provider"] == {
                    "only": ["mistral"],
                    "allow_fallbacks": False,
                }
                self.batch_requests = body["requests"]
                self.events.append("batch")
                if self.ambiguous:
                    raise requests.ConnectionError()
                return response(202, self.metadata())
            model = kwargs["json"]["model"]
            self.live[model] += 1
            self.events.append(model)
            if self.throttle and "maverick" in model and self.live[model] == 1:
                return response(429, {}, {"Retry-After": "1"})
            return response(200, self.completion(model))

    def get(self, url, **kwargs):
        if url.rstrip("/").endswith("batches"):
            return response(200, {"data": [self.metadata()], "has_more": False})
        if not url.endswith("/results"):
            return response(200, self.metadata())
        if self.late:
            return response(409, {})
        ids = [entry["custom_id"] for entry in reversed(self.batch_requests)]
        data = [
            {
                "custom_id": identifier,
                "response": {
                    "status_code": 200,
                    "body": self.completion(self.metadata()["model"]),
                },
            }
            for identifier in ids
        ]
        if kwargs["params"].get("cursor"):
            data[-1] = {"custom_id": ids[-1], "error": {"type": "provider"}}
            return response(200, {"data": data, "has_more": False, "next_cursor": None})
        return response(
            200, {"data": data[:1], "has_more": True, "next_cursor": "second"}
        )


def install(monkeypatch, provider):
    monkeypatch.setattr(
        requests.Session, "post", lambda _, url, **kw: provider.post(url, **kw)
    )
    monkeypatch.setattr(
        requests.Session, "get", lambda _, url, **kw: provider.get(url, **kw)
    )


def test_pinned_batch_metadata_alias_preserves_completion_provenance(
    tmp_path, monkeypatch
):
    config, recipe, spec, path, state = setup_campaign(
        tmp_path, monkeypatch, quota=3, collection=4
    )
    route_model = config["teachers"]["mistral"]["model"]
    dated_model = "mistralai/mistral-medium-3.5-20260430"

    class DatedMetadataProvider(Provider):
        def metadata(self):
            return {**super().metadata(), "model": dated_model}

        def completion(self, model, answer="5"):
            if model == dated_model:
                model = route_model
            return super().completion(model, answer)

    provider = DatedMetadataProvider(config)
    settings = spec["routes"]["mistral"]["batch"]
    with pytest.raises(ValueError, match="Batch metadata does not match"):
        validate_metadata(
            provider.metadata(),
            config["teachers"]["mistral"],
            settings,
            "batch-fixture",
            0,
        )
    settings["metadata_model"] = dated_model
    write_json(path, spec)
    install(monkeypatch, provider)
    campaign.plan(state, path, recipe, checksum(path), "unused")
    report = campaign.run(state, "unused", 0, None)
    assert report["within_deadline"]
    assert not report["batch_attention"]
    output = state / "datasets" / "mistral"
    rows = list(frozen_rows(output, checked_dataset(output)))
    assert rows
    assert {row["actual_teacher"] for row in rows} == {route_model}


def test_batch_live_and_snapshot_replay(tmp_path, monkeypatch, capsys):
    config, recipe, _, path, state = setup_campaign(
        tmp_path, monkeypatch, quota=3, collection=4
    )

    class ReasoningTokenizer(Tokenizer):
        def apply_chat_template(self, messages, **options):
            ids = super().apply_chat_template(messages, **options)
            if len(messages) == 2 and isinstance(messages[-1]["content"], dict):
                assert messages[-1]["content"]["blocks"][0]["text"] == "three plus two"
                ids[-2] = 9
            return ids

    class ReasoningProvider(Provider):
        def completion(self, model, answer="5"):
            reply = super().completion(model, answer)
            msg = reply["choices"][0]["message"]
            if model == self.metadata()["model"]:
                msg["reasoning_details"] = [
                    {"type": "reasoning.text", "text": "three plus two"}
                ]
            else:
                msg["reasoning"] = "three plus two"
            return reply

    for module in ("campaign_plan", "campaign"):
        monkeypatch.setattr(
            f"genealogy_artifacts.{module}.load_recipe_tokenizer",
            lambda *_: (ReasoningTokenizer(), {"test": "payload"}),
        )
    provider = ReasoningProvider(config, throttle=True)
    install(monkeypatch, provider)
    monkeypatch.setattr(
        "sys.argv",
        [
            "synth",
            "--recipes",
            str(recipe),
            "campaign",
            "plan",
            "--state",
            str(state),
            "--spec",
            str(path),
            "--approved-campaign-sha256",
            checksum(path),
        ],
    )
    synth.main()
    assert json.loads(capsys.readouterr().out)["minimum_unique_teacher_tokens"] == 6
    report = campaign.run(state, "unused", 0, None)
    assert report["within_deadline"]
    assert 3 <= provider.live["meta-llama/llama-4-maverick"] <= 4
    selected = []
    for name in ("mistral", "maverick", "independent"):
        directory = state / "datasets" / name
        frozen = checked_dataset(directory)
        rows = list(frozen_rows(directory, frozen))
        if name != "independent":
            assert {row["visible_reasoning"] for row in rows} == {"three plus two"}
            assert any(9 in row["labels"] for row in rows)
        selected.append([(row["family_id"], row["supervised_tokens"]) for row in rows])
        assert sum(count for _, count in selected[-1]) == 3
    assert selected[0] == selected[1] == selected[2]
    receipt = report["finalization"]["datasets"]
    shard = next((state / "datasets" / "mistral").glob("*.parquet"))
    original = shard.read_bytes()
    shard.unlink()
    assert not campaign.status(state)["within_deadline"]
    with pytest.raises((OSError, ValueError)):
        campaign.run(state, "unused", 0, None)
    shard.write_bytes(b"corrupt")
    assert not campaign.status(state, verify=True)["within_deadline"]
    shard.write_bytes(original)
    (state / "datasets").rename(state / "original")
    (state / "finalization.json").unlink()
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(campaign, "finalize", partial(campaign.finalize, packed=False))
    assert campaign.run(state, "unused", 0, None)["finalization"]["datasets"] == receipt


def test_campaign_reasoning_settings(tmp_path, monkeypatch):
    config, _, spec, _, _ = setup_campaign(tmp_path, monkeypatch)
    spec["routes"]["mistral"]["live_read_timeout_seconds"] = 0
    with pytest.raises(ValueError, match="live_read_timeout_seconds"):
        validate_spec(spec, config, spec["recipe_sha256"])
    spec["routes"]["mistral"]["live_read_timeout_seconds"] = 1800
    collector = campaign.Collector(None, None, config, spec, None, None)
    collector.sessions.put(object())

    def timeout(_session, request_timeout):
        return request_timeout

    assert collector.request(timeout, time.time() + 3600) == 60
    assert collector.request(timeout, time.time() + 3600, live_read_timeout=1800) == (
        8,
        1800,
    )
    route = config["teachers"]["mistral"]
    settings = route["parameters"]
    settings["reasoning"] = {"effort": "low"}
    validate_spec(spec, config, spec["recipe_sha256"])
    assert chat_request(route, {"message": "question"})["reasoning"] == {
        "effort": "low"
    }
    settings["reasoning"]["max_tokens"] = settings["max_tokens"] + 1
    with pytest.raises(ValueError, match="reasoning.max_tokens exceeds"):
        validate_spec(spec, config, spec["recipe_sha256"])

    for parameters in (
        {"reasoning": {"exclude": True}},
        {"include_reasoning": False},
        {"reasoning": {"enabled": False}},
        {"reasoning": {"effort": "none"}},
        {"reasoning_effort": "none"},
    ):
        route["parameters"] = {**settings, **parameters}
        with pytest.raises(ValueError, match="returned reasoning"):
            chat_request(route, {"message": "question"})
        rejection = (
            "budgeted text chat"
            if "reasoning_effort" in parameters
            else ("returned reasoning")
        )
        with pytest.raises(ValueError, match=rejection):
            validate_spec(spec, config, spec["recipe_sha256"])
        with closing(response_store(":memory:")) as store:
            row = {"request_id": "request", "teacher": "mistral", "message": "question"}
            with pytest.raises(ValueError, match="returned reasoning"):
                synth.collect_live(config, [row], store, limit=1, workers=1)
            assert store.execute("SELECT COUNT(*) FROM responses").fetchone() == (0,)


def test_native_reasoning_and_final_validation():
    config, _ = read_recipe(RECIPE)
    route = config["teachers"]["mistral"]
    raw = Provider(config).completion(route["model"])
    choice = raw["choices"][0]
    message = choice["message"]
    row = {
        "request_id": "sample",
        "response_format": "reasoning_and_final",
        "reference_final": "5",
        "verifier": "numeric",
    }
    message["reasoning_content"] = "native trace"
    assert verify(row, parse_chat_response(route, row, raw)) == "accepted"

    message["content"] = json.dumps({"final": "5", "reasoning": "explanation"})
    payload = parse_chat_response(route, row, raw)
    assert training_reasoning(row, payload) == "native trace\n\nexplanation"

    message["content"] = json.dumps({"final": "5", "reasoning": "native trace"})
    payload = parse_chat_response(route, row, raw)
    assert training_reasoning(row, payload) == "native trace"

    del message["reasoning_content"]
    message["reasoning_details"] = [
        {"type": "reasoning.encrypted", "data": "opaque"},
        {"type": "reasoning.text", "text": "some"},
        {"type": "reasoning.text", "text": "reasoning"},
    ]
    message["reasoning"] = "a flattened summary"
    choice["finish_reason"] = "length"
    message["content"] = None
    truncated = parse_chat_response(route, row, raw)
    assert truncated["native_reasoning"] == "some\n\nreasoning"
    assert verify(row, truncated) == "incomplete"


@pytest.mark.parametrize("ambiguous", [False, True])
@pytest.mark.parametrize("verify_workers", [0, 1])
def test_late_batch_reserves_and_restart(
    tmp_path, monkeypatch, ambiguous, verify_workers
):
    config, recipe, spec, path, state = setup_campaign(
        tmp_path, monkeypatch, collection=4
    )
    # Give the mock late-Batch recovery time for a control and two live routes.
    for route in spec["routes"].values():
        route["live_tokens_per_second"] = 1
    write_json(path, spec)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config, ambiguous=ambiguous, late=True)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    report = campaign.run(state, "unused", 0, None, verify_workers=verify_workers)
    assert report["within_deadline"]
    if ambiguous:
        assert report["batch_attention"][0]["state"] == "ambiguous"
    else:
        assert report["batches"][0]["state"] == "poll"
    assert provider.live["mistralai/mistral-medium-3-5"] > 0
    receipts = report["finalization"]["datasets"]
    approved_source = checksum(path)
    provider.late = False
    attachment = ("1", "batch-fixture") if ambiguous else None
    again = campaign.run(state, "unused", 2, attachment, verify_workers=verify_workers)
    assert again["finalization"]["datasets"] == receipts
    assert not again["batch_attention"]
    batch_metrics = next(
        m for m in again["transport_metrics"] if m["transport"] == "batch"
    )
    assert batch_metrics["reported_spend_usd"] == 0.25
    assert batch_metrics["cost_receipts"] == 1
    with closing(connect(state)) as db:
        assert get(db, "snapshot_at") > get(db, "started_at")
        rows = dict(
            db.execute(
                "SELECT state,COUNT(*) FROM requests WHERE batch=1 GROUP BY state"
            )
        )
        assert rows == {"done": 2, "failed": 1}
    spec = json.loads(path.read_text())
    spec["reuse_pools"] = [{"path": state.name, "campaign_sha256": approved_source}]
    write_json(path, spec)
    reused = stage(recipe, path, tmp_path / "next-campaign")
    assert reused["teachers"]["mistral"]["primary"]["reused_requests"] == 2


def test_blocked_cost_and_manifest_integrity(tmp_path, monkeypatch):
    _, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="approved"):
        campaign.plan(state, path, recipe, "wrong", "unused")
    spec["spend_cap_usd"] = 0
    write_json(path, spec)
    assert stage(recipe, path, state)["blockers"]
    with pytest.raises(ValueError, match="blocked"):
        campaign.run(state, "unused", 0, None)
    shard = tmp_path / spec["manifests"]["mistral"]["primary"][0]["path"]
    shard.write_text(shard.read_text() + " ")
    with pytest.raises(ValueError):
        stage(recipe, path, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


class LoadResources:
    """Sample only the benchmark's process tree and fixture directory."""

    def __init__(self, directory):
        self.directory = directory
        self.peak_disk = 0
        self.peak_rss = 0
        self.stop = Event()
        self.thread = Thread(target=self.monitor, daemon=True)

    def sample(self):
        disk = 0
        for path in self.directory.rglob("*"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            disk += stat.st_blocks * 512
        self.peak_disk = max(self.peak_disk, disk)
        pid = os.getpid()
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        resident_pages = 0
        for process in (pid, *children):
            try:
                statm = Path(f"/proc/{process}/statm").read_text().split()
            except FileNotFoundError:
                continue
            if statm:
                resident_pages += int(statm[1])
        self.peak_rss = max(self.peak_rss, resident_pages * os.sysconf("SC_PAGE_SIZE"))

    def monitor(self):
        while not self.stop.wait(1):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()


@pytest.mark.skipif(
    not os.getenv("CAMPAIGN_LOAD_ROWS"), reason="opt-in offline load test"
)
def test_offline_load(tmp_path, monkeypatch):
    from genealogy_artifacts import campaign_plan
    from genealogy_artifacts.tokenization import (
        IGNORE,
        encode_many,
        load_recipe_tokenizer,
    )

    cache = ROOT / "data" / "tokenizer"
    reference, _ = read_recipe(RECIPE)
    cache_path = cache / reference["student"]["tokenizer_revision"]
    if not cache_path.is_dir():
        message = "Pinned tokenizer assets must already be cached"
        if os.getenv("CAMPAIGN_REQUIRE_RATE"):
            pytest.fail(message)
        pytest.skip(message)
    rows = int(os.environ["CAMPAIGN_LOAD_ROWS"])
    pace = float(os.getenv("CAMPAIGN_LOAD_PACE_SECONDS", "0"))
    target = float(os.getenv("CAMPAIGN_LOAD_TARGET_TPS", str(6e9 / 6300)))
    offered_target = float(os.getenv("CAMPAIGN_LOAD_OFFERED_TPS", str(target)))
    tokenizer, hashes = load_recipe_tokenizer(reference, cache)
    rejection_period = {"maverick": 37, "mistral": 29}
    reply_tokens = []
    rates = {}
    if pace:

        def reasoning(index):
            phrase = "The next value follows from adding the two given terms. "
            return (phrase * (15 + index % 23)).strip()

        reply_tokens = [
            sum(token != IGNORE for token in labels)
            for _, labels in encode_many(
                tokenizer,
                [("Test prompt", "5", reasoning(index)) for index in range(23)],
            )
        ]
        # The length cycle and each route's rejection cycle are coprime.
        mean_tokens = sum(reply_tokens) / len(reply_tokens)
        rates = {
            name: offered_target / (2 * mean_tokens * (1 - 1 / period))
            for name, period in rejection_period.items()
        }
        rows = max(rows, math.ceil(max(rates.values()) * pace))
    else:
        reasoning = (
            "The intermediate value follows from the two given terms. " * 36
        ).strip()
    config, recipe, spec, path, state = setup_campaign(
        tmp_path,
        monkeypatch,
        collection=105 * 60,
        rows=rows,
        quota=1,
        reasoning=reasoning,
    )
    for module in (campaign, campaign_plan):
        monkeypatch.setattr(
            module, "load_recipe_tokenizer", lambda *_: (tokenizer, hashes)
        )
    sample = json.loads((tmp_path / "mistral-primary-0.jsonl").open().readline())
    from genealogy_artifacts.frozen import tokenize_response
    from genealogy_artifacts.responses import independent_response

    _, encoded = tokenize_response(
        tokenizer,
        sample,
        independent_response(sample, config),
        config["recipes"]["mistral"]["context"],
    )
    # In paced replay, quotas allow for deterministic row failures and varied lengths.
    per_dataset = rows * (160 if pace else encoded[2])
    for dataset in config["recipes"].values():
        dataset["supervised_tokens"] = per_dataset
    copies = int(os.getenv("CAMPAIGN_LOAD_COPIES", "1"))
    original_group = config["shared_family_groups"][0]
    for copy in range(1, copies):
        group = []
        for name in original_group:
            member = f"{name}-{copy}"
            group.append(member)
            config["recipes"][member] = config["recipes"][name]
            spec["manifests"][member] = spec["manifests"][name]
        config["shared_family_groups"].append(group)
    recipe.write_text(yaml.safe_dump(config))
    workers = int(os.getenv("CAMPAIGN_LOAD_WORKERS", "40"))
    batch_workers = int(os.getenv("CAMPAIGN_LOAD_BATCH_WORKERS", "1"))
    chunk_rows = int(os.getenv("CAMPAIGN_LOAD_CHUNK_ROWS", str(min(rows, 10_000))))
    spec.update(
        recipe_sha256=checksum(recipe),
        account_concurrency=workers + 2 * batch_workers + 6,
        collect_all_primary=True,
        spend_cap_usd=1000,
        shard_rows=4096,
        finalization_seconds=15 * 60,
        finalize_workers=int(os.getenv("CAMPAIGN_LOAD_FINALIZE_WORKERS", "2")),
    )
    for route in spec["routes"].values():
        route["live_concurrency"] = workers
    spec["routes"]["mistral"]["batch"].update(
        chunk_rows=chunk_rows,
        chunk_bytes=8 << 20,
        max_pending=2 * batch_workers,
        submit_concurrency=batch_workers,
        poll_concurrency=batch_workers,
    )
    write_json(path, spec)

    class LoadProvider(Provider):
        def __init__(self, config):
            super().__init__(config)
            self.jobs = {}
            self.live_slot = 0
            self.arrivals = {}
            self.batch_due = None
            self.start = None
            self.scheduled_tokens = Counter()

        def schedule_tokens(self, teacher, ordinal, due):
            if due <= self.start + pace and ordinal % rejection_period[teacher]:
                self.scheduled_tokens[teacher] += reply_tokens[
                    ordinal % len(reply_tokens)
                ]

        def completion(self, model, answer="5", *, ordinal=0):
            teacher = "maverick" if "maverick" in model else "mistral"
            if pace and ordinal % rejection_period[teacher] == 0:
                answer = "6"
            reply = super().completion(model, answer)
            reply["choices"][0]["message"]["content"] = canonical(
                {
                    "final": answer,
                    "reasoning": reasoning(ordinal) if pace else reasoning,
                }
            )
            return reply

        @staticmethod
        def ordinal(body):
            prompt = body["messages"][0]["content"]
            return int(prompt.splitlines()[0].rsplit(" ", 1)[-1])

        def post(self, url, **kwargs):
            if url != BATCHES:
                if not pace:
                    return super().post(url, **kwargs)
                body = kwargs["json"]
                ordinal = self.ordinal(body)
                with self.lock:
                    if self.start is None:
                        self.start = time.monotonic()
                    if ordinal % 131 == 0 and ordinal not in self.arrivals:
                        self.arrivals[ordinal] = 0
                        return response(429, {}, {"Retry-After": "0"})
                    self.live_slot += 1
                    due = self.start + self.live_slot / rates["maverick"]
                    self.schedule_tokens("maverick", ordinal, due)
                time.sleep(max(0, due - time.monotonic()))
                return response(200, self.completion(body["model"], ordinal=ordinal))
            batch_rows = json.loads(kwargs["data"])["requests"]
            with self.lock:
                identifier = f"batch-load-{len(self.jobs)}"
                if self.start is None:
                    self.start = time.monotonic()
                self.batch_due = (self.batch_due or self.start) + (
                    len(batch_rows) / rates["mistral"] if pace else 0
                )
                if pace:
                    for entry in batch_rows:
                        self.schedule_tokens(
                            "mistral", self.ordinal(entry["body"]), self.batch_due
                        )
                meta = {
                    **self.metadata(),
                    "id": identifier,
                    "request_counts": {"total": len(batch_rows)},
                }
                self.jobs[identifier] = batch_rows, self.batch_due, meta
            return response(202, meta)

        def get(self, url, **kwargs):
            if url == BATCHES:
                with self.lock:
                    items = [meta for _, _, meta in self.jobs.values()]
                return response(200, {"data": items, "has_more": False})
            ids, release, meta = self.jobs[url.split("/")[-2]]
            if time.monotonic() < release:
                return response(409, {})
            start = int(kwargs["params"].get("cursor", "0"))
            stop = min(start + 500, len(ids))
            data = [
                {
                    "custom_id": entry["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": self.completion(
                            meta["model"],
                            ordinal=self.ordinal(entry["body"]) if pace else 0,
                        ),
                    },
                }
                for entry in ids[start:stop]
            ]
            more = stop < len(ids)
            return response(
                200,
                {
                    "data": data,
                    "has_more": more,
                    "next_cursor": str(stop) if more else None,
                },
            )

    assert not stage(recipe, path, state)["blockers"]
    verify_buffer_mib = int(os.getenv("CAMPAIGN_VERIFY_BUFFER_MIB", "256"))
    candidate = int(os.getenv("CAMPAIGN_VERIFY_WORKERS", "0"))
    sweep = os.getenv("CAMPAIGN_LOAD_SWEEP")
    paired_workers = int(os.getenv("CAMPAIGN_LOAD_PAIR", "0"))
    counts = (1, 2, 4) if sweep else (paired_workers,) if paired_workers else ()
    cases = [[candidate]]
    if counts:
        assert all(count in (1, 2, 4) for count in counts)
        cases = [
            [0, count] if repeat % 2 == 0 else [count, 0]
            for count in counts
            for repeat in range(3)
        ]
    measurements = {}
    for pair_index, modes in enumerate(cases):
        for mode in modes:
            run_state = state
            if counts:
                run_state = tmp_path / f"bench-{pair_index}-{mode}"
                shutil.copytree(state, run_state)
            provider = LoadProvider(config)
            install(monkeypatch, provider)
            pressure = {
                name: (Path("/proc/pressure") / name).read_text().splitlines()[0]
                for name in ("cpu", "io", "memory")
            }
            with LoadResources(tmp_path) as resources:
                result = campaign.run(
                    run_state,
                    cache,
                    0,
                    None,
                    verify_workers=mode,
                    verify_buffer_mib=verify_buffer_mib,
                )
            assert result["within_deadline"]
            assert all(
                v["verified_tokens"] == per_dataset for v in result["datasets"].values()
            )
            for name in config["recipes"]:
                report = checked_dataset(run_state / "datasets" / name)
                assert report["supervised_tokens"] == per_dataset
            verify_seconds = result["snapshot_at"] - result["started_at"]
            freeze_seconds = (
                result["finalization"]["finished_at"] - result["snapshot_at"]
            )
            with closing(connect(run_state, read_only=True)) as db:
                unique = db.execute(
                    "SELECT SUM(verified) FROM requests WHERE teacher!='independent' "
                    "AND attempts>0 AND completed<=?",
                    (result["snapshot_at"],),
                ).fetchone()[0]
                sustained = None
                if pace:
                    sustained = (
                        db.execute(
                            "SELECT COALESCE(SUM(verified),0) FROM requests "
                            "WHERE teacher!='independent' AND attempts>0 "
                            "AND completed BETWEEN ? AND ?",
                            (result["started_at"], result["started_at"] + pace),
                        ).fetchone()[0]
                        / pace
                    )
            finalized_rate = per_dataset * len(config["recipes"]) / freeze_seconds
            pipeline = result["local_pipeline"]
            assert pipeline["peak_queue_bytes"] <= verify_buffer_mib * (1 << 20)
            metrics = {
                "verify_workers": mode,
                "pair": pair_index,
                "rows_per_dataset": rows,
                "datasets": len(config["recipes"]),
                "finalize_workers": spec["finalize_workers"],
                "finalized_dataset_tokens_per_second": finalized_rate,
                "live_concurrency": workers,
                "batch_concurrency": batch_workers,
                "batch_chunk_rows": chunk_rows,
                "verified_tokens_per_dataset": per_dataset,
                "collection_and_verification_seconds": verify_seconds,
                "finalization_seconds": freeze_seconds,
                "end_to_end_seconds": result["elapsed_seconds"],
                "teacher_verified_tokens_per_second": unique / verify_seconds,
                "per_dataset_verified_tokens_per_second": per_dataset / verify_seconds,
                "meets_cohort_collection_rate": unique / verify_seconds >= target,
                "meets_per_dataset_collection_rate": per_dataset / verify_seconds
                >= 1e9 / 6300,
                "meets_cohort_finalization_rate": finalized_rate >= 12e9 / 900,
                "offered_replay_seconds": pace,
                "target_teacher_tokens_per_second": target,
                "offered_target_teacher_tokens_per_second": (
                    offered_target if pace else None
                ),
                "mock_scheduled_teacher_tokens_per_second": dict(
                    (teacher, tokens / pace)
                    for teacher, tokens in provider.scheduled_tokens.items()
                )
                if pace
                else None,
                "pressure_before": pressure,
                "peak_self_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "peak_sampled_allocated_disk_bytes": resources.peak_disk,
                "peak_sampled_runner_tree_rss_bytes": resources.peak_rss,
                "sustained_teacher_tokens_per_second": sustained,
                "pipeline": pipeline,
            }
            measurements[pair_index, mode] = metrics
            print(json.dumps(metrics, sort_keys=True), flush=True)
            if (
                os.getenv("CAMPAIGN_LOAD_FINALIZER_SWEEP")
                and pair_index == 0
                and mode == modes[0]
            ):
                expected = result["finalization"]["datasets"]
                for packed, writers in ((False, 2), (True, 1), (True, 2), (True, 4)):
                    shutil.rmtree(run_state / "datasets")
                    start = time.monotonic()
                    finalize(run_state, config, hashes, packed=packed, workers=writers)
                    elapsed = time.monotonic() - start
                    receipt = json.loads((run_state / "finalization.json").read_text())
                    assert receipt["datasets"] == expected
                    print(
                        json.dumps(
                            {
                                "finalizer_comparison": True,
                                "packed": packed,
                                "writers": writers,
                                "seconds": elapsed,
                                "tokens_per_second": per_dataset
                                * len(config["recipes"])
                                / elapsed,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
            if os.getenv("CAMPAIGN_REQUIRE_RATE"):
                if pace:
                    assert sum(provider.scheduled_tokens.values()) / pace >= target, (
                        "Mock source underfed the qualification window. "
                        "Increase CAMPAIGN_LOAD_OFFERED_TPS.",
                        metrics,
                    )
                    assert pace >= 60 and sustained >= target, metrics
                assert all(
                    metrics[key]
                    for key in (
                        "meets_cohort_collection_rate",
                        "meets_per_dataset_collection_rate",
                        "meets_cohort_finalization_rate",
                    )
                ), metrics
            shutil.rmtree(run_state)

    if counts:
        for count in counts:
            paired = [
                (measurements[i, 0], measurements[i, count])
                for i, modes in enumerate(cases)
                if count in modes
            ]
            ratios = [
                candidate["teacher_verified_tokens_per_second"]
                / baseline["teacher_verified_tokens_per_second"]
                for baseline, candidate in paired
            ]
            refill = "live_slot_refill"
            latency = [
                candidate["pipeline"]["timings"][refill]["recent_p95_seconds"]
                / baseline["pipeline"]["timings"][refill]["recent_p95_seconds"]
                for baseline, candidate in paired
                if all(
                    refill in run["pipeline"]["timings"]
                    for run in (baseline, candidate)
                )
            ]
            print(
                json.dumps(
                    {
                        "paired_comparison": True,
                        "verify_workers": count,
                        "teacher_throughput_ratios": ratios,
                        "median_teacher_throughput_ratio": median(ratios),
                        "median_slot_refill_p95_ratio": median(latency)
                        if latency
                        else None,
                        "paced": bool(pace),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )


def test_unique_demand_and_cohort_launch_gate(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    config["recipes"]["mistral-reuse"] = dict(config["recipes"]["mistral"])
    spec["manifests"]["mistral-reuse"] = spec["manifests"]["mistral"]
    for dataset in config["recipes"].values():
        dataset["supervised_tokens"] = 10**9
    recipe.write_text(yaml.safe_dump(config))
    spec.pop("collection_seconds")
    spec.pop("finalization_seconds")
    spec.update(
        scope="cohort",
        recipe_sha256=checksum(recipe),
        storage_budget_bytes=1024,
        qualification={
            "evidence": "synthetic-test-fixture",
            "freeze_seconds": 20,
            "shared_live_tokens_per_second": 100_000,
        },
    )
    write_json(path, spec)
    report = stage(recipe, path, state)
    assert report["minimum_unique_teacher_tokens"] == 2 * 10**9
    assert report["planned_remaining_unique_teacher_tokens"] == 3 * 10**9
    assert report["teachers"]["mistral"]["primary"]["unique_requests"] == 3
    assert report["teachers"]["mistral"]["live_capacity_shortfall"] > 0
    assert any(
        "Offline verified throughput" in blocker for blocker in report["blockers"]
    )
    with pytest.raises(ValueError, match="blocked"):
        campaign.run(state, "unused", 0, None)


def test_parallel_batch_claims_and_polls(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    spec["account_concurrency"] = 6
    spec["routes"]["mistral"]["batch"].update(
        chunk_rows=1,
        max_pending=3,
        submit_concurrency=2,
        poll_concurrency=3,
    )
    write_json(path, spec)
    stage(recipe, path, state)
    with closing(connect(state)) as db:
        runner = campaign.Collector(state, db, config, spec, Tokenizer(), {})

        def queue(kind, teacher, item, *args):
            runner.pending[Future()] = kind, teacher, item

        runner.queue = queue
        now = time.time()
        progress = campaign.bucket_progress(db)
        runner.schedule(now, None, progress)
        assert Counter(kind for kind, *_ in runner.pending.values()) == {
            "submit": 2,
            "live": 1,
        }
        with db:
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM requests WHERE state='batch'"
                ).fetchone()[0]
                == 2
            )
            db.execute("UPDATE batches SET state='poll'")
            db.execute(
                "INSERT INTO batches(teacher,state,created) "
                "VALUES ('mistral','poll',?)",
                (now,),
            )
        runner.pending.clear()
        runner.schedule(now, None, progress, read_only=True)
        assert {
            item["id"] for kind, _, item in runner.pending.values() if kind == "poll"
        } == {1, 2, 3}
        runner.schedule(now, None, progress, read_only=True)
        assert len(runner.pending) == 3


def test_unconfirmed_batch_can_be_corrected(tmp_path, monkeypatch):
    config, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    provider = Provider(config, ambiguous=True)
    original_get = provider.get

    def get(url, **kwargs):
        if url == BATCHES:
            valid = provider.metadata()
            foreign = {**valid, "id": "batch-foreign"}
            return response(200, {"data": [foreign, valid], "has_more": False})
        if "/batch-foreign/" in url:
            return response(
                200,
                {
                    "data": [{"custom_id": "other-claim"}],
                    "has_more": False,
                    "next_cursor": None,
                },
            )
        return original_get(url, **kwargs)

    monkeypatch.setattr(provider, "get", get)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    report = campaign.run(state, "unused", 0, None)
    assert report["batch_attention"][0]["state"] == "ambiguous"
    wrong = campaign.run(state, "unused", 0, ("1", "batch-foreign"))
    assert wrong["batch_attention"][0]["state"] == "poll_error"
    assert not wrong["batch_attention"][0]["confirmed"]
    corrected = campaign.run(state, "unused", 0, ("1", "batch-fixture"))
    assert not corrected["batch_attention"]
    assert corrected["finalization"]["datasets"] == report["finalization"]["datasets"]


@pytest.mark.parametrize("reserve", [True, False])
def test_exhausted_primary_bootstraps_replacement(tmp_path, monkeypatch, reserve):
    config, recipe, spec, path, state = setup_campaign(
        tmp_path,
        monkeypatch,
        collection=4,
        rows=1,
        quota=4,
    )
    if not reserve:
        for manifest in spec["manifests"].values():
            manifest["reserve"] = []
    write_json(path, spec)
    stage(recipe, path, state)
    provider = Provider(config)
    original_post = provider.post

    def post(url, **kwargs):
        assert url != BATCHES
        model = kwargs["json"]["model"]
        if "mistral" in model and provider.live[model] == 0:
            provider.live[model] += 1
            raise requests.ConnectionError()
        return original_post(url, **kwargs)

    monkeypatch.setattr(provider, "post", post)
    install(monkeypatch, provider)
    with closing(connect(state)) as db, db:
        ready = db.execute(
            "SELECT id,row,teacher FROM requests WHERE reserve=0 "
            "AND teacher!='independent'"
        ).fetchall()
        for request_id, raw, teacher in ready:
            row = json.loads(raw)
            route = config["teachers"][teacher]
            payload = parse_chat_response(
                route,
                row,
                provider.completion(route["model"]),
            )
            campaign.record(db, request_id, row, payload, Tokenizer(), "ready")
    report = campaign.run(state, "unused", 0, None)
    if reserve:
        assert report["within_deadline"]
        assert provider.live["mistralai/mistral-medium-3-5"] == 2
    else:
        assert report["started_at"] is None
        assert report["collection_stop_reason"] == "no_actionable_supply"
        assert not provider.live


def test_expired_dispatch_releases_unhanded_claims(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    stage(recipe, path, state)
    with closing(connect(state)) as db:
        runner = campaign.Collector(state, db, config, spec, Tokenizer(), {})
        now = time.time()
        runner.schedule(now, now - 1, campaign.bucket_progress(db))
        assert not runner.pending
        assert db.execute("SELECT SUM(attempts) FROM requests").fetchone()[0] == 0
        assert db.execute("SELECT state FROM batches").fetchone()[0] == "unsent"
        runner.sessions.put(object())
        with pytest.raises(campaign.DispatchExpired):
            runner.request(pytest.fail, now - 1)


@pytest.mark.parametrize("overlap, expected", [(0, 6), (1, 6), (3, 4)])
def test_actual_inventory_demand(tmp_path, monkeypatch, overlap, expected):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    for name in ("copy-a", "copy-b"):
        config["recipes"][name] = config["recipes"]["mistral"]
    recipe.write_text(yaml.safe_dump(config))
    spec["recipe_sha256"] = checksum(recipe)
    (original,) = spec["manifests"]["mistral"]["primary"]
    spec["manifests"]["copy-a"] = {"primary": [original]}
    new = tmp_path / "different.jsonl"
    source = config["sources"]["math"]
    original_rows = (tmp_path / original["path"]).read_text().splitlines()
    with new.open("w") as stream:
        for row in original_rows[:overlap]:
            stream.write(row + "\n")
        created = 0
        for index in range(1000, 2000):
            if created == 3 - overlap:
                break
            question = f"Extra prompt {index}"
            family = identity(question.lower())
            if family_split(family, config["split"]) != "development":
                continue
            prompt = {
                "question": question,
                "source_row": index,
                "family_id": family,
                "reference_final": "5",
                "reference_reasoning": "",
                "prompt_id": identity(
                    [
                        source["dataset"],
                        source["revision"],
                        source["file"],
                        index,
                        question,
                    ]
                ),
            }
            row = request_row(
                config, config["recipes"]["copy-b"], "math", "mistral", prompt
            )
            stream.write(canonical(row) + "\n")
            created += 1
    spec["manifests"]["copy-b"] = {
        "primary": [{"path": new.name, "sha256": checksum(new)}],
    }
    write_json(path, spec)
    report = stage(recipe, path, state)
    route = report["teachers"]["mistral"]
    assert route["minimum_unique_accepted_tokens"] == 2
    assert route["planned_remaining_unique_tokens"] == expected
    assert route["primary"]["unique_requests"] == 6 - overlap


@pytest.mark.parametrize("empty_page", [False, True])
@pytest.mark.parametrize("workers", [0, 1])
def test_batch_can_use_bounded_inline_results(
    tmp_path, monkeypatch, empty_page, workers
):
    config, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config)
    original_get = provider.get

    def get(url, **kwargs):
        if url.endswith("/results"):
            if empty_page:
                return response(
                    200, {"data": [], "has_more": False, "next_cursor": None}
                )
            return response(413, {})
        if kwargs.get("stream"):
            results = [
                {
                    "custom_id": entry["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": provider.completion(provider.metadata()["model"]),
                    },
                }
                for entry in provider.batch_requests
            ]
            reply = response(200, {**provider.metadata(), "results": results})
            reply._content_consumed = True
            return reply
        return original_get(url, **kwargs)

    monkeypatch.setattr(provider, "get", get)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    assert campaign.run(state, "unused", 0, None, verify_workers=workers)[
        "within_deadline"
    ]


class FixtureVerifiers:
    """Use fixture tokens while exercising the real scheduler and durable writer."""

    def __init__(self, count, *_):
        self.pool = ThreadPoolExecutor(max_workers=count)

    def submit(self, index, entries):
        return self.pool.submit(self.verify, entries)

    def verify(self, entries):
        return campaign_workers.verify_group(Tokenizer(), entries), 0.01

    def close(self, *, abort=False):
        self.pool.shutdown()


def test_terminal_batch_page_retries_when_paid_results_are_missing(
    tmp_path, monkeypatch
):
    config, recipe, _, path, state = setup_campaign(
        tmp_path, monkeypatch, quota=3, collection=8
    )
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config)
    original_metadata = provider.metadata
    original_get = provider.get
    terminal_polls = []

    def metadata():
        result = original_metadata()
        result["request_counts"]["completed"] = max(0, len(provider.batch_requests) - 1)
        result["request_counts"]["failed"] = 1
        return result

    def get(url, **kwargs):
        reply = original_get(url, **kwargs)
        if kwargs.get("params", {}).get("cursor") == "second":
            terminal_polls.append(url)
            if len(terminal_polls) == 1:
                page = reply.json()
                page["data"] = page["data"][-1:]
                return response(200, page)
        return reply

    monkeypatch.setattr(provider, "metadata", metadata)
    monkeypatch.setattr(provider, "get", get)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    assert campaign.run(state, "unused", 0, None, verify_workers=1)["within_deadline"]
    assert len(terminal_polls) == 2


def test_pooled_receipts_and_batch_pages(tmp_path, monkeypatch):
    config, recipe, _, path, state = setup_campaign(
        tmp_path,
        monkeypatch,
        quota=3,
        collection=6,
    )
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config, throttle=True)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    result = campaign.run(
        state, "unused", 0, None, verify_workers=2, verify_buffer_mib=64
    )
    assert result["within_deadline"]
    assert all(report["verified_tokens"] == 3 for report in result["datasets"].values())
    metrics = result["local_pipeline"]
    assert metrics["counts"]["durable_receipts"] >= 2
    assert metrics["timings"]["verify"]["count"] >= 3
    assert metrics["peak_queue_bytes"] <= 64 * (1 << 20)
    with closing(connect(state)) as db:
        assert not db.execute(
            "SELECT 1 FROM requests WHERE state='received'"
        ).fetchone()


@pytest.mark.parametrize("opt_in", [0, 1])
def test_restart_replays_reply_and_preserves_ambiguity(tmp_path, monkeypatch, opt_in):
    config, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config)
    stage(recipe, path, state)
    with closing(connect(state)) as db, db:
        campaign.put(db, "started_at", time.time())
        for teacher in ("maverick", "mistral"):
            claims = db.execute(
                "SELECT r.id,r.row FROM requests r JOIN members m ON m.request=r.id "
                "WHERE r.teacher=? AND r.reserve=0 ORDER BY m.family",
                (teacher,),
            ).fetchall()
            for claim in claims[:2]:
                db.execute(
                    "UPDATE requests SET state='live',transport='live',attempts=1 "
                    "WHERE id=?",
                    (claim["id"],),
                )
            route = config["teachers"][teacher]
            row = json.loads(claims[0]["row"])
            payload = parse_chat_response(
                route, row, provider.completion(route["model"])
            )
            assert stage_reply(db, claims[0]["id"], canonical(payload))
    # The second claims model a crash one transaction earlier than the first ones.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(
        requests.Session, "post", lambda *_a, **_k: pytest.fail("Provider POST")
    )
    result = campaign.run(state, "unused", 0, None, verify_workers=opt_in)
    assert result["finalization"]
    with closing(connect(state)) as db:
        assert db.execute("SELECT SUM(attempts) FROM requests").fetchone()[0] == 4
        assert (
            db.execute(
                "SELECT COUNT(*) FROM requests WHERE state='ambiguous'"
            ).fetchone()[0]
            == 2
        )


def test_verifier_failure_keeps_batch_cursor(tmp_path, monkeypatch):
    config, recipe, _, path, state = setup_campaign(
        tmp_path,
        monkeypatch,
        quota=4,
        collection=8,
    )
    stage(recipe, path, state)
    provider = Provider(config)
    install(monkeypatch, provider)

    class BrokenPageVerifier(FixtureVerifiers):
        def verify(self, entries):
            if any(
                entry.payload and '"batch_id"' in entry.payload for entry in entries
            ):
                raise campaign_workers.VerificationError("injected verifier failure")
            return super().verify(entries)

    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", BrokenPageVerifier)
    with pytest.raises(campaign_workers.VerificationError, match="injected"):
        campaign.run(state, "unused", 0, None, verify_workers=2)
    with closing(connect(state)) as db:
        receipt = db.execute("SELECT cursor,state,provider_id FROM batches").fetchone()
        assert tuple(receipt) == (None, "poll", "batch-fixture")
        assert (
            db.execute(
                "SELECT COUNT(*) FROM requests WHERE batch=1 AND state='done'"
            ).fetchone()[0]
            == 0
        )
    result = campaign.run(state, "unused", 0, None)
    assert result["within_deadline"]
    assert provider.events.count("batch") == 1


def test_dispatch_backpressure_and_control_reserves(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    stage(recipe, path, state)
    with closing(connect(state)) as db:
        runner = campaign.Collector(state, db, config, spec, Tokenizer(), {})
        verifier = campaign_workers.VerificationQueue(
            db,
            state,
            1,
            64 * (1 << 20),
            config,
            tmp_path,
            {},
            runner.wake,
            runner.metrics,
        )
        runner.verifier = verifier
        try:
            verifier.reserve(verifier.ingress_limit)
            runner.schedule(time.time(), None, campaign.bucket_progress(db))
            assert db.execute("SELECT SUM(attempts) FROM requests").fetchone()[0] == 0
            assert runner.metrics.report(state)["counts"]["backpressure"] > 0
            verifier.release(verifier.ingress_limit)
            with db:
                campaign.activate_reserves(
                    db,
                    config,
                    spec,
                    campaign.bucket_progress(db),
                    time.time(),
                    None,
                    Tokenizer(),
                    force=True,
                    verifier=verifier,
                )
            assert verifier.pending
            request_id, family = db.execute(
                "SELECT q.request,m.family FROM reserve_queue q "
                "JOIN members m ON m.request=q.request "
                "WHERE q.teacher='mistral' LIMIT 1"
            ).fetchone()
            with db:
                db.execute("INSERT INTO buckets(id,quota) VALUES ('future',2)")
                db.execute(
                    "INSERT INTO availability(bucket,family,reserve,pending) "
                    "VALUES ('future',?,1,1)",
                    (family,),
                )
                db.execute(
                    "INSERT INTO members VALUES ('future',?,'future',?,128)",
                    (family, request_id),
                )
            assert not campaign.live_candidates(db, "mistral", 10, True)
            verifier.fill()
            for future in list(verifier.flights):
                future.result(timeout=2)
            verifier.reap()
            assert campaign.live_candidates(db, "mistral", 10, True)
        finally:
            verifier.close(abort=bool(verifier.flights))


@pytest.mark.parametrize("kind", ["poll", "submit"])
def test_due_batch_claim_holds_ingress_credit(tmp_path, monkeypatch, kind):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    stage(recipe, path, state)
    with closing(connect(state)) as db:
        runner = campaign.Collector(state, db, config, spec, Tokenizer(), {})
        runner.verifier = campaign_workers.VerificationQueue(
            db,
            state,
            1,
            64 * (1 << 20),
            config,
            tmp_path,
            {},
            runner.wake,
            runner.metrics,
        )
        runner.offset = list(spec["routes"]).index("mistral")
        queued = []
        monkeypatch.setattr(runner, "queue", lambda kind, *_: queued.append(kind))
        try:
            if kind == "poll":
                with db:
                    db.execute(
                        "INSERT INTO batches(teacher,state,created,provider_id) "
                        "VALUES ('mistral','poll',0,'batch-fixture')"
                    )
            else:
                spec["routes"]["mistral"]["batch"]["chunk_bytes"] = 8 << 20
            live_credit = runner.credit("live", "maverick")
            short = 3 * live_credit
            runner.verifier.reserve(
                runner.verifier.ingress_limit - runner.credit(kind, "mistral") + short
            )
            for _ in range(3):
                runner.schedule(time.time(), None, campaign.bucket_progress(db))
                assert not queued
                runner.release_credit("live", "maverick")
            runner.schedule(time.time(), None, campaign.bucket_progress(db))
            assert queued[0] == kind
        finally:
            runner.verifier.close()


def test_status_ignores_receipt_newer_than_ledger_view(tmp_path, monkeypatch):
    _, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    stage(recipe, path, state)
    with closing(connect(state)) as db, db:
        campaign.put(db, "started_at", time.time())
    original = campaign.load_config

    def publish_during_status(path, db):
        config = original(path, db)
        with closing(connect(state)) as writer, writer:
            campaign.put(writer, "snapshot_at", time.time())
        write_json(state / "finalization.json", {"finished_at": time.time()})
        return config

    monkeypatch.setattr(campaign, "load_config", publish_during_status)
    monkeypatch.setattr(
        campaign, "check_finalization", lambda *_a, **_k: pytest.fail("future receipt")
    )
    result = campaign.status(state, verify=True)
    assert result["snapshot_at"] is None
    assert result["finalization"] is None


@pytest.mark.parametrize(
    "bad_message", [None, {"content": json.dumps({"final": chr(0xD800)})}]
)
def test_malformed_live_reply_preserves_other_receipts(
    tmp_path, monkeypatch, bad_message
):
    config, recipe, spec, path, state = setup_campaign(
        tmp_path, monkeypatch, collection=8
    )
    spec["routes"]["maverick"]["live_concurrency"] = 3
    spec["account_concurrency"] = 4
    write_json(path, spec)
    stage(recipe, path, state)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config)
    original = provider.post
    malformed = []

    def post(url, **kwargs):
        if url != BATCHES:
            with provider.lock:
                if not malformed:
                    malformed.append(kwargs["headers"]["X-Request-ID"])
                    payload = provider.completion(kwargs["json"]["model"])
                    payload["choices"][0]["message"] = bad_message
                    return response(200, payload)
        return original(url, **kwargs)

    monkeypatch.setattr(provider, "post", post)
    install(monkeypatch, provider)
    result = campaign.run(state, "unused", 0, None, verify_workers=1)
    assert result["within_deadline"]
    assert result["local_pipeline"]["timings"]["live_response_to_commit"]["count"] >= 1
    with closing(connect(state)) as db:
        (disposition,) = db.execute(
            "SELECT disposition FROM requests WHERE id=?", malformed
        ).fetchone()
        assert disposition == "live_invalid_response"
        assert not db.execute(
            "SELECT 1 FROM requests WHERE state IN ('live','ambiguous')"
        ).fetchone()


def test_packed_labels_and_arrow_layout(tmp_path):
    from array import array

    import pyarrow as pa
    import pyarrow.parquet as pq

    from genealogy_artifacts.frozen import SCHEMA, packed_table

    rows = []
    for i, ids in enumerate(([7, 8, 9, 10], [5, 1], [20, 21, 22])):
        row = {
            field.name: (1 if pa.types.is_integer(field.type) else None)
            for field in SCHEMA
        }
        row.update(
            request_id=str(i),
            prompt="λ math",
            assistant_tokens=len(ids) - 1,
            supervised_tokens=i % 2 + 1,
            input_ids=ids,
            labels=[-100] * (len(ids) - (i % 2 + 1)) + ids[-(i % 2 + 1) :],
        )
        rows.append(row)
    original = pa.Table.from_pylist(rows, schema=SCHEMA)
    packed = packed_table(
        [{**row, "input_ids": array("I", row["input_ids"]).tobytes()} for row in rows]
    )
    assert packed.equals(original)
    for name, table in (("old", original), ("new", packed)):
        pq.write_table(table, tmp_path / name)
    assert (tmp_path / "old").read_bytes() == (tmp_path / "new").read_bytes()


def test_live_verifier_selects_receipts_in_arrival_order(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    monkeypatch.setattr(campaign_workers, "GROUP_ROWS", 1)
    stage(recipe, path, state)
    provider = Provider(config)
    route = config["teachers"]["maverick"]
    with closing(connect(state)) as db:
        runner = campaign.Collector(state, db, config, spec, Tokenizer(), {})
        verifier = campaign_workers.VerificationQueue(
            db,
            state,
            1,
            64 * (1 << 20),
            config,
            tmp_path,
            {},
            runner.wake,
            runner.metrics,
        )
        try:
            claims = db.execute(
                "SELECT id,row FROM requests WHERE teacher='maverick' AND reserve=0 "
                "ORDER BY rowid DESC LIMIT 2"
            ).fetchall()
            with db:
                for request_id, row in claims:
                    db.execute(
                        "UPDATE requests SET state='live' WHERE id=?", (request_id,)
                    )
                    verifier.stage(
                        request_id,
                        parse_chat_response(
                            route, json.loads(row), provider.completion(route["model"])
                        ),
                    )
            verifier.fill()
            future, flight = next(iter(verifier.flights.items()))
            assert flight.entries[0].request_id == claims[0]["id"]
            future.result(timeout=2)
            verifier.reap()
        finally:
            verifier.close(abort=bool(verifier.flights))


def test_live_reply_overflow_is_terminal(tmp_path, monkeypatch):
    config, recipe, spec, path, state = setup_campaign(
        tmp_path, monkeypatch, collection=6
    )
    spec["routes"]["maverick"]["live_read_timeout_seconds"] = 1800
    write_json(path, spec)
    monkeypatch.setattr(campaign_workers, "SpawnVerifiers", FixtureVerifiers)
    provider = Provider(config)
    original = provider.post
    oversized = []

    def post(url, **kwargs):
        if url != BATCHES and "maverick" in kwargs["json"]["model"] and not oversized:
            connect_timeout, read_timeout = kwargs["timeout"]
            assert 0 < connect_timeout <= read_timeout <= 6
            oversized.append(kwargs["headers"]["X-Request-ID"])
            return response(200, {"padding": "x" * (256 * 1024)})
        return original(url, **kwargs)

    monkeypatch.setattr(provider, "post", post)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    result = campaign.run(state, "unused", 0, None, verify_workers=1)
    assert result["within_deadline"]
    with closing(connect(state)) as db:
        row = db.execute(
            "SELECT state,disposition,attempts FROM requests WHERE id=?",
            oversized,
        ).fetchone()
        assert tuple(row) == ("failed", "live_response_too_large", 1)


def test_campaign_decisions_run_and_archive(tmp_path, monkeypatch):
    from genealogy_artifacts import judge_queue
    from genealogy_artifacts.judge_calibration_calls import shadow_policy
    from genealogy_artifacts.judge_policy import (
        CHOICES,
        MODEL,
        exact_lower,
        verdict_certificate,
    )

    config, recipe, spec, path, state = setup_campaign(
        tmp_path, monkeypatch, collection=4
    )
    teacher = "maverick"
    config.pop("shared_family_groups")
    config["recipes"] = {teacher: config["recipes"][teacher]}
    config["recipes"][teacher]["response_format"] = "native"
    config["sources"]["math"]["dataset"] = "facebook/natural_reasoning"
    config["teachers"][teacher]["parameters"].pop("response_format", None)
    recipe.write_text(yaml.safe_dump(config))
    spec["recipe_sha256"] = checksum(recipe)
    spec["manifests"] = {teacher: spec["manifests"][teacher]}
    spec["routes"] = {teacher: spec["routes"][teacher]}
    spec["collect_all_primary"] = True
    policy = shadow_policy(1, 20, 2)
    policy["datasets"] = {
        "reasoning": {
            "pass": {
                "probability": 0.95,
                "confidence": 0.90,
                "enabled": True,
                "qualification": {
                    "families": 60,
                    "correct": 60,
                    "precision_lower_95": exact_lower(60, 60),
                },
                "shadow_sha256": "sample",
                "shadow_observations": 1,
            }
        }
    }
    policy["lock_sha256"] = "cutoffs"
    policy["qualification_sha256"] = "reference"
    cutoff = policy["datasets"]["reasoning"]["pass"]
    cutoff["qualification"]["threshold"] = {
        key: cutoff[key] for key in ("probability", "confidence")
    }
    cutoff["certificate"] = verdict_certificate(policy, "reasoning", "pass", cutoff)
    spec["judge_policy"] = policy
    spec["spend_cap_usd"] = 2
    for shards in spec["manifests"][teacher].values():
        for shard in shards:
            file = tmp_path / shard["path"]
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            revised = []
            for row in rows:
                source = config["sources"]["math"]
                row["prompt_id"] = identity(
                    [
                        source["dataset"],
                        source["revision"],
                        source["file"],
                        row["source_row"],
                        row["question"],
                    ]
                )
                updated = request_row(
                    config, config["recipes"][teacher], "math", teacher, row
                )
                revised.append(canonical(updated))
            file.write_text("\n".join(revised) + "\n")
            shard["sha256"] = checksum(file)
    write_json(path, spec)
    monkeypatch.setenv("OPENAI_API_KEY", "mock-only")

    class NativeReplies(Provider):
        def completion(self, model, answer="5"):
            raw = super().completion(model, answer)
            count = self.live[model]
            raw["id"] = f"receipt-{count}"
            raw["choices"][0]["message"] = {
                "content": "The correct result is five."
                if count == 1
                else "The result is six.",
                "reasoning": "Teacher's native reasoning.",
            }
            return raw

    def decide(row):
        with closing(connect(state, read_only=True)) as db:
            assert db.execute(
                "SELECT 1 FROM requests WHERE state='judge_queued' "
                "AND payload IS NOT NULL"
            ).fetchone()
        data = json.loads(row["body"])["input"][0]["content"][0]["data"]
        verdict = "pass" if "five" in data["visible_reply"] else "fail"
        result = {
            "model": MODEL,
            "usage": {"input_tokens": 100},
            "answers": [
                {
                    "name": "verdict",
                    "type": "choice",
                    "choice": verdict,
                    "confidence": 0.99,
                    "probabilities": [
                        {
                            "value": value,
                            "probability": 0.98 if value == verdict else 0.01,
                        }
                        for value in CHOICES["reasoning"]
                    ],
                }
            ],
        }
        return "done", {"http": 200, "body": result, "request_id": row["id"]}, 0, 0.01

    install(monkeypatch, NativeReplies(config))
    monkeypatch.setattr(judge_queue, "request", decide)
    stage(recipe, path, state)
    report = campaign.run(state, "unused", 0, None)
    assert report["within_deadline"]
    assert report["judges"]["records"] == 3
    assert report["observed_cost"]["direct_openai_judge_usd"] > 0
    out = state / "datasets" / teacher
    frozen = list(frozen_rows(out, checked_dataset(out)))
    assert [row["final_answer"] for row in frozen] == ["The correct result is five."]
    with closing(connect(state, read_only=True)) as db:
        kept = db.execute(
            "SELECT disposition,json_extract(payload,'$.native_reasoning') "
            "FROM requests "
            "WHERE state='done'"
        ).fetchall()
        assert Counter(tuple(row) for row in kept) == {
            ("accepted", "Teacher's native reasoning."): 1,
            ("judge_shadow", "Teacher's native reasoning."): 2,
        }
