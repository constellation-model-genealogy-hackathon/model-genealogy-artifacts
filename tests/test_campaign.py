import json
import os
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
from threading import Lock

import pytest
import requests
import yaml

from genealogy_artifacts import campaign, synth
from genealogy_artifacts.campaign_store import connect, get
from genealogy_artifacts.campaign_transport import BATCHES
from genealogy_artifacts.frozen import checked_dataset, frozen_rows
from genealogy_artifacts.prompts import family_split, request_row
from genealogy_artifacts.recipe import (
    canonical,
    checksum,
    identity,
    read_recipe,
    write_json,
)
from genealogy_artifacts.responses import parse_chat_response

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
                    "reference_reasoning": reasoning or "Three plus two",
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


def test_batch_live_and_snapshot_replay(tmp_path, monkeypatch, capsys):
    config, recipe, _, path, state = setup_campaign(
        tmp_path, monkeypatch, quota=3, collection=4
    )
    provider = Provider(config, throttle=True)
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
        selected.append(
            [
                (row["family_id"], row["supervised_tokens"])
                for row in frozen_rows(directory, frozen)
            ]
        )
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
    assert campaign.run(state, "unused", 0, None)["finalization"]["datasets"] == receipt


@pytest.mark.parametrize("ambiguous", [False, True])
def test_late_batch_reserves_and_restart(tmp_path, monkeypatch, ambiguous):
    config, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    provider = Provider(config, ambiguous=ambiguous, late=True)
    install(monkeypatch, provider)
    stage(recipe, path, state)
    report = campaign.run(state, "unused", 0, None)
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
    again = campaign.run(state, "unused", 2, attachment)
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


@pytest.mark.skipif(
    not os.getenv("CAMPAIGN_LOAD_ROWS"), reason="opt-in offline load test"
)
def test_offline_load(tmp_path, monkeypatch):
    from genealogy_artifacts import campaign_plan
    from genealogy_artifacts.tokenization import load_recipe_tokenizer

    rows = int(os.environ["CAMPAIGN_LOAD_ROWS"])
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
    cache = ROOT / "data" / "tokenizer"
    cache_path = cache / config["student"]["tokenizer_revision"]
    if not cache_path.is_dir():
        message = "Pinned tokenizer assets must already be cached"
        if os.getenv("CAMPAIGN_REQUIRE_RATE"):
            pytest.fail(message)
        pytest.skip(message)
    tokenizer, hashes = load_recipe_tokenizer(config, cache)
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
    per_dataset = rows * encoded[2]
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
        def completion(self, model, answer="5"):
            reply = super().completion(model, answer)
            reply["choices"][0]["message"]["content"] = canonical(
                {
                    "final": answer,
                    "reasoning": reasoning,
                }
            )
            return reply

        jobs = {}

        def post(self, url, **kwargs):
            if url != BATCHES:
                return super().post(url, **kwargs)
            requests = json.loads(kwargs["data"])["requests"]
            with self.lock:
                identifier = f"batch-load-{len(self.jobs)}"
                self.jobs[identifier] = requests
            return response(
                202,
                {
                    **self.metadata(),
                    "id": identifier,
                    "request_counts": {"total": len(requests)},
                },
            )

        def get(self, url, **kwargs):
            ids = self.jobs[url.split("/")[-2]]
            start = int(kwargs["params"].get("cursor", "0"))
            stop = min(start + 500, len(ids))
            data = [
                {
                    "custom_id": entry["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": self.completion(self.metadata()["model"]),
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
    install(monkeypatch, LoadProvider(config))
    result = campaign.run(state, "unused", 0, None)
    elapsed = result["elapsed_seconds"]
    assert result["within_deadline"]
    assert all(v["verified_tokens"] == per_dataset for v in result["datasets"].values())
    for name in config["recipes"]:
        assert (
            checked_dataset(state / "datasets" / name)["supervised_tokens"]
            == per_dataset
        )
    verify_seconds = result["snapshot_at"] - result["started_at"]
    freeze_seconds = result["finalization"]["finished_at"] - result["snapshot_at"]
    metrics = {
        "rows_per_dataset": rows,
        "datasets": len(config["recipes"]),
        "finalize_workers": spec["finalize_workers"],
        "finalized_dataset_tokens_per_second": per_dataset
        * len(config["recipes"])
        / freeze_seconds,
        "live_concurrency": workers,
        "batch_concurrency": batch_workers,
        "batch_chunk_rows": chunk_rows,
        "verified_tokens_per_dataset": per_dataset,
        "collection_and_verification_seconds": verify_seconds,
        "finalization_seconds": freeze_seconds,
        "end_to_end_seconds": elapsed,
        "teacher_verified_tokens_per_second": 2 * per_dataset / verify_seconds,
        "per_dataset_verified_tokens_per_second": per_dataset / verify_seconds,
        "meets_cohort_collection_rate": 2 * per_dataset / verify_seconds >= 6e9 / 6300,
        "meets_per_dataset_collection_rate": per_dataset / verify_seconds >= 1e9 / 6300,
    }
    metrics["required_full_cohort_finalization_tokens_per_second"] = 12e9 / 900
    metrics["meets_cohort_finalization_rate"] = (
        metrics["finalized_dataset_tokens_per_second"]
        >= metrics["required_full_cohort_finalization_tokens_per_second"]
    )
    print(json.dumps(metrics, sort_keys=True))
    if os.getenv("CAMPAIGN_REQUIRE_RATE"):
        assert all(
            metrics[key]
            for key in (
                "meets_cohort_collection_rate",
                "meets_per_dataset_collection_rate",
                "meets_cohort_finalization_rate",
            )
        ), metrics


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


def test_large_page_can_use_bounded_inline_results(tmp_path, monkeypatch):
    config, recipe, _, path, state = setup_campaign(tmp_path, monkeypatch)
    provider = Provider(config)
    original_get = provider.get

    def get(url, **kwargs):
        if url.endswith("/results"):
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
    assert campaign.run(state, "unused", 0, None)["within_deadline"]
