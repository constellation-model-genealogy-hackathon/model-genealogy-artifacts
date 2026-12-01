from collections import Counter
from contextlib import closing
from decimal import Decimal
from types import SimpleNamespace

import pytest

from genealogy_artifacts import text_pilot_runtime as runtime
from genealogy_artifacts.text_cost_pilot import (
    BATCHES,
    LIVE,
    ROUTES,
    grade,
    make_manifest,
    render,
)
from genealogy_artifacts.text_pilot_report import (
    archive_rows,
    context_yield,
    receipt_cost,
)


def route(teacher):
    batch = teacher == "medium"
    model, provider = ROUTES[teacher]
    return {
        "model": model.removesuffix(":batch"),
        "provider": provider,
        "provider_name": "Mistral" if batch else teacher,
        "transport": "batch" if batch else "live",
        "endpoint": BATCHES if batch else LIVE,
        "metadata_model": "mistralai/mistral-medium-3.5-20260430" if batch else None,
        "max_completion_tokens": 32_768 if teacher == "maverick" else 131_072,
        "max_prompt_tokens": 100_000,
        "context_length": 200_000,
        "structured_outputs": True,
        "reasoning": teacher != "maverick",
        "input_price": "0.000001",
        "output_price": "0.000001",
    }


def test_manifest_pins_matched_rows_native_output_and_route_caps():
    domains = {
        "math": ["beam", "large"],
        "reasoning": ["beam", "large", "muse", "medium", "maverick"],
        "if": ["large", "inkling", "medium", "maverick"],
    }
    selection = {
        "tokenizer_hashes": {},
        "excluded_files": [],
        "excluded_fingerprints": 0,
        "sources": {
            domain: {
                "rows": [
                    {
                        "kind": domain,
                        "family": f"{domain}-{idx}",
                        "messages": [{"role": "user", "content": "question"}],
                        "reference": "private reference",
                        "stratum": idx // 6 + 1,
                    }
                    for idx in range(24)
                ]
            }
            for domain in domains
        },
    }
    workbook = {
        "sheet_sha256": "sheet",
        "pairs": [
            {"teacher": teacher, "domain": domain, "estimated_accepted_tokens": 10_000}
            for domain, teachers in domains.items()
            for teacher in teachers
        ],
    }
    info = make_manifest(selection, workbook, {kind: route(kind) for kind in ROUTES})
    assert len(info["cases"]) == 264
    assert sum(case["canary"] for case in info["cases"]) == 22
    assert Decimal(info["quote_usd"]) < 45
    for domain, teachers in domains.items():
        assert set(
            Counter(c["family"] for c in info["cases"] if c["kind"] == domain).values()
        ) == {len(teachers)}
    for case in info["cases"]:
        params = case["parameters"]
        assert "private reference" not in str(params)
        if case["teacher"] == "maverick":
            assert params["max_tokens"] == 32_768 and "reasoning" not in params
        assert "response_format" not in params
        assert params["messages"] == case["messages"]

    routes = {kind: route(kind) for kind in ROUTES}
    routes["medium"]["context_length"] = 100_000
    with pytest.raises(ValueError, match="exceeds.*spending limit"):
        make_manifest(selection, workbook, routes, max_usd=Decimal("1"))
    maxed = make_manifest(selection, workbook, routes)
    assert maxed["completion_policy"] == "provider_max"
    assert maxed["quote_usd"] == maxed["max_usd"]
    assert maxed["student_context"] == info["student_context"]
    for case in maxed["cases"]:
        configured = routes[case["teacher"]]
        assert case["parameters"]["max_tokens"] == min(
            configured["max_completion_tokens"],
            configured["context_length"] - case["input_bound"],
        )


def test_multiturn_target_preserves_reasoning_and_masks_history():
    class StrictTokenizer:
        def apply_chat_template(
            self, messages, *, add_generation_prompt=False, **kwargs
        ):
            assistant = [
                m["content"]["blocks"] for m in messages if m["role"] == "assistant"
            ]
            assert assistant[0] == [{"type": "response", "text": "historical answer"}]
            if add_generation_prompt:
                return [1, 2, 3, 4]
            assert assistant[1] == [
                {"type": "thoughts", "text": "native reasoning"},
                {"type": "response", "text": "new answer"},
            ]
            return [1, 2, 3, 4, 5, 6]

    case = {
        "messages": [
            {"role": "user", "content": "first prompt"},
            {"role": "assistant", "content": "historical answer"},
            {"role": "user", "content": "new prompt"},
        ]
    }
    assert render(case, StrictTokenizer(), "new answer", "native reasoning") == (6, 2)
    assert case["messages"][1]["content"] == "historical answer"


def test_nested_final_is_dropped_and_billed():
    endpoint = route("medium")
    case = {
        "id": "id",
        "kind": "reasoning",
        "parameters": {"response_format": {"type": "json_schema"}},
    }
    receipt = {
        "body": {
            "model": endpoint["model"],
            "provider": endpoint["provider_name"],
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"reasoning":"work","final":{"answer":"nested"}}'
                    },
                }
            ],
            "usage": {"cost": 0.004},
        }
    }
    assert grade(case, receipt, endpoint, None) == {"status": "schema_drop"}
    assert receipt_cost(receipt, endpoint) == (Decimal("0.004"), "reported")
    assert context_yield(
        [
            {"status": "schema_drop"},
            {"status": "format_usable", "sequence_tokens": 12, "supervised_tokens": 4},
        ],
        12,
    ) == {"rows": 1, "tokens": 4}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("We first get 35. **Final answer:** $42$.", "math_verified"),
        (r"We first get \boxed{42}. The answer is 43.", "verifier_rejection"),
        ("We tried 42 but more work is required.", "ungradable"),
    ],
)
def test_native_math_grades_the_conclusion_and_preserves_visible_text(
    monkeypatch, answer, expected
):
    from genealogy_artifacts import text_cost_pilot as pilot

    endpoint = route("beam")
    case = {"id": "example", "kind": "math", "parameters": {}, "reference": "42"}
    receipt = {
        "body": {
            "model": endpoint["model"],
            "provider": endpoint["provider_name"],
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": answer,
                        "reasoning": "Native teacher analysis.",
                    },
                }
            ],
        }
    }

    def render(case, tokenizer, final, reasoning):
        assert final == answer
        assert reasoning == "Native teacher analysis."
        return 12, 6

    monkeypatch.setattr(pilot, "render", render)
    assert grade(case, receipt, endpoint, None)["status"] == expected


def test_archive_keeps_raw_rejections_and_explicit_verdicts():
    ids = ["math", "wrong", "sample", "unreviewed", "failed_call"]
    manifest = {"cases": [{"id": rid, "kind": "math", "messages": []} for rid in ids]}
    raw = {"choices": [{"message": {"content": "An answer.", "reasoning": "Work."}}]}
    receipts = {rid: {"body": raw} for rid in ids}
    receipts["failed_call"] = {"status": "route_failure", "http": 429}
    states = [
        "math_verified",
        "verifier_rejection",
        "format_usable",
        "format_usable",
        "route_failure",
    ]
    grouped = {
        "pool": [{"id": rid, "status": state} for rid, state in zip(ids, states)]
    }
    archive = list(archive_rows(manifest, receipts, grouped, {"sample": "pass"}))
    assert [record["accepted"] for record in archive] == [
        True,
        False,
        False,
        False,
        False,
    ]
    assert archive[1]["content"] == "An answer."
    assert archive[1]["native_reasoning"] == "Work."
    assert archive[1]["receipt"]["body"] == raw
    assert archive[-1]["receipt"]["http"] == 429


def test_rate_limit_claim_is_recoverable_only_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        runtime,
        "send_live",
        lambda c, r, k: (
            calls.append(c["id"])
            or {"status": "route_failure", "http": 429, "retry_after": 1}
        ),
    )
    muse = {"id": "muse", "teacher": "muse", "canary": True}
    ambiguous = {"id": "unknown", "teacher": "muse", "canary": True}
    with closing(runtime.Ledger(tmp_path, "manifest")) as ledger:
        assert ledger.claim("muse")
        ledger.save("muse", {"status": "route_failure", "http": 429})
        assert ledger.claim("unknown")
        for _ in range(2):
            runtime.run_live(
                ledger, [muse, ambiguous], {"muse": route("muse")}, "unused"
            )
        assert calls == ["muse"]
        assert ledger.receipts()["muse"]["rate_limit_retries"] == 1
        assert ledger.receipts()["unknown"]["status"] == "ambiguous"


def test_manifest_hash_is_checked_before_catalog(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    monkeypatch.setattr(
        runtime, "catalog", lambda: pytest.fail("unexpected catalog request")
    )
    with pytest.raises(ValueError, match="user-approved"):
        runtime.run(SimpleNamespace(manifest=path, approved_sha256="wrong"))
