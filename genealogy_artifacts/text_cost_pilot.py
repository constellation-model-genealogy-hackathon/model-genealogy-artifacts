"""Prepare, dispatch, and score a bounded OpenRouter text-cost pilot."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import requests
from jinja2 import TemplateError

from .campaign_transport import BATCHES
from .math_scoring import final_box, grade_math, integer_grade, parse_math_reference
from .prompts import normalized
from .recipe import canonical, checksum, identity, read_json, read_recipe
from .responses import parse_chat_response, provider_reasoning, training_reasoning
from .text_pilot_sources import CHOICES, MULTIPART, SOURCES
from .tokenization import IGNORE, assistant_suffix, conversation, load_recipe_tokenizer

API = "https://openrouter.ai/api/v1"
LIVE = API + "/chat/completions"
TARGET_CONTEXT = 65_536
CONTEXTS = (4096, 8192, 16384, 32768, TARGET_CONTEXT)
ROUTES = {
    "large": ("mistralai/mistral-large-4-0", "mistral/zdr"),
    "beam": ("reflection/beam-1.0-501b-a23b", "nebius/fp4"),
    "muse": ("meta/muse-spark-open", "modal"),
    "medium": ("mistralai/mistral-medium-3-5:batch", "mistral"),
    "maverick": ("meta-llama/llama-4-maverick", "parasail/fp8"),
    "inkling": ("thinkingmachines/inkling-2-small", "primeintellect/fp4"),
}
FINAL_CUE = re.compile(
    r"(?:^\s*####|\b(?:final\s+)?answer\s*(?:\*\*)?\s*(?:is\b|:))", re.I
)
BARE_NUMBER = re.compile(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?%?")


def jsonl(path):
    with Path(path).open() as input_file:
        for line in input_file:
            yield json.loads(line)


def new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(canonical(value) + "\n")


def tokenizer_for(repo):
    config, _ = read_recipe(repo / "configs" / "cohort-v1.yaml")
    return load_recipe_tokenizer(config, repo / "data" / "tokenizer")


def family_fingerprints(repo, previous):
    blocked = set()
    checked = []
    for base in ("manifests", "manifests-final-1519de0"):
        root = repo / "data" / base
        manifests = [root / "evaluation" / "prompts.jsonl"]
        manifests.extend(sorted(root.glob("held-*/prompts.jsonl")))
        for path in manifests:
            rows = list(jsonl(path))
            blocked.update(identity(normalized(row["question"])) for row in rows)
            checked.append(
                {"file": str(path.relative_to(repo)), "sha256": checksum(path)}
            )
    for path in previous:
        prior = read_json(path)
        for case in prior["cases"]:
            blocked.add(identity(normalized(case["question"])))
        checked.append({"file": path.name, "sha256": checksum(path)})
    return blocked, checked


def sample_source(kind, path, tokenizer, blocked, excluded):
    data = []
    for row in jsonl(path):
        if (row["dataset"], row["revision"]) != SOURCES[kind]:
            raise ValueError(f"Unpinned source row in {path}")
        messages = row["messages"]
        if any(
            identity(normalized(m["content"])) in blocked
            for m in messages
            if m["role"] == "user"
        ):
            continue
        if kind == "math":
            answer = row["reference"]
            if len(answer) > 240:
                continue
            question = messages[-1]["content"]
            if (
                len(MULTIPART.findall(question)) > 1
                or len(CHOICES.findall(question)) > 1
                or re.search(r"\b(?:prove|disprove|counterexample)\b", question, re.I)
            ):
                continue
            if integer_grade(answer, answer) is None and not parse_math_reference(
                answer
            ):
                continue
        try:
            prompt_tokens = len(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )
        except (TemplateError, ValueError):
            continue
        data.append({**row, "student_prompt_tokens": prompt_tokens})
    data.sort(key=lambda r: (r["student_prompt_tokens"], r["family"]))
    if len(data) < 24:
        raise ValueError(f"{kind}: only {len(data)} eligible candidate families")
    selected = []
    for i in range(4):
        stratum = data[len(data) * i // 4 : len(data) * (i + 1) // 4]
        ranked = sorted(
            (row for row in stratum if row["family"] not in excluded),
            key=lambda row: identity(["text-cost-v1", kind, row["family"]]),
        )
        if len(ranked) < 6:
            raise ValueError(
                f"{kind}: stratum {i + 1} has fewer than six screened families"
            )
        selected.extend({**row, "stratum": i + 1} for row in ranked[:6])
    return selected, len(data)


def select(args):
    tok, hashes = tokenizer_for(args.repo)
    blocked, checks = family_fingerprints(args.repo, args.exclude_prior)
    excluded = set(args.exclude_family)
    sources = {}
    for kind in SOURCES:
        path = args.directory / f"{kind}-candidates.jsonl"
        rows, eligible = sample_source(kind, path, tok, blocked, excluded)
        sources[kind] = {
            "rows": rows,
            "eligible_candidates": eligible,
            "input_sha256": checksum(path),
        }
    new_json(
        args.out,
        {
            "sources": sources,
            "excluded_fingerprints": len(blocked),
            "excluded_files": checks,
            "additional_excluded_families": sorted(excluded),
            "tokenizer_hashes": hashes,
        },
    )


def catalog_route(key):
    catalog_model, tag = ROUTES[key]
    with requests.get(f"{API}/models/{catalog_model}/endpoints", timeout=15) as reply:
        reply.raise_for_status()
        endpoints = reply.json()["data"]["endpoints"]
    endpoint = next(
        (x for x in endpoints if x["tag"] == tag and x["status"] == 0), None
    )
    if endpoint is None:
        raise ValueError(f"{key}: pinned endpoint is unavailable")
    scheduled_batch = catalog_model.endswith(":batch")
    params = endpoint["supported_parameters"]
    rates = endpoint["pricing"]
    if Decimal(rates.get("request", "0")):
        raise ValueError(f"{key}: unexpected per-request fee")
    return {
        "model": catalog_model.removesuffix(":batch"),
        "catalog_model": catalog_model,
        "provider": tag,
        "provider_name": endpoint["provider_name"],
        "transport": "batch" if scheduled_batch else "live",
        "endpoint": BATCHES if scheduled_batch else LIVE,
        "metadata_model": "mistralai/mistral-medium-3.5-20260430"
        if scheduled_batch
        else None,
        "max_completion_tokens": endpoint["max_completion_tokens"],
        "context_length": endpoint["context_length"],
        "max_prompt_tokens": endpoint.get("max_prompt_tokens"),
        "structured_outputs": "structured_outputs" in params,
        "reasoning": "reasoning" in params,
        "input_price": rates["prompt"],
        "output_price": rates["completion"],
    }


def catalog():
    with ThreadPoolExecutor(max_workers=len(ROUTES)) as pool:
        return dict(zip(ROUTES, pool.map(catalog_route, ROUTES), strict=True))


def input_bound(params):
    return len(canonical(params).encode("utf-8")) + 512


def make_case(row, teacher, route, pool, *, canary):
    kind = row["kind"]
    messages = [dict(message) for message in row["messages"]]
    params = {"messages": messages, "temperature": 0}
    if route["reasoning"]:
        params["reasoning"] = {"effort": "low"}
    completion_limit = route["max_completion_tokens"]
    # Count the longest possible max_tokens field in the wire bound.
    parameters = {**params, "max_tokens": completion_limit}
    prompt_bound = input_bound(parameters)
    if route["max_prompt_tokens"] and prompt_bound > route["max_prompt_tokens"]:
        raise ValueError(f"{teacher}: prompt exceeds its reported limit")
    parameters["max_tokens"] = min(
        completion_limit,
        route["context_length"] - prompt_bound,
    )
    if parameters["max_tokens"] <= 0:
        raise ValueError(f"{teacher}: insufficient route context")
    cost = prompt_bound * Decimal(route["input_price"]) + parameters[
        "max_tokens"
    ] * Decimal(route["output_price"])
    return {
        **row,
        "id": identity([teacher, route, row["family"], parameters]),
        "teacher": teacher,
        "pool": f"{teacher}/{kind}",
        "target_tokens": pool["estimated_accepted_tokens"],
        "canary": canary,
        "input_bound": prompt_bound,
        "upper_usd": str(cost),
        "parameters": parameters,
    }


def make_manifest(selection, workbook, routes, *, max_usd=None):
    if max_usd is not None and (not max_usd.is_finite() or max_usd <= 0):
        raise ValueError("Pilot spending limit must be finite and positive")
    cases = []
    pairs = [row for row in workbook["pairs"] if row["domain"] != "agentic"]
    if len(pairs) != 11:
        raise ValueError("Expected the eleven approved text pools")
    for pair in pairs:
        kind, teacher = pair["domain"], pair["teacher"]
        rows = selection["sources"][kind]["rows"]
        if Counter(row["stratum"] for row in rows) != {1: 6, 2: 6, 3: 6, 4: 6}:
            raise ValueError(f"{kind}: expected six rows per stratum")
        if len({row["family"] for row in rows}) != 24:
            raise ValueError(f"{kind}: duplicate sample families")
        for i, row in enumerate(rows):
            # Include a short and a long case in the technical gate.
            cases.append(
                make_case(
                    row,
                    teacher,
                    routes[teacher],
                    pair,
                    canary=i in (0, 18),
                )
            )
    price = sum(Decimal(case["upper_usd"]) for case in cases)
    if max_usd is not None and price > max_usd:
        raise ValueError(f"Pilot quote ${price} exceeds the ${max_usd} spending limit")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Pilot request IDs must be unique")
    return {
        "version": 1,
        "profile": "text-cost-v1",
        "max_usd": str(price if max_usd is None else max_usd),
        "completion_policy": "provider_max",
        "quote_usd": str(price),
        "routes": routes,
        "cases": cases,
        "student_context": TARGET_CONTEXT,
        "tokenizer_hashes": selection["tokenizer_hashes"],
        "checked_manifests": selection["excluded_files"],
        "excluded_fingerprints": selection["excluded_fingerprints"],
        "workbook_sha256": workbook["sheet_sha256"],
    }


def build(args):
    result = make_manifest(
        read_json(args.selection),
        read_json(args.workbook),
        catalog(),
        max_usd=args.max_usd,
    )
    result["selection_sha256"] = checksum(args.selection)
    new_json(args.out, result)
    print(
        canonical(
            {
                "sha256": checksum(args.out),
                "cases": len(result["cases"]),
                "quote_usd": result["quote_usd"],
            }
        )
    )


def render(case, tokenizer, final, reasoning):
    prompt = case["messages"]
    if reasoning is not None:
        # The Apertus template requires a consistent assistant content format.
        prompt = [
            {
                **msg,
                "content": {"blocks": [{"type": "response", "text": msg["content"]}]},
            }
            if msg["role"] == "assistant"
            else msg
            for msg in prompt
        ]
    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    assistant = conversation("", final, reasoning)[-1]
    full = tokenizer.apply_chat_template(
        [*prompt, assistant], tokenize=True, return_dict=False
    )
    ids, labels = assistant_suffix(prefix, full)
    return len(ids), sum(label != IGNORE for label in labels)


def legacy_json(case):
    return case["parameters"].get("response_format", {}).get("type") == "json_schema"


def freeform_math_final(content):
    # Restrict unboxed grading to the conclusion, so reference numbers in the
    # derivation cannot earn a pass.
    lines = content.strip().splitlines()
    if not lines:
        return None
    if lines[-1].strip() == r"\]" and len(lines) > 1:
        return lines[-2].strip()
    line = lines[-1].strip().rstrip(".").strip("*`").strip()
    cue = FINAL_CUE.search(line)
    if cue:
        conclusion = line[cue.end() :].strip(" *`")
        return final_box(conclusion) or conclusion
    if boxed := final_box(content):
        return boxed
    if BARE_NUMBER.fullmatch(line) or (
        line.startswith(("$", r"\(", r"\[", r"\frac"))
        and (line.endswith(("$", r"\)", r"\]")) or line.startswith(r"\frac"))
    ):
        return line
    return None


def math_expression(value):
    value = value.strip().rstrip(".").strip(" *`")
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(left) and value.endswith(right):
            return value[len(left) : -len(right)].strip()
    return value


def grade(case, receipt, route, tokenizer, *, math_audited=False):
    if receipt.get("status"):
        return {"status": receipt["status"]}
    raw = receipt.get("body")
    if not isinstance(raw, dict):
        return {"status": "invalid_response"}
    if raw.get("error"):
        return {"status": "provider_error"}
    if (
        raw.get("model") != route["model"]
        or raw.get("provider") != route["provider_name"]
    ):
        return {"status": "provenance_mismatch"}
    try:
        choice = raw["choices"][0]
        finish = choice.get("finish_reason")
        if finish == "length":
            return {"status": "truncated"}
        if finish != "stop":
            return {"status": "unexpected_finish"}
        msg = choice["message"]
        native = provider_reasoning(msg)
        if not legacy_json(case):
            final, reasoning = msg.get("content"), native
        else:
            parsed = parse_chat_response(
                {**route, "parameters": case["parameters"]},
                {"request_id": case["id"], "response_format": "reasoning_and_final"},
                raw,
                transport=route["transport"],
            )
            body = json.loads(msg["content"])
            if parsed["status"] != "complete" or set(body) != {"reasoning", "final"}:
                return {"status": "schema_drop"}
            final = parsed["final"]
            reasoning = training_reasoning(
                {"response_format": "reasoning_and_final"}, parsed
            )
            if not reasoning or not reasoning.strip():
                return {"status": "schema_drop"}
        if (
            not isinstance(final, str)
            or not final.strip()
            or any("<|" in s for s in (final, reasoning or ""))
        ):
            return {"status": "schema_drop"}
    except (TypeError, AttributeError, IndexError, KeyError, ValueError):
        return {"status": "schema_drop"}
    if case["kind"] == "math" and not math_audited:
        answer = (
            (final_box(final) or final)
            if legacy_json(case)
            else freeform_math_final(final)
        )
        if answer is None:
            return {"status": "ungradable"}
        guess = math_expression(answer)
        try:
            same = integer_grade(guess, case["reference"])
            if same is None:
                same, _ = grade_math(guess, case["reference"], case["id"])
        except ValueError:
            return {"status": "ungradable"}
        if not same:
            return {"status": "verifier_rejection"}
    try:
        sequence, supervised = render(case, tokenizer, final, reasoning)
    except (TemplateError, TypeError, ValueError):
        return {"status": "template_failure"}
    return {
        "status": "over_context"
        if sequence > TARGET_CONTEXT
        else ("math_verified" if case["kind"] == "math" else "format_usable"),
        "sequence_tokens": sequence,
        "supervised_tokens": supervised,
        "native_reasoning_returned": bool(native),
    }


def main():
    from .text_pilot_report import agentic_cost, report
    from .text_pilot_runtime import run

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    selector = commands.add_parser("select")
    selector.add_argument("--repo", required=True, type=Path)
    selector.add_argument("--directory", required=True, type=Path)
    selector.add_argument("--exclude-prior", action="append", type=Path, default=[])
    selector.add_argument("--exclude-family", action="append", default=[])
    selector.add_argument("--out", required=True, type=Path)
    selector.set_defaults(action=select)
    builder = commands.add_parser("build")
    builder.add_argument("--selection", required=True, type=Path)
    builder.add_argument("--workbook", required=True, type=Path)
    builder.add_argument("--out", required=True, type=Path)
    builder.add_argument(
        "--max-usd", type=Decimal, help="Reject quotes above this amount"
    )
    builder.set_defaults(action=build)
    runner = commands.add_parser("run")
    runner.add_argument("--repo", required=True, type=Path)
    runner.add_argument("--manifest", required=True, type=Path)
    runner.add_argument("--env-file", required=True, type=Path)
    runner.add_argument("--approved-sha256", required=True)
    runner.add_argument("--canaries-only", action="store_true")
    runner.add_argument("--batch-wait-seconds", type=int, default=86_400)
    runner.set_defaults(action=run)
    reporter = commands.add_parser("report")
    reporter.add_argument("--repo", required=True, type=Path)
    reporter.add_argument("--manifest", required=True, type=Path)
    reporter.add_argument("--workbook", required=True, type=Path)
    reporter.add_argument("--audit", type=Path)
    reporter.add_argument("--math-audit", type=Path)
    reporter.add_argument("--agentic", type=Path)
    reporter.add_argument("--agentic-ledger", type=Path)
    reporter.add_argument("--out", required=True, type=Path)
    reporter.set_defaults(action=report)
    agentic = commands.add_parser("agentic-cost")
    agentic.add_argument("--ledger", required=True, type=Path)
    agentic.add_argument("--frozen", required=True, type=Path)
    agentic.add_argument("--out", required=True, type=Path)
    agentic.set_defaults(action=agentic_cost)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
