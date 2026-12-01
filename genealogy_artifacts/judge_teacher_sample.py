"""Quote fresh teacher sampling for judge calibration and a matched shadow shard."""

from collections import Counter
from decimal import Decimal
from pathlib import Path

from jinja2 import TemplateError

from .judge_policy import CHOICES
from .prompts import normalized
from .recipe import canonical, checksum, identity, new_directory, read_json
from .text_cost_pilot import (
    ROUTES,
    TARGET_CONTEXT,
    catalog_route,
    family_fingerprints,
    jsonl,
    make_case,
    new_json,
    tokenizer_for,
)
from .text_pilot_sources import SOURCES

PROFILE = "judge-calibration-teacher-v1"


def source_rows(paths, tokenizer, blocked):
    seen, groups = set(), {kind: [] for kind in CHOICES}
    for path in paths:
        for row in jsonl(path):
            key, kind = row["family"], row["kind"]
            messages = row["messages"]
            user = [msg["content"] for msg in messages if msg["role"] == "user"]
            family = identity(normalized(user[0]))
            if family != key or (row["dataset"], row["revision"]) != SOURCES[kind]:
                raise ValueError("Unexpected source revision or family")
            if key in seen or any(
                identity(normalized(text)) in blocked for text in user
            ):
                continue
            try:
                size = len(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=False,
                    )
                )
            except (TemplateError, ValueError):
                continue
            if size >= TARGET_CONTEXT:
                continue
            seen.add(key)
            groups[kind].append({**row, "student_prompt_tokens": size})
    return groups


def sample_rows(rows, count, seed):
    ys = sorted(rows, key=lambda r: (r["student_prompt_tokens"], r["family"]))
    groups = [
        sorted(
            ys[i * len(ys) // 4 : (i + 1) * len(ys) // 4],
            key=lambda row: identity([seed, row["family"]]),
        )
        for i in range(4)
    ]
    chosen = []
    while len(chosen) < min(count, len(ys)):
        for i, group in enumerate(groups, 1):
            if group:
                chosen.append({**group.pop(), "stratum": i})
            if len(chosen) == count:
                break
    return chosen


def validate_batch_routes(routes):
    if any(
        route["transport"] == "batch"
        and (
            teacher != "medium"
            or route["catalog_model"] != ROUTES["medium"][0]
            or route["metadata_model"] != "mistralai/mistral-medium-3.5-20260430"
        )
        for teacher, route in routes.items()
    ):
        raise ValueError(
            "Text pilot Batch supports the pinned Mistral Medium model only"
        )


def teacher_manifest(
    rows, prior, routes, hashes, *, targets, matched, checks, completion_limit=None
):
    pairs = {}
    for case in prior["cases"]:
        pairs[case["kind"], case["teacher"]] = case["target_tokens"]
    cases, counts = [], {}
    for kind in CHOICES:
        teachers = sorted(teacher for domain, teacher in pairs if domain == kind)
        parts = sample_rows(rows[kind], targets[kind], (PROFILE, kind, matched))
        counts[kind] = {
            "available": len(rows[kind]),
            "requested": targets[kind],
            "quoted_families": len(parts),
            "teachers": teachers,
        }
        if len(parts) < len(teachers):
            raise ValueError(f"{kind}: insufficient fresh families for all teachers")
        offsets = Counter()
        for row in parts:
            stratum = row["stratum"]
            assigned = (
                teachers
                if matched
                else (teachers[(offsets[stratum] + stratum - 1) % len(teachers)],)
            )
            offsets[stratum] += 1
            for teacher in assigned:
                cases.append(
                    make_case(
                        row,
                        teacher,
                        routes[teacher],
                        {"estimated_accepted_tokens": pairs[kind, teacher]},
                        canary=False,
                        max_completion_tokens=completion_limit,
                    )
                )
    pools = {}
    for case in cases:
        pools.setdefault(case["pool"], []).append(case)
    for group in pools.values():
        ordered = sorted(group, key=lambda row: row["student_prompt_tokens"])
        ordered[0]["canary"] = True
        ordered[-1]["canary"] = True
    quote = sum(Decimal(row["upper_usd"]) for row in cases)
    return {
        "version": 1,
        "profile": PROFILE,
        "completion_policy": "provider_max",
        "completion_limit": completion_limit,
        "quote_usd": str(quote),
        "max_usd": str(quote),
        "cases": cases,
        "routes": routes,
        "tokenizer_hashes": hashes,
        "student_context": TARGET_CONTEXT,
        "workbook_sha256": prior["workbook_sha256"],
        "checked_manifests": checks,
        "sampling": counts,
        "matched": matched,
    }


def quote_teachers(args):
    prior = read_json(args.prior)
    tokenizer, hashes = tokenizer_for(args.repo)
    blocked, checks = family_fingerprints(
        args.repo, [args.prior, *args.exclude_manifest]
    )
    for path in args.exclude_split:
        blocked.update(row["family"] for row in jsonl(path))
        checks.append({"file": path.name, "sha256": checksum(path)})
    rows = source_rows(args.source, tokenizer, blocked)
    targets = dict.fromkeys(CHOICES, args.open_ended)
    targets["math"] = args.math
    if min(targets.values()) <= 0:
        raise ValueError("Teacher sampling targets must be positive")
    if args.completion_limit is not None and args.completion_limit <= 0:
        raise ValueError("Set a positive completion limit")
    if not args.credit_fee_rate.is_finite() or args.credit_fee_rate < 0:
        raise ValueError("Invalid credit fee rate")
    if args.max_usd is not None and (not args.max_usd.is_finite() or args.max_usd <= 0):
        raise ValueError("Invalid teacher quote cap")
    if args.matched:
        targets = dict.fromkeys(CHOICES, args.matched)
    replacements = {}
    for name, model, tag in args.route:
        if name in replacements or name not in ROUTES or not model or not tag:
            raise ValueError("Each route override must name a pilot teacher once")
        replacements[name] = (model, tag)
    if args.catalog and replacements:
        raise ValueError("Choose a catalog snapshot or fresh route overrides")
    routes = (
        read_json(args.catalog)
        if args.catalog
        else {name: catalog_route(name, replacements.get(name)) for name in ROUTES}
    )
    validate_batch_routes(routes)
    result = teacher_manifest(
        rows,
        prior,
        routes,
        hashes,
        targets=targets,
        matched=bool(args.matched),
        checks=checks,
        completion_limit=args.completion_limit,
    )
    total = Decimal(result["quote_usd"])
    credit_fee = total * args.credit_fee_rate
    if args.max_usd is not None and total + credit_fee > args.max_usd:
        raise ValueError(
            f"Teacher quote ${total + credit_fee:.4f} exceeds specified cap"
        )
    with new_directory(args.out) as staging:
        new_json(staging / "manifest.json", result)
    print(
        canonical(
            {
                "manifest_sha256": checksum(args.out / "manifest.json"),
                "teacher_requests": dict(
                    Counter(row["kind"] for row in result["cases"])
                ),
                "sampling": result["sampling"],
                "route_alternates": {
                    name: [route["catalog_model"], route["provider"]]
                    for name, route in routes.items()
                    if (route["catalog_model"], route["provider"]) != ROUTES[name]
                },
                "teacher_inference_upper_usd": str(total),
                "openrouter_credit_fee_upper_usd": str(credit_fee),
                "teacher_with_credit_fee_upper_usd": str(total + credit_fee),
            }
        )
    )


def add_command(commands):
    cmd = commands.add_parser("teacher-quote")
    for field in ("repo", "prior", "out"):
        cmd.add_argument(f"--{field}", type=Path, required=True)
    cmd.add_argument("--source", type=Path, action="append", required=True)
    cmd.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    cmd.add_argument("--exclude-split", type=Path, action="append", default=[])
    cmd.add_argument("--catalog", type=Path)
    cmd.add_argument(
        "--route",
        action="append",
        nargs=3,
        default=[],
        metavar=("TEACHER", "MODEL", "PROVIDER_TAG"),
    )
    cmd.add_argument("--max-usd", type=Decimal)
    cmd.add_argument("--completion-limit", type=int)
    cmd.add_argument("--math", type=int, default=1650)
    cmd.add_argument("--open-ended", type=int, default=660)
    cmd.add_argument("--matched", type=int, default=0)
    cmd.add_argument("--credit-fee-rate", type=Decimal, default=Decimal(".055"))
    cmd.set_defaults(action=quote_teachers)
