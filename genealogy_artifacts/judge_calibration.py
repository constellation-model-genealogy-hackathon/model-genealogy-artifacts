"""Build and score disjoint calibration sets for the distillation judges."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .judge_policy import (
    AUTOMATED,
    CHOICES,
    CONTRACT,
    MIN_CONFIDENCE,
    MIN_PROBABILITY,
    exact_lower,
    qualifies,
)
from .recipe import (
    canonical,
    checksum,
    identity,
    new_directory,
    read_json,
    require_approval,
)
from .text_cost_pilot import family_fingerprints, grade, jsonl, tokenizer_for
from .text_pilot_judges import candidate

TARGETS = {"development": 200, "qualification": 400}
LENGTH_BOUNDS = (512, 2048, 8192)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def ledger_archive(path, manifest_path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (digest,) = db.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()
        require_approval(digest, checksum(manifest_path))
        for rid, raw in db.execute(
            "SELECT id,receipt FROM requests WHERE receipt IS NOT NULL"
        ):
            yield {"id": rid, "receipt": json.loads(raw)}


def inventory(repo, archives, historical_ids, *, fresh=(), matched=False):
    tokenizer, hashes = tokenizer_for(repo)
    records = {}
    historical = {manifest_path for manifest_path, _ in archives}
    seen_historical_families = set()
    for manifest_path, archive_path in [*archives, *fresh]:
        manifest = read_json(manifest_path)
        if manifest["tokenizer_hashes"] != hashes:
            raise ValueError("Archive tokenizer differs from the calibration tokenizer")
        cases = {case["id"]: case for case in manifest["cases"]}
        if manifest_path in historical:
            seen_historical_families.update(case["family"] for case in cases.values())
        elif (
            manifest["profile"] != "judge-calibration-teacher-v1"
            or manifest["matched"] != matched
        ):
            raise ValueError("Unexpected fresh teacher sampling profile")
        receipts = (
            ledger_archive(archive_path, manifest_path)
            if archive_path.suffix == ".sqlite3"
            else jsonl(archive_path)
        )
        for row in receipts:
            rid = row["id"]
            if rid not in cases:
                continue  # Combined reports can contain agentic replies.
            case = cases[rid]
            if manifest_path in historical and rid not in historical_ids:
                continue
            if (
                manifest_path not in historical
                and case["family"] in seen_historical_families
            ):
                raise ValueError("Fresh teacher request shares a historical family")
            result = grade(
                case, row["receipt"], manifest["routes"][case["teacher"]], tokenizer
            )
            prepared = candidate(case, row["receipt"], result)
            if not prepared:
                continue
            kind, response_hash, revision, evidence = prepared
            fingerprint = identity([kind, response_hash, revision, evidence])
            length = len(
                tokenizer.encode(evidence["visible_reply"], add_special_tokens=False)
            )
            record = {
                "id": fingerprint,
                "teacher_request": rid,
                "family": case["family"],
                "kind": kind,
                "teacher": case["teacher"],
                "revision": revision,
                "response_hash": response_hash,
                "evidence": evidence,
                "length_tokens": length,
                "length_stratum": sum(length > boundary for boundary in LENGTH_BOUNDS)
                + 1,
                "history": manifest_path in historical,
                "precheck": result["status"],
                "supervised_tokens": result["supervised_tokens"],
                "matched": manifest.get("matched", False),
            }
            if fingerprint in records and records[fingerprint] != record:
                raise ValueError(f"Conflicting archived response {rid}")
            records[fingerprint] = record
    return list(records.values())


def stratified(rows, limit, seed, *, unavailable=()):
    cells = defaultdict(list)
    for row in rows:
        cells[row["teacher"], row["length_stratum"]].append(row)
    for key, group in cells.items():
        group.sort(key=lambda row: identity([seed, key, row["id"]]), reverse=True)
    # Balance teachers first, then cycle length strata within each teacher.
    groups = sorted(cells, key=lambda key: (key[1], key[0]))
    chosen, used = [], set(unavailable)
    while cells and len(chosen) < limit:
        for key in groups:
            if key not in cells:
                continue
            pool = cells[key]
            while pool and pool[-1]["family"] in used:
                pool.pop()
            if pool:
                row = pool.pop()
                used.add(row["family"])
                chosen.append(row)
                if len(chosen) == limit:
                    break
            else:
                del cells[key]
    return chosen


def split_cases(rows, blocked, preexcluded=()):
    dev, qualification = [], []
    usable = defaultdict(list)
    seen = set()
    reserved = set(preexcluded)
    reserved.update(row["family"] for row in rows if row["history"])
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"Duplicate archived response {row['id']}")
        seen.add(row["id"])
        if row["family"] not in blocked:
            usable[row["kind"]].append(row)
    used = set(reserved)
    # Select qualification first from fresh families. Historical replies all go to dev.
    for kind in CHOICES:
        eligible = usable[kind]
        fresh = [row for row in eligible if not row["history"]]
        qual = stratified(
            fresh, TARGETS["qualification"], ("qualification", kind), unavailable=used
        )
        qualification.extend(qual)
        used.update(row["family"] for row in qual)
        historic = [row for row in eligible if row["history"]]
        dev.extend(historic)
        used.update(row["family"] for row in historic)
        extra = stratified(
            fresh,
            max(0, TARGETS["development"] - len(historic)),
            ("development", kind),
            unavailable=used,
        )
        dev.extend(extra)
        used.update(row["family"] for row in extra)
    return {"development": dev, "qualification": qualification}


def validate_split(development, qualification):
    if {row["family"] for row in development} & {
        row["family"] for row in qualification
    }:
        raise ValueError("Development and qualification share prompt families")
    if len({row["family"] for row in qualification}) != len(qualification):
        raise ValueError("Qualification requires one reply per prompt family")
    for name, rows in (("development", development), ("qualification", qualification)):
        counts = Counter(row["kind"] for row in rows)
        if counts != dict.fromkeys(CHOICES, TARGETS[name]):
            raise ValueError(f"Incomplete {name} set: {dict(counts)}")
        if name == "qualification" and any(row["history"] for row in rows):
            raise ValueError("Historical replies belong in development")


def above(outcome, verdict, probability, confidence):
    return (
        isinstance(outcome, dict)
        and outcome["verdict"] == verdict
        and outcome["probabilities"][verdict] >= probability
        and outcome["confidence"] >= confidence
    )


def fit_threshold(rows, verdict, labels, outcomes):
    observations = [
        (
            outcome["probabilities"][verdict],
            outcome["confidence"],
            labels.get(row["id"]) == verdict,
        )
        for row in rows
        if above(
            outcome := outcomes.get(row["id"]), verdict, MIN_PROBABILITY, MIN_CONFIDENCE
        )
    ]
    best = None
    for p in sorted({MIN_PROBABILITY} | {p for p, _, _ in observations}):
        counts = defaultdict(lambda: [0, 0])
        for probability, confidence, correct in observations:
            if probability >= p:
                counts[confidence][0] += 1
                counts[confidence][1] += int(correct)
        total = correct = 0
        for c in sorted({MIN_CONFIDENCE} | counts.keys(), reverse=True):
            added, successes = counts[c]
            total += added
            correct += successes
            if total and correct * 100 >= 97 * total:
                key = (-total, p, c)
                if best is None or key < best[0]:
                    best = (
                        key,
                        {
                            "probability": p,
                            "confidence": c,
                            "enabled": False,
                            "development_cases": total,
                            "development_correct": correct,
                        },
                    )
    return best[1] if best else None


def qualification_metrics(kind, rows, cutoffs, labels, outcomes, label_statuses=None):
    groups = defaultdict(Counter)
    label_statuses = label_statuses or {}
    for row in rows:
        rid = row["id"]
        reference, result = labels.get(rid), outcomes.get(rid)
        automated = next(
            (
                verdict
                for verdict, cutoff in cutoffs.items()
                if above(
                    result,
                    verdict,
                    cutoff["probability"],
                    cutoff["confidence"],
                )
            ),
            None,
        )
        accept, reject = AUTOMATED[kind]
        for key in (
            "overall",
            f"teacher={row['teacher']}",
            f"length={row['length_stratum']}",
            f"teacher={row['teacher']}/length={row['length_stratum']}",
        ):
            counter = groups[key]
            counter["cases"] += 1
            if label_statuses.get(rid, "completed") != "completed":
                counter["sol_incomplete"] += 1
            if reference not in CHOICES[kind]:
                counter["unresolved_reference"] += 1
            if not isinstance(result, dict):
                counter[f"luna_{result or 'unresolved'}"] += 1
            if automated is None:
                counter["abstentions"] += 1
                continue
            counter["automated"] += 1
            counter[f"{automated}_families"] += 1
            if reference == automated:
                counter[f"{automated}_correct"] += 1
            if (
                reference in CHOICES[kind]
                and automated == accept
                and reference != accept
            ):
                counter["false_accepts"] += 1
            if automated == reject and reference == accept:
                counter["false_rejects"] += 1
    for counter in groups.values():
        counter["coverage"] = counter["automated"] / counter["cases"]
        counter["sol_incomplete_rate"] = counter["sol_incomplete"] / counter["cases"]
        counter["abstention_rate"] = counter["abstentions"] / counter["cases"]
        counter["unresolved_reference_rate"] = (
            counter["unresolved_reference"] / counter["cases"]
        )
    overall = groups["overall"]
    results = {}
    for verdict in cutoffs:
        matched, total = overall[f"{verdict}_correct"], overall[f"{verdict}_families"]
        result = {
            "threshold": {
                key: cutoffs[verdict][key] for key in ("probability", "confidence")
            },
            "families": total,
            "correct": matched,
            "precision": matched / total if total else None,
            "precision_lower_95": exact_lower(matched, total),
        }
        result["qualified"] = qualifies(result)
        results[verdict] = result
    return {"groups": groups, "verdicts": results}


def private_review(cases, batch):
    aligned = {row["id"]: row for row in batch}
    selected = set()
    for kind in CHOICES:
        for row in sorted(
            (row for row in cases if row["kind"] == kind),
            key=lambda row: identity(["review-v1", row["id"]]),
        )[:10]:
            selected.add(row["id"])
    selected.update(
        row["id"]
        for row in cases
        if aligned.get(row["id"], {}).get("verdict") not in CHOICES[row["kind"]]
        or aligned[row["id"]]["verdict"] == "reference_issue"
    )
    return [
        {"id": row["id"], "kind": row["kind"], "evidence": row["evidence"]}
        for row in cases
        if row["id"] in selected
    ]


def index(path, key):
    result = {}
    for row in jsonl(path):
        if row["id"] in result:
            raise ValueError(f"Duplicate calibration row {row['id']}")
        result[row["id"]] = row[key]
    return result


def qualification_registry(repo):
    return repo.resolve() / "outputs" / "judge-qualification-families.sqlite3"


def split_role(split, cases):
    sidecar = split.with_suffix(".json")
    if sidecar.is_file():
        metadata = read_json(sidecar)
        require_approval(checksum(split), metadata["split_sha256"])
        return metadata["role"]
    if cases and all(row.get("history") is True for row in cases):
        return "development"
    raise ValueError("Use a registered calibration split with its role metadata")


def qualification_registration(split):
    metadata = read_json(split.with_suffix(".json"))
    require_approval(checksum(split), metadata["split_sha256"])
    return Path(metadata["family_registry"])


def retired_families(registry):
    if not registry.is_file():
        return set()
    with closing(sqlite3.connect(registry)) as db:
        return {row[0] for row in db.execute("SELECT family FROM qualification_use")}


def register_qualification(split, lock, *, dispatch=False):
    path = qualification_registration(split)
    families = [row["family"] for row in jsonl(split)]
    if len(set(families)) != len(families):
        raise ValueError("Qualification families must be distinct")
    if not dispatch and not path.is_file():
        raise ValueError("Qualification dispatch has not been registered")
    if dispatch:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = (checksum(split), checksum(lock))
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS qualification_use("
            "family TEXT PRIMARY KEY, split TEXT NOT NULL, cutoff_lock TEXT NOT NULL)"
        )
        db.execute("BEGIN IMMEDIATE")
        for family in families:
            prior = db.execute(
                "SELECT split,cutoff_lock FROM qualification_use WHERE family=?",
                (family,),
            ).fetchone()
            if prior == record:
                continue
            if prior is not None or not dispatch:
                raise ValueError(
                    "Qualification family requires its original cutoff lock "
                    "or a fresh split"
                )
            db.execute(
                "INSERT INTO qualification_use VALUES (?,?,?)", (family, *record)
            )


def split_command(args):
    blocked, checks = family_fingerprints(args.repo, args.exclude_manifest)
    history = {row["id"] for path in args.historical for row in jsonl(path)}
    prior = {
        row["family"] for path in args.retired_qualification for row in jsonl(path)
    }
    registry = qualification_registry(args.repo)
    prior.update(retired_families(registry))
    rows = inventory(args.repo, args.archive, history, fresh=args.fresh_archive)
    samples = split_cases(rows, blocked, prior)
    for path in args.retired_qualification:
        if {r["family"] for r in samples["qualification"]} & {
            r["family"] for r in jsonl(path)
        }:
            raise ValueError("Requalification must use a fresh split")
    with new_directory(args.out) as staging:
        for name, cases in samples.items():
            write_jsonl(staging / f"{name}.jsonl", cases)
        for name in samples:
            registration = {
                "role": name,
                "split_sha256": checksum(staging / f"{name}.jsonl"),
            }
            if name == "qualification":
                registration["family_registry"] = str(registry)
            (staging / f"{name}.json").write_text(canonical(registration) + "\n")
        (staging / "inventory.json").write_text(
            canonical(
                {
                    "sizes": {
                        key: dict(Counter(r["kind"] for r in value))
                        for key, value in samples.items()
                    },
                    "regression_receipt_ids": sorted(history),
                    "excluded_manifests": checks,
                    "reply_length_boundaries": LENGTH_BOUNDS,
                }
            )
            + "\n"
        )


def shadow_command(args):
    blocked, checks = family_fingerprints(args.repo, args.exclude_manifest)
    held = {
        row["family"]
        for path in (args.development, args.qualification)
        for row in jsonl(path)
    }
    rows = inventory(args.repo, [], set(), fresh=args.fresh_archive, matched=True)
    rows = [row for row in rows if row["family"] not in held | blocked]
    if {r["kind"] for r in rows} != set(CHOICES):
        raise ValueError(
            "The matched shadow shard needs routed replies for every dataset"
        )
    write_jsonl(args.out, rows)
    with args.out.with_suffix(".json").open("x") as stream:
        stream.write(
            canonical(
                {"role": "shadow", "split_sha256": checksum(args.out), "checks": checks}
            )
            + "\n"
        )


def validate_frozen_labels(path, split):
    meta = read_json(path.with_suffix(".json"))
    if meta["split_sha256"] != checksum(split) or meta["labels_sha256"] != checksum(
        path
    ):
        raise ValueError(
            "Frozen reference labels differ from the split or reviewed artifact"
        )
    return index(path, "verdict")


def validate_luna_results(path, split, lock=None):
    meta = read_json(path.with_suffix(".json"))
    if (
        meta["split_sha256"] != checksum(split)
        or meta["results_sha256"] != checksum(path)
        or meta.get("lock_sha256") != (checksum(lock) if lock else None)
    ):
        raise ValueError("Luna results differ from the split or frozen threshold lock")
    return index(path, "outcome")


def check_math_reviews(path, outcomes):
    suspect = {
        rid
        for rid, outcome in outcomes.items()
        if isinstance(outcome, dict) and outcome["verdict"] == "reference_issue"
    }
    if suspect:
        reviewed = {row["id"] for row in jsonl(path) if row.get("review")}
        if suspect - reviewed:
            raise ValueError("Review Luna-flagged math keys before scoring the split")


def lock_command(args):
    dev, qual = list(jsonl(args.development)), list(jsonl(args.qualification))
    validate_split(dev, qual)
    if (
        split_role(args.development, dev) != "development"
        or split_role(args.qualification, qual) != "qualification"
    ):
        raise ValueError("Cutoff lock requires development and qualification splits")
    qualification_registration(args.qualification)
    if {row["id"] for row in dev} & {row["id"] for row in qual}:
        raise ValueError("Calibration splits share response IDs")
    labels = validate_frozen_labels(args.labels, args.development)
    outcomes = validate_luna_results(args.luna, args.development)
    check_math_reviews(args.labels, outcomes)
    cutoffs = {
        kind: {
            verdict: cutoff
            for verdict in verdicts
            if (
                cutoff := fit_threshold(
                    [row for row in dev if row["kind"] == kind],
                    verdict,
                    labels,
                    outcomes,
                )
            )
        }
        for kind, verdicts in AUTOMATED.items()
    }
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(
            canonical(
                {
                    "contract": identity(CONTRACT),
                    "datasets": cutoffs,
                    "development_sha256": checksum(args.development),
                    "qualification_sha256": checksum(args.qualification),
                    "development_labels_sha256": checksum(args.labels),
                    "development_decisions_sha256": checksum(args.luna),
                }
            )
            + "\n"
        )


def qualify_command(args):
    lock = read_json(args.lock)
    if lock["contract"] != identity(CONTRACT) or lock[
        "qualification_sha256"
    ] != checksum(args.qualification):
        raise ValueError("Qualification does not match the frozen rubric and split")
    qual = list(jsonl(args.qualification))
    if (
        len({row["family"] for row in qual}) != len(qual)
        or any(row["history"] for row in qual)
        or Counter(row["kind"] for row in qual) != dict.fromkeys(CHOICES, 400)
    ):
        raise ValueError("Qualification requires 400 fresh families per dataset")
    register_qualification(args.qualification, args.lock)
    labels = validate_frozen_labels(args.labels, args.qualification)
    outcomes = validate_luna_results(args.luna, args.qualification, args.lock)
    check_math_reviews(args.labels, outcomes)
    label_statuses = index(args.labels, "sol_status")
    datasets = {}
    for kind, cutoffs in lock["datasets"].items():
        rows = [row for row in qual if row["kind"] == kind]
        metrics = qualification_metrics(
            kind, rows, cutoffs, labels, outcomes, label_statuses
        )
        enabled = {
            verdict: cutoff
            for verdict, cutoff in cutoffs.items()
            if metrics["verdicts"][verdict]["qualified"]
        }
        metrics["qualified_groups"] = qualification_metrics(
            kind, rows, enabled, labels, outcomes, label_statuses
        )["groups"]
        datasets[kind] = metrics
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(
            canonical(
                {
                    "lock_sha256": checksum(args.lock),
                    "split_sha256": checksum(args.qualification),
                    "families": sorted(row["family"] for row in qual),
                    "labels_sha256": checksum(args.labels),
                    "luna_sha256": checksum(args.luna),
                    "datasets": datasets,
                }
            )
            + "\n"
        )


def main():
    from .judge_calibration_calls import add_commands
    from .judge_teacher_sample import add_command

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    split = commands.add_parser("split")
    split.add_argument("--repo", required=True, type=Path)
    split.add_argument(
        "--archive",
        action="append",
        nargs=2,
        default=[],
        type=Path,
        metavar=("MANIFEST", "RESPONSE_ARCHIVE"),
    )
    split.add_argument("--historical", action="append", type=Path, default=[])
    split.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    split.add_argument(
        "--retired-qualification", action="append", type=Path, default=[]
    )
    split.add_argument("--out", required=True, type=Path)
    split.set_defaults(action=split_command)
    shadow = commands.add_parser("shadow-split")
    for field in ("repo", "development", "qualification", "out"):
        shadow.add_argument(f"--{field}", required=True, type=Path)
    shadow.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    shadow.set_defaults(action=shadow_command)
    for command in (split, shadow):
        command.add_argument(
            "--fresh-archive",
            action="append",
            nargs=2,
            default=[],
            type=Path,
            metavar=("MANIFEST", "ARCHIVE_OR_LEDGER"),
        )

    for name, action in (("lock", lock_command), ("qualify", qualify_command)):
        cmd = commands.add_parser(name)
        cmd.add_argument("--qualification", required=True, type=Path)
        cmd.add_argument("--labels", required=True, type=Path)
        cmd.add_argument("--luna", required=True, type=Path)
        cmd.add_argument("--out", required=True, type=Path)
        cmd.add_argument(
            "--development" if name == "lock" else "--lock", required=True, type=Path
        )
        cmd.set_defaults(action=action)
    add_commands(commands)
    add_command(commands)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
