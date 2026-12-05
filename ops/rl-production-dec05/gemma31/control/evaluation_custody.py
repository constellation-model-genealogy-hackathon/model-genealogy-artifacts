"""Preserve the 400M trainer's same-generation step-16 evaluation pointers."""

import json
import math
import sys

from genealogy_artifacts.recipe import identity

from controller import R, read, save, sha, utc


def completed_phases(state, baseline, case_ids):
    if any(
        state[k] != baseline[k]
        for k in (
            "tag",
            "contract",
            "checkpoint_files",
            "checkpoint_files_by_host",
            "template_date",
        )
    ):
        raise ValueError("Evaluation pointer belongs to a different native checkpoint")
    report = state["report"]
    stage = report["stages"]["envscaler"]
    original_steps = baseline["report"]["stages"]["envscaler"]["steps"]
    if stage["steps"] != original_steps or [r["step"] for r in original_steps] != list(
        range(1, 17)
    ):
        raise ValueError("Step-16 optimizer history changed")
    if "initial_evaluation" not in report:
        return None
    provenance = dict(
        source="frozen_parent",
        parent_identity_sha256=identity(state["contract"]["base"]),
        recipe_sha256=state["contract"]["recipe"],
        measured_after_step=16,
    )
    if (
        state.get("parent_evaluation_pending")
        or report.get("initial_evaluation_provenance") != provenance
    ):
        raise ValueError("Frozen parent evaluation has inconsistent provenance")
    phases = {"initial": report["initial_evaluation"]["evaluation"]}
    terminal = state["stage"] == 1
    if terminal or state.get("pending_export"):
        phases["final"] = stage["evaluation"]["evaluation"]
        if "evaluation_vs_previous" not in stage:
            raise ValueError("Final evaluation comparison is missing")
    elif "evaluation" in stage:
        raise ValueError("Final evaluation is missing its export boundary")
    if (state["stage"], state["step"]) != ((1, 0) if terminal else (0, 16)):
        raise ValueError("Unexpected evaluation cursor")
    if terminal and (
        state.get("pending_export") or not state["exports"].get("envscaler")
    ):
        raise ValueError("Missing terminal portable commit")
    counts = {}
    for name, panel in phases.items():
        scores = panel["scores"]
        if (
            panel["task_ids"] != case_ids
            or panel["count"] != 299
            or len(scores) != 299
            or len(set(case_ids)) != 299
            or not all(math.isfinite(value) for value in scores)
        ):
            raise ValueError(
                "Evaluation scores do not match the full ordered held-out roster"
            )
        counts[name] = dict(count=len(scores), panel_sha256=identity(panel))
    return dict(
        phase="exported"
        if terminal
        else ("pending_export" if "final" in phases else "parent_complete"),
        evaluations=counts,
        provenance_sha256=identity(provenance),
    )


def flush(local, case_manifest, store=None):
    from custody import write_exact

    root = local / "evaluation-pointers"
    if not root.exists():
        return
    controls = read(local / "private-controls.json")
    original = (local / "native-pointer.json").read_bytes()
    baseline = json.loads(original)
    if (
        sha(original) != controls["pointer_sha256"]
        or baseline["tag"] != controls["tag"]
        or [len(group) for group in baseline["checkpoint_files_by_host"]] != [24, 24]
        or len(baseline["checkpoint_files"]) != 48
        or sha(case_manifest) != baseline["contract"]["datasets"]["evaluation"]
    ):
        raise ValueError(
            "Baseline does not match the private native controls or evaluation roster"
        )
    owners = [(local / f"owner-{rank}.json").read_bytes() for rank in (0, 1)]
    if [sha(raw) for raw in owners] != controls["owner_sha256"]:
        raise ValueError("Logical owners differ from the verified private owners")
    case_ids = [row["task_id"] for row in json.loads(case_manifest)]
    order = {"parent_complete": 1, "pending_export": 2, "exported": 3}
    receipts = []
    for path in sorted(root.glob("*/resume-zero3.json")):
        digest = path.parent.name
        raw = path.read_bytes()
        if sha(raw) != digest:
            raise ValueError("Cached evaluation pointer digest changed")
        state = json.loads(raw)
        phases = completed_phases(state, baseline, case_ids)
        if phases is None:
            raise ValueError("No completed evaluation in the captured pointer")
        key = controls["prefix"] + "pointer-generations/" + digest + "/"
        receipt = dict(
            **phases,
            key=key + "resume-zero3.json",
            pointer_sha256=digest,
            original_pointer_sha256=sha(original),
            tag=baseline["tag"],
            owner_sha256=controls["owner_sha256"],
            owner_keys=[key + f"host-{i}/.zero3-run.json" for i in (0, 1)],
            shard_prefix=controls["prefix"],
            host_files=[24, 24],
            case_manifest_sha256=sha(case_manifest),
        )
        checked = path.parent / "private-readback.json"
        if checked.is_file():
            existing = read(checked)
            if any(existing[k] != v for k, v in receipt.items()):
                raise ValueError("Conflicting readback for the same pointer")
        else:
            if store is None:
                sys.path.insert(0, str(R / "outputs/apertus-prod-dec04"))
                import store as private_store

                store = private_store
            if (
                store.bucket != "henryac/runstore-a782c1d4"
                or not store.api.bucket_info(store.bucket).private
            ):
                raise ValueError(
                    "Evaluation metadata requires the authorized private bucket"
                )
            # Persist the observed pointer with both authentic owner byte strings.
            # The private manifest tells a restore consumer which 48 original files to reuse.
            body = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
            store.checked_upload(
                [
                    (raw, receipt["key"]),
                    *zip(owners, receipt["owner_keys"], strict=True),
                    (body, key + "manifest.json"),
                ]
            )
            write_exact(
                checked,
                (
                    json.dumps(dict(**receipt, read_back_utc=utc()), indent=2) + "\n"
                ).encode(),
            )
            existing = read(checked)
        receipts.append(existing)
    if receipts:
        latest = max(receipts, key=lambda r: (order[r["phase"]], r["read_back_utc"]))
        for r in receipts:
            if any(
                latest["evaluations"].get(k) != v for k, v in r["evaluations"].items()
            ):
                raise ValueError(
                    "Later same-tag pointer changed a completed evaluation"
                )
        latest_path = root / "latest-verified.json"
        if not latest_path.exists() or read(latest_path) != latest:
            save(latest_path, latest)


def observe(local, raw, state, original, case_manifest):
    from custody import write_exact

    if raw == original or "initial_evaluation" not in state["report"]:
        return
    baseline = json.loads(original)
    if sha(case_manifest) != baseline["contract"]["datasets"]["evaluation"]:
        raise ValueError("Held-out manifest differs from the committed generation")
    phases = completed_phases(
        state, baseline, [r["task_id"] for r in json.loads(case_manifest)]
    )
    if phases:
        directory = local / "evaluation-pointers" / sha(raw)
        directory.mkdir(parents=True, exist_ok=True)
        write_exact(directory / "resume-zero3.json", raw)
