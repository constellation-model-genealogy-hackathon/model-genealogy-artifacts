"""Replay a legal image upload against the pinned native terminal verifier."""

import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path

import requests
import yaml

from genealogy_artifacts.recipe import checksum, identity, new_directory
from scripts.qualify_envscaler_reservation import (
    FIXED_WORKER,
    REPAIRED,
    TASKS,
    episode,
    finish,
    observed,
    post,
    require,
)

TASK_ID_DIGEST = "cb608d92fac9d1759301661a669beca6fec87687ec77cd66627e5dfe02efe991"
IMAGE_CHECK = 10
UUID_PATTERN = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"


REPAIRED_TASKS = "7a9ba9dd0f2926914b4616b63f2d5bf8a88768bcc88e7cb42d895525ad0075c7"
IMAGE_WORKER = "71073952a5f6f454c71de679b798053252eeb22b50ce1257768adef1e3cb7186"


def prepare(bundle, out, template):
    row = image_task(bundle)
    function = row["checklist_with_func"][IMAGE_CHECK]["check_func"]
    before = 'initial_state["images"][img["image_id"]]'
    after = 'initial_state["images"].get(img["image_id"], {"metadata": {}})'
    raw = (bundle / "tasks.json").read_bytes()
    original = json.dumps(function, ensure_ascii=False).encode()
    require(function.count(before) == 1 and raw.count(original) == 1, "Ambiguous edit")
    changed = json.dumps(function.replace(before, after), ensure_ascii=False).encode()
    recipe = yaml.safe_load(template.read_text())
    source = recipe["datasets"]["rl"]
    require(source["worker_sha256"] == FIXED_WORKER, "Wrong input recipe")
    source["worker_sha256"] = IMAGE_WORKER
    with new_directory(out) as stage:
        fixed = stage / "rl-bundle"
        fixed.mkdir()
        shutil.copyfile(bundle / "environments.json", fixed / "environments.json")
        (fixed / "tasks.json").write_bytes(raw.replace(original, changed))
        require(
            checksum(fixed / "tasks.json") == REPAIRED_TASKS, "Wrong repaired tasks"
        )
        (stage / "qualification.yaml").write_text(
            yaml.safe_dump(recipe, sort_keys=False)
        )


def image_task(bundle):
    tasks = bundle / "tasks.json"
    require(checksum(tasks) == TASKS, "Wrong source tasks")
    require(checksum(bundle / "environments.json") == REPAIRED, "Wrong environments")
    return next(
        row
        for row in json.loads(tasks.read_bytes())
        if hashlib.sha256(row["task_id"].encode()).hexdigest() == TASK_ID_DIGEST
    )


def upload(call, task, metadata):
    state = task["init_config"]
    if isinstance(state, str):
        state = json.loads(state)
    tree = ast.parse(task["checklist_with_func"][IMAGE_CHECK]["check_func"])
    eligible = next(node for node in ast.walk(tree) if isinstance(node, ast.Set))
    consultation = next(
        node.value for node in eligible.elts if node.value in state["consultations"]
    )
    user = state["consultations"][consultation]["patient_id"]
    result = observed(
        call,
        "upload_image_to_consultation",
        user_id=user,
        authentication_credential=state["users"][user]["authentication_credential"],
        file_location="qualification/observation.png",
        upload_timestamp="2026-01-01T00:00:00",
        body_location="arm",
        metadata=metadata,
        consultation_id=consultation,
    )
    require(result["success"], "Native upload failed")
    listing = observed(
        call, "list_images_for_consultation", consultation_id=consultation
    )
    new_ids = set(re.findall(UUID_PATTERN, str(listing))) - state["images"].keys()
    require(len(new_ids) == 1, "Expected a single new native image ID")
    return new_ids.pop()


def reproduce(bundle, url):
    row = image_task(bundle)
    with requests.Session() as client:
        client.trust_env = False
        require(identity(post(client, url, "info")) == FIXED_WORKER, "Wrong worker pin")
        with episode(client, url, row) as (_, call):
            baseline = finish(call)
        with episode(client, url, row) as (_, call):
            generated = upload(call, row, {})
            try:
                finish(call)
            except requests.HTTPError as error:
                response = error.response
                require(
                    response.status_code == 500
                    and "EnvScaler verifier failed" in response.text
                    and generated in response.text,
                    "Unexpected terminal error",
                )
            else:
                raise ValueError("Pinned terminal verifier failure did not reproduce")
    return dict(
        worker_sha256=FIXED_WORKER,
        task_id_sha256=TASK_ID_DIGEST,
        unchanged_state_native_reward=baseline,
        uploaded_image_listed=True,
        generated_id_in_terminal_http_500=True,
        sessions_closed=2,
    )


def paired_checks(bundle, original, repaired):
    row = image_task(bundle)
    rows = json.loads((bundle / "tasks.json").read_bytes())
    affected = [r for r in rows if r["env_id"] == row["env_id"]]
    other = {}
    for r in rows:
        if r["env_id"] != row["env_id"]:
            other.setdefault(r["env_id"], r)
    require(len(affected) == 50 and len(other) == 33, "Unexpected task population")
    state = row["init_config"]
    if isinstance(state, str):
        state = json.loads(state)
    tree = ast.parse(row["checklist_with_func"][IMAGE_CHECK]["check_func"])
    suffix = next(
        n.args[0].value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "endswith"
    )
    eligible_consults = {
        n.value for n in next(n for n in ast.walk(tree) if isinstance(n, ast.Set)).elts
    }
    patient = next(
        state["consultations"][key]["patient_id"] for key in eligible_consults
    )
    eligible_images = [
        img
        for img in state["images"].values()
        if img["user_id"] == patient
        and img["consultation_id"] in eligible_consults
        and not img["metadata"].get("restricted", False)
    ]

    def set_existing(call):
        for img in eligible_images:
            notes = img["metadata"].get("notes", "") + suffix
            update = observed(
                call,
                "update_image_metadata",
                image_id=img["image_id"],
                metadata_updates={"notes": notes},
            )
            require(update["success"], "Native metadata control failed")

    unchanged = []
    with requests.Session() as client:
        client.trust_env = False
        old_info = post(client, original, "info")
        new_info = post(client, repaired, "info")
        require(
            identity(old_info) == FIXED_WORKER and identity(new_info) == IMAGE_WORKER,
            "Wrong worker pair",
        )
        expected = {
            **old_info,
            "bundle": {**old_info["bundle"], "tasks.json": REPAIRED_TASKS},
        }
        require(expected == new_info, "Additional worker input changed")
        for task in [*affected, *other.values()]:
            with (
                episode(client, original, task) as (a, old),
                episode(client, repaired, task) as (b, new),
            ):
                require(a == b, "Reset observations differ")
                actual, revised = finish(old), finish(new)
                require(actual == revised, "Unchanged-state native reward differs")
                unchanged.append(actual)
        with (
            episode(client, original, row) as (_, old),
            episode(client, repaired, row) as (_, new),
        ):
            set_existing(old)
            set_existing(new)
            existing = finish(old)
            require(finish(new) == existing, "Existing-image reward changed")

        rewards = {}
        for name, metadata in (
            ("missing_note", {}),
            ("required_note", {"notes": suffix}),
            ("inserted_as_restricted", {"restricted": True}),
            ("restricted_with_required_note", {"restricted": True, "notes": suffix}),
        ):
            with episode(client, repaired, row) as (_, call):
                set_existing(call)
                upload(call, row, metadata)
                rewards[name] = finish(call)
        difference = 1 / len(row["checklist_with_func"])
        for negative, positive in (
            ("missing_note", "required_note"),
            ("inserted_as_restricted", "restricted_with_required_note"),
        ):
            require(
                abs(rewards[positive] - rewards[negative] - difference) < 0.00011,
                "Expected exactly one native check of reward difference",
            )
    return dict(
        original_worker=FIXED_WORKER,
        private_worker=IMAGE_WORKER,
        affected_tasks_paired=len(affected),
        other_environments_paired=len(other),
        unchanged_positive_rewards=sum(x > 0 for x in unchanged),
        unchanged_rewards_equal=True,
        existing_image_reward=existing,
        new_image_rewards=rewards,
        original_failure=reproduce(bundle, original),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--repaired-worker")
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.prepare and args.template:
        prepare(args.bundle, args.prepare, args.template)
    elif args.worker and args.repaired_worker:
        print(
            json.dumps(
                paired_checks(args.bundle, args.worker, args.repaired_worker), indent=2
            )
        )
    elif args.worker:
        print(json.dumps(reproduce(args.bundle, args.worker), indent=2))
    else:
        parser.error("Provide a worker or a qualification output and template")
