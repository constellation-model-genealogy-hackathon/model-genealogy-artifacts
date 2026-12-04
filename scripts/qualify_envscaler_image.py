"""Replay a legal image upload against the pinned native terminal verifier."""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import requests

from genealogy_artifacts.recipe import checksum, identity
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--worker", required=True)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.bundle, args.worker), indent=2))
