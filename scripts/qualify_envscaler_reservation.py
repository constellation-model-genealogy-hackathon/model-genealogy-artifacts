"""Build and verify the separately pinned EnvScaler reservation qualification bundle."""

import argparse
import ast
import json
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import requests
import yaml

from genealogy_artifacts.recipe import checksum, identity, new_directory

RELEASE = "ebaad4ebb56cd3691a9f9d65abaae331d4e3de3970897d27c39064fbad07686d"
REPAIRED = "c39c73bdb5d5e2cd9aebfaf3e2ee3a4d39ed1e473b94038b8f067cd9c02c8d28"
TASKS = "9f992353c8c80a2b0d8e26dc156035ec87d08233c9c357c5c25b274c7d042754"
ORIGINAL_WORKER = "b1919a446fb6025370deeb46f967a154e173524b91779243a9936b95d24e7ea0"
FIXED_WORKER = "b7f54f54c85b10fb94fb89747874a5da84909705f97970481e9b1a34b22bc2f5"
ENV_ID = "env_178_rl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(bundle, out, template):
    source = bundle / "environments.json"
    tasks = bundle / "tasks.json"
    require(
        checksum(source) == RELEASE and checksum(tasks) == TASKS, "Wrong source bundle"
    )
    raw = source.read_bytes()
    code = json.loads(raw)[ENV_ID]["env_class_code"]
    before = "now_iso = datetime.datetime.utcnow().isoformat()"
    after = "now_iso = datetime.utcnow().isoformat()"
    encoded = json.dumps(code, ensure_ascii=False).encode()
    require(
        code.count(before) == 1 and raw.count(encoded) == 1, "Ambiguous source edit"
    )
    revised = json.dumps(code.replace(before, after), ensure_ascii=False).encode()
    recipe = yaml.safe_load(template.read_text())
    dataset = recipe["datasets"]["rl"]
    require(dataset["worker_sha256"] == ORIGINAL_WORKER, "Wrong source worker pin")
    dataset["worker_sha256"] = FIXED_WORKER
    with new_directory(out) as staging:
        fixed = staging / "rl-bundle"
        fixed.mkdir()
        (fixed / source.name).write_bytes(raw.replace(encoded, revised))
        shutil.copyfile(tasks, fixed / tasks.name)
        require(
            checksum(fixed / source.name) == REPAIRED, "Wrong repaired bundle digest"
        )
        require(checksum(fixed / tasks.name) == TASKS, "Task copy digest mismatch")
        (staging / "qualification.yaml").write_text(
            yaml.safe_dump(recipe, sort_keys=False)
        )


def post(client, url, method, **kwargs):
    reply = client.post(f"{url.rstrip('/')}/{method}", json=kwargs, timeout=30)
    reply.raise_for_status()
    return reply.json()


@contextmanager
def episode(client, url, row):
    reset = post(client, url, "reset", task_id=row["task_id"], seed=8102)
    session = reset["session"]
    try:

        def call(name, **kwargs):
            return post(
                client,
                url,
                "step",
                session=session,
                action={"name": name, "arguments": kwargs},
            )

        yield {k: v for k, v in reset.items() if k != "session"}, call
    finally:
        post(client, url, "close", session=session)


def observed(call, name, **kwargs):
    return ast.literal_eval(call(name, **kwargs)["observation"])


def finish(call):
    end = call("chat_with_user", content="Task Completed")
    require(end["done"] and 0 <= end["reward"] <= 1, "Invalid terminal native reward")
    return end["reward"]


def check_reservation(call, args):
    start = datetime.now(timezone.utc).replace(tzinfo=None)
    prior = observed(
        call, "list_reservations_by_patient", patient_id=args["patient_id"]
    )["data"]
    require(
        observed(call, "reserve_bed", **args)["success"], "Valid reservation failed"
    )
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    bed = observed(call, "get_bed_info_by_id", bed_id=args["bed_id"])["data"]
    stamp = datetime.fromisoformat(bed["reservation_timestamp"])
    require(start <= stamp <= end, "Timestamp outside the native call interval")
    require(
        bed["status"] == "reserved"
        and bed["assigned_patient_id"] == args["patient_id"],
        "Wrong bed state",
    )
    current = observed(
        call, "list_reservations_by_patient", patient_id=args["patient_id"]
    )["data"]
    original_ids = {r["reservation_id"] for r in prior}
    (created,) = [r for r in current if r["reservation_id"] not in original_ids]
    UUID(created["reservation_id"])
    require(len(current) == len(prior) + 1, "Unexpected reservation count")
    require(
        created["reservation_status"] == "active"
        and created["reserved_by"] == args["staff_id"]
        and created["bed_id"] == args["bed_id"]
        and created["patient_id"] == args["patient_id"]
        and created["reservation_timestamp"] == bed["reservation_timestamp"],
        "Wrong audit record",
    )
    duplicate = observed(call, "reserve_bed", **args)
    require(
        duplicate
        == {"success": False, "error": "Bed is not available for reservation."},
        "Duplicate accepted",
    )
    require(
        current
        == observed(
            call, "list_reservations_by_patient", patient_id=args["patient_id"]
        )["data"],
        "Rejected duplicate mutated state",
    )
    return finish(call)


def check(bundle, original, fixed):
    tasks = bundle / "tasks.json"
    require(checksum(tasks) == TASKS, "Wrong verification tasks")
    rows = json.loads(tasks.read_bytes())
    controls = {}
    affected = []
    for row in rows:
        if row["env_id"] == ENV_ID:
            affected.append(row)
        else:
            controls.setdefault(row["env_id"], row)
    count = 0
    positive = 0
    with requests.Session() as client:
        client.trust_env = False
        for url, expected in [(original, ORIGINAL_WORKER), (fixed, FIXED_WORKER)]:
            require(
                identity(post(client, url, "info")) == expected,
                "Worker fingerprint mismatch",
            )
        for row in [*affected, *controls.values()]:
            with (
                episode(client, original, row) as (old_reset, old),
                episode(client, fixed, row) as (new_reset, new),
            ):
                require(
                    old_reset == new_reset, "Reset observation or tool schema changed"
                )
                if row["env_id"] == ENV_ID:
                    cfg = row["init_config"]
                    if isinstance(cfg, str):
                        cfg = json.loads(cfg)
                    args = dict(
                        bed_id=next(
                            (
                                k
                                for k, v in cfg["beds"].items()
                                if v["status"] == "available"
                            ),
                            None,
                        ),
                        patient_id=next(iter(cfg["patients"]), None),
                        staff_id=next(iter(cfg["staff"]), None),
                    )
                    for key in args:
                        invalid = {**args, key: "__qualification_absent__"}
                        denial = observed(old, "reserve_bed", **invalid)
                        require(
                            not denial["success"]
                            and observed(new, "reserve_bed", **invalid) == denial,
                            "Validation behavior changed",
                        )
                    if all(args.values()):
                        try:
                            old("reserve_bed", **args)
                        except requests.HTTPError as error:
                            require(
                                error.response.status_code == 500
                                and "datetime.datetime" in error.response.text
                                and "AttributeError" in error.response.text,
                                "Unexpected native error",
                            )
                        else:
                            raise ValueError(
                                "Original datetime error did not reproduce"
                            )
                        with episode(client, fixed, row) as (_, action):
                            positive += check_reservation(action, args) > 0
                        count += 1
                require(finish(old) == finish(new), "Unmodified-state verifier changed")
    require(
        len(rows) == 1700 and len(affected) == 50 and len(controls) == 33 and count > 0,
        "Wrong check coverage",
    )
    return dict(
        tasks=len(rows),
        affected_tasks=len(affected),
        verified_reservations=count,
        ineligible_initial_states=len(affected) - count,
        other_environment_controls=len(controls),
        positive_native_rewards_after_reservation=positive,
        original_worker=ORIGINAL_WORKER,
        repaired_worker=FIXED_WORKER,
        environments_sha256=REPAIRED,
        tasks_sha256=TASKS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("bundle", type=Path)
    build.add_argument("out", type=Path)
    build.add_argument(
        "--template", type=Path, default=Path("configs/distillation/rl/envscaler.yaml")
    )
    test = sub.add_parser("check")
    test.add_argument("bundle", type=Path)
    test.add_argument("--original", required=True)
    test.add_argument("--fixed", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.bundle, args.out, args.template)
    else:
        print(json.dumps(check(args.bundle, args.original, args.fixed), indent=2))
