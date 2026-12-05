"""Bind qualified native tool repairs to the existing 31B H100 trainer."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import json
import os
import shutil
import subprocess
import sys
import tarfile

import yaml

q = Path(__file__).resolve().parent
base = q.parent
payload = base.parent / "gemma12-richmond-rl-dec05/payload"
prior = base / "candidate-tp-recovery"
target = base / "candidate-cumulative-worker"
services = base.parent / "gemma31-1b-rl-dec05/job/services"
os.umask(0o077)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


old = read(prior / "profile.json")
pin = old["training_worker"]
original = prior / "profile"
old_env = read(original / "services/rl-bundle/environments.json")
tasks_sha = digest(original / "services/rl-bundle/tasks.json")
history = []
for name in (
    "ingredients-validation",
    "subscription-validation",
    "image-metadata-validation",
    "upload-metadata-validation",
    "meal-timezone-validation",
):
    directory = payload / name
    receipt = read(directory / "qualification.json")
    assert (
        receipt["source"] == pin and receipt["eval_worker"] == old["evaluation_worker"]
    )
    assert receipt["matched_terminal_rewards"] == receipt["tasks_exercised"] == 50
    assert receipt.get("reproduced_http500_source_errors") or receipt.get(
        "caught_original_errors"
    )
    assert digest(directory / "rl-bundle/tasks.json") == tasks_sha
    assert (
        digest(directory / "rl-bundle/environments.json")
        == receipt["candidate_env_sha256"]
    )
    env = read(directory / "rl-bundle/environments.json")
    assert env.keys() == old_env.keys()
    changed = [eid for eid in env if env[eid] != old_env[eid]]
    assert len(changed) == 1
    pin = receipt["new_train_worker"]
    history.append(
        dict(
            change=name,
            environment=changed[0],
            source=receipt["source"],
            candidate=pin,
            qualification_sha256=digest(directory / "qualification.json"),
            matched_native_rewards=50,
        )
    )
    old_env = env

assert pin == "e95d9beacad0a15fb99d39f0ac80c5d9d5374547246749760769878018f91acf"
sys.path.insert(0, str(services))
from worker import Sandbox

image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
row = next(
    r
    for r in read(payload / "meal-timezone-validation/rl-bundle/tasks.json")
    if sha256(r["task_id"].encode()).hexdigest() == receipt["failed_task_sha256"]
)
assert row["env_id"] == history[-1]["environment"]
record = next(iter(json.loads(row["init_config"])["meal_records"].values()))
anchor = datetime.fromisoformat(record["consumed_at"])
anchor = (
    anchor.replace(tzinfo=timezone.utc)
    if anchor.tzinfo is None
    else anchor.astimezone(timezone.utc)
)
args = dict(
    user_id=record["user_id"],
    start_time=anchor.isoformat(),
    end_time=anchor.isoformat(),
)
terminals = []
with TemporaryDirectory(dir=q) as mount_dir, ExitStack() as stack:
    for index, (directory, expected) in enumerate(
        (
            (original / "services/rl-bundle", old["training_worker"]),
            (payload / "meal-timezone-validation/rl-bundle", pin),
            (services / "evaluation-bundle", old["evaluation_worker"]),
        )
    ):
        mount = Path(mount_dir) / str(index)
        shutil.copytree(directory, mount)
        mount.chmod(0o755)
        for f in mount.iterdir():
            if f.is_file():
                f.chmod(0o444)
        box = Sandbox(mount, (services / "upstream").resolve(), image, 18)
        stack.callback(box.close)
        info = json.dumps(
            box.call("info", {}),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        assert sha256(info).hexdigest() == expected
        task = (
            row["task_id"]
            if index < 2
            else read(original / "workers/evaluation.json")[99]["task_id"]
        )
        session = box.call("reset", dict(task_id=task, seed=821))["session"]
        if index < 2:
            data = dict(
                session=session,
                action=dict(name="get_meal_records_by_date_range", arguments=args),
            )
            try:
                response = box.call("step", data)
            except RuntimeError as exc:
                assert (
                    index == 0
                    and "can't compare offset-naive and offset-aware datetimes"
                    in str(exc)
                )
            else:
                assert (
                    index == 1
                    and not response["done"]
                    and not response.get("invalid_action")
                )
                assert record["user_id"] in str(response["observation"])
        result = box.call(
            "step",
            dict(
                session=session,
                action=dict(
                    name="chat_with_user", arguments=dict(content="Task Completed")
                ),
            ),
        )
        assert result["done"] and 0 <= result["reward"] <= 1
        terminals.append(result["reward"])
        assert box.call("close", dict(session=session))["closed"]
assert terminals[0] == terminals[1]
subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=original, check=True)
with TemporaryDirectory(dir=base) as tmp:
    new = Path(tmp) / "new"
    p = new / "profile"
    shutil.copytree(original, p, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    shutil.copyfile(
        payload / "meal-timezone-validation/rl-bundle/environments.json",
        p / "services/rl-bundle/environments.json",
    )
    binds = read(p / "bindings.json")
    prof = read(p / "profiles.json")
    assert (
        binds["partitions"]["rl"]["cases"] == 1700
        and binds["partitions"]["evaluation"]["cases"] == 299
    )
    for part in ("rl", "evaluation"):
        assert (
            digest(p / "workers" / (part + ".json"))
            == binds["partitions"][part]["manifest"]
        )
    assert (
        binds["partitions"]["rl"]["worker"]
        == prof["training_worker"]
        == old["training_worker"]
    )
    binds["partitions"]["rl"]["worker"] = prof["training_worker"] = pin
    driver = p / "workers.py"
    text = driver.read_text()
    assert text.count(old["training_worker"]) == 1
    driver.write_text(text.replace(old["training_worker"], pin))
    tasks = read(p / "services/rl-bundle/tasks.json")
    assert {r["task_id"] for r in tasks} == {
        r["task_id"] for r in read(p / "workers/rl.json")
    }

    def validate(b):
        endpoint = b["id"]
        f = p / b["recipe"]
        src = f.read_text()
        assert (
            src.count(old["training_worker"]) == 1
            and digest(f) == old["recipes"][endpoint]
        )
        f.write_text(src.replace(old["training_worker"], pin))
        cfg = yaml.safe_load(f.read_bytes())
        assert cfg["datasets"]["rl"]["worker_sha256"] == pin
        cfg["datasets"]["rl"]["worker_sha256"] = old["training_worker"]
        assert (
            cfg == yaml.safe_load(src)
            and cfg["datasets"]["evaluation"]["worker_sha256"]
            == old["evaluation_worker"]
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(p / "runtime/scripts/launch_envscaler.py"),
                "run",
                str(f),
                "--release",
                old["release"],
                "--student",
                "gemma-31b",
                "--optimizer-placement",
                "cpu",
                "--node-local-output",
                "--defer-initial-evaluation",
                "--validate",
            ],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(p / "runtime"),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
        )
        (q / (endpoint + "-cli.log")).write_bytes(proc.stdout + proc.stderr)
        proc.check_returncode()
        normalized = next(
            json.loads(v)["recipe"]
            for v in proc.stdout.splitlines()
            if v.startswith(b"{") and "recipe" in json.loads(v)
        )
        return endpoint, dict(
            yaml_sha256=digest(f),
            prior_yaml_sha256=old["recipes"][endpoint],
            ordinary_cli_exit=0,
            normalized_recipe=normalized,
        )

    with ThreadPoolExecutor(3) as pool:
        checked = dict(pool.map(validate, binds["parents"]))
    recipes = {k: v["yaml_sha256"] for k, v in checked.items()}
    for b in binds["parents"]:
        b["yaml_sha256"] = recipes[b["id"]]
    prof["recipes"] = recipes
    write(p / "bindings.json", binds)
    write(p / "profiles.json", prof)
    files = sorted(f for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (p / "SHA256SUMS").write_text(
        "".join(f"{digest(f)}  {f.relative_to(p)}\n" for f in files)
    )
    with tarfile.open(new / "profile.tgz", "w:gz") as archive:
        for f in [*files, p / "SHA256SUMS"]:
            archive.add(f, arcname=str(f.relative_to(p)))
    approval = (
        base.parent / "rl-deadline-dec05/envscaler-tool-fixes-standing-approval.json"
    )
    meta = {
        **old,
        "recipes": recipes,
        "validated": checked,
        "training_worker": pin,
        "approval_sha256": digest(approval),
        "worker_qualification_sha256": history[-1]["qualification_sha256"],
        "worker_repairs": history,
        "prior_archive_sha256": old["archive_sha256"],
        "prior_release": old["release"],
        "archive_sha256": digest(new / "profile.tgz"),
        "bytes": (new / "profile.tgz").stat().st_size,
        "changed_runtime_paths": [],
    }
    write(new / "profile.json", meta)
    new.rename(target)
write(
    q / "compatible.json",
    dict(
        history=history,
        native_cpu_pins_verified=[
            old["training_worker"],
            pin,
            old["evaluation_worker"],
        ],
        meal_fault_reproduced=True,
        meal_repair_executed=True,
        matched_training_terminal_reward=terminals[1],
        heldout_native_terminal_and_close=True,
        partitions=binds["partitions"],
        exact_task_bytes_sha256=tasks_sha,
        trained_recipes=checked,
        stage_draw_sha256={k: v["draw_sha256"] for k, v in prof["validation"].items()},
        archive_sha256=meta["archive_sha256"],
    ),
)
print(meta["archive_sha256"], flush=True)
