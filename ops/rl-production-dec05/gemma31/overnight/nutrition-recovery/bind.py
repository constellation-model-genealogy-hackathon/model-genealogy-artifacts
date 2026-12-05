"""Bind a qualified EnvScaler worker to the existing production trainer and recipe."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import yaml

q = Path(__file__).resolve().parent
D = q.parents[1]
lane = sys.argv[1] if len(sys.argv) == 2 else "1b"
if lane not in {"1b", "small", "gpt", "small-bulk", "1b-cart", "gpt-ingredients", "small-bookmark"}:
    raise ValueError("Unknown release lane")
if lane == "1b-cart":
    q = D / "overnight/1b-cart-recovery"
elif lane == "gpt-ingredients":
    q = D / "overnight/gpt-ingredient-recovery"
elif lane == "small-bookmark":
    q = D / "overnight/small-bookmark-recovery"
elif lane == "small-bulk":
    q = D / "overnight/small-bulk-beds"
elif lane != "1b":
    q = D / "overnight" / (lane + "-native-failure")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


result = read(q / "qualification.json")
pin = result["candidate_pin"]
assert result["matched_terminal_rewards"] == 50
if lane == "1b":
    assert result["range_checks"] == 300 and result["draw7_tasks_reproduced"]
else:
    assert (
        result["matching_native_responses"] >= 250 and result["corrected_calls"] >= 50
    )
    assert result["method"] in read(q / "private-leaf.json")["error"]
os.umask(0o077)


def package(prior_name, target_name):
    prior = D / prior_name
    target = D / target_name
    old = read(prior / "profile.json")
    assert (
        old["training_worker"] in result["old_pins"]
        and old["evaluation_worker"] == result["heldout_worker"]
    )
    assert digest(prior / "profile.tgz") == old["archive_sha256"]
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=prior / "profile", check=True
    )
    with TemporaryDirectory(dir=q) as tmp:
        dest = Path(tmp) / "sealed"
        p = dest / "profile"
        shutil.copytree(
            prior / "profile", p, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        shutil.copyfile(
            q / "rl-bundle/environments.json",
            p / "services/rl-bundle/environments.json",
        )
        assert digest(p / "services/rl-bundle/tasks.json") == result["tasks_sha256"]
        assert (
            digest(p / "services/rl-bundle/environments.json")
            == result["environment_sha256"]
        )
        binding = read(p / "bindings.json")
        config = read(p / "profiles.json")
        binding["partitions"]["rl"]["worker"] = config["training_worker"] = pin
        path = p / "workers.py"
        text = path.read_text()
        assert text.count(old["training_worker"]) == 1
        path.write_text(text.replace(old["training_worker"], pin))

        def validate(row):
            name = row["id"]
            f = p / row["recipe"]
            assert digest(f) == old["recipes"][name] == row["yaml_sha256"]
            txt = f.read_text()
            assert txt.count(old["training_worker"]) == 1
            f.write_text(txt.replace(old["training_worker"], pin))
            spec = yaml.safe_load(f.read_bytes())
            assert spec["datasets"]["rl"].pop("worker_sha256") == pin
            original = yaml.safe_load(txt)
            original["datasets"]["rl"].pop("worker_sha256")
            assert spec == original
            flag = (
                "--skip-heldout-evaluations"
                if config.get("heldout_evaluations") == "skipped_by_user"
                else "--defer-initial-evaluation"
            )
            rt = p / "runtime"
            run = subprocess.run(
                [
                    sys.executable,
                    str(rt / "scripts/launch_envscaler.py"),
                    "run",
                    str(f),
                    "--release",
                    old["release"],
                    "--student",
                    "gemma-31b",
                    "--optimizer-placement",
                    "cpu",
                    "--node-local-output",
                    flag,
                    "--validate",
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": str(rt),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                },
                capture_output=True,
            )
            (q / f"{target_name}-{name}.log").write_bytes(run.stdout + run.stderr)
            run.check_returncode()
            normalized = next(
                json.loads(l)["recipe"]
                for l in run.stdout.splitlines()
                if l.startswith(b"{") and "recipe" in json.loads(l)
            )
            row["yaml_sha256"] = digest(f)
            return name, dict(
                yaml_sha256=digest(f), ordinary_cli_exit=0, normalized_recipe=normalized
            )

        with ThreadPoolExecutor(3) as ex:
            checked = dict(ex.map(validate, binding["parents"]))
        digests = {k: v["yaml_sha256"] for k, v in checked.items()}
        config["recipes"] = digests
        write(p / "bindings.json", binding)
        write(p / "profiles.json", config)
        files = sorted(
            f for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS"
        )
        (p / "SHA256SUMS").write_text(
            "".join(f"{digest(f)}  {f.relative_to(p)}\n" for f in files)
        )
        with tarfile.open(dest / "profile.tgz", "w:gz") as tar:
            for f in [*files, p / "SHA256SUMS"]:
                tar.add(f, arcname=str(f.relative_to(p)))
        meta = {
            **old,
            "recipes": digests,
            "validated": checked,
            "training_worker": pin,
            "prior_archive_sha256": old["archive_sha256"],
            "archive_sha256": digest(dest / "profile.tgz"),
            "bytes": (dest / "profile.tgz").stat().st_size,
            "approval_sha256": digest(
                D.parent
                / "rl-deadline-dec05/envscaler-tool-fixes-standing-approval.json"
            ),
            "worker_qualification_sha256": digest(q / "qualification.json"),
            "worker_repairs": [
                *old["worker_repairs"],
                dict(
                    method=result.get("method", "get_user_nutrition_summary"),
                    pin=pin,
                    qualification_sha256=digest(q / "qualification.json"),
                ),
            ],
        }
        write(dest / "profile.json", meta)
        dest.rename(target)


if lane == "1b-cart":
    package("candidate-nutrition", "candidate-nutrition-cart")
elif lane == "gpt-ingredients":
    package("candidate-cart", "candidate-null-ingredients")
elif lane == "small-bookmark":
    package("candidate-bulk-skip", "candidate-bookmark-skip")
elif lane == "small-bulk":
    package("candidate-medical-skip", "candidate-bulk-skip")
elif lane == "small":
    package("candidate-skip-heldout", "candidate-medical-skip")
elif lane == "gpt":
    package("candidate-cumulative-worker", "candidate-cart")
else:
    package("candidate-cumulative-worker", "candidate-nutrition")
    package("candidate-skip-heldout", "candidate-nutrition-skip")
