"""Select the sealed evaluation policy after staging and before the first trainer process."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from hashlib import sha256

base = Path("/srv/gemma31-rl")
expected, digest, release, rank = sys.argv[1:]
endpoint = "gemma-31b-large-50m-each"
control = base / "control"
job = base / "job"
next_profile = control / "future-heldout-profile"


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def replace(original, dest):
    if dest.is_file() and checksum(original) == checksum(dest):
        return
    tmp = dest.with_name(dest.name + ".skip-policy-partial")
    shutil.copyfile(original, tmp)
    tmp.chmod(original.stat().st_mode & 0o777)
    os.replace(tmp, dest)


def require_fresh():
    assert read(control / "selection.json")["endpoint"] == endpoint
    for path in (
        base / "store/runs" / endpoint,
        base / "store/runs" / (endpoint + ".zero3-host-1"),
    ):
        assert (
            not (path / ".zero3-run.json").exists()
            and not (path / "resume-zero3.json").exists()
        )
    assert (
        subprocess.check_output(
            ["systemctl", "show", "gemma31-rl-trainer", "-p", "LoadState", "--value"],
            text=True,
        ).strip()
        == "not-found"
    )


require_fresh()
assert (
    subprocess.check_output(
        ["systemctl", "show", "gemma31-rl-stage", "-p", "SubState", "--value"],
        text=True,
    ).strip()
    == "exited"
)
assert (base / "logs/stage.exit").read_text().strip() == "0"
assert (base / "logs/stage.ready").is_file()
assert checksum(control / "future-heldout-profile.tgz") == digest
subprocess.run(
    ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=next_profile, check=True
)
profiles = read(next_profile / "profiles.json")
assert (
    profiles["release"] == release
    and profiles["heldout_evaluations"] == "skipped_by_user"
)
assert read(job / "release.json")["release"] in (expected, release)
old_parent = read(base / "logs/parent.verified.json")
assert old_parent["fingerprint"] == read(control / "selection.json")["fingerprint"]
workers = read(base / "logs/workers.verified.json")["workers"]
assert len(workers) == 5 and all(w["closes"] == 1 for w in workers)
# Only source and runtime release metadata differ. The caller keeps every staged worker and weight.
changed = (
    "runtime/genealogy_artifacts/posttrain.py",
    "runtime/genealogy_artifacts/posttrain_zero3.py",
    "runtime/scripts/launch_envscaler.py",
    "runtime/rl-release.json",
    "release.json",
    "bindings.json",
)
for filename in changed:
    replace(next_profile / filename, job / filename)
    replace(next_profile / filename, control / "profile" / filename)
for filename in ("profiles.json", "SHA256SUMS"):
    replace(next_profile / filename, control / "profile" / filename)
subprocess.run(
    ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=control / "profile", check=True
)
manifest = read(job / "runtime/rl-release.json")
assert checksum(job / "runtime/rl-release.json") == release
assert all(
    checksum(job / "runtime" / name) == value
    for name, value in manifest["files"].items()
)
recipe = job / "recipes" / (endpoint + ".yaml")
assert checksum(recipe) == profiles["recipes"][endpoint]
for part in ("rl", "evaluation"):
    binding = read(job / "bindings.json")["partitions"][part]
    assert checksum(job / "workers" / (part + ".json")) == binding["manifest"]
    assert (
        binding["worker"]
        == profiles["training_worker" if part == "rl" else "evaluation_worker"]
    )
python = "/srv/distillation/trainer/.venv/bin/python"
subprocess.run(
    [python, str(control / "check_staged_template.py")],
    cwd=base,
    check=True,
    stdout=sys.stderr,
)
assert read(base / "logs/template.verified.json")["release"] == release
env = {**os.environ, "PYTHONPATH": str(job / "runtime")}
result = subprocess.run(
    [
        python,
        str(job / "runtime/scripts/launch_envscaler.py"),
        "run",
        str(recipe),
        "--release",
        release,
        "--student",
        "gemma-31b",
        "--optimizer-placement",
        "cpu",
        "--node-local-output",
        "--skip-heldout-evaluations",
        "--validate",
    ],
    env=env,
    check=True,
    capture_output=True,
)
(base / "logs/skip-heldout-validation.log").write_bytes(result.stdout + result.stderr)
cli = next(
    json.loads(l)
    for l in result.stdout.splitlines()
    if l.startswith(b"{") and json.loads(l).get("event") == "envscaler_launch"
)
replace(control / "train-future.sh", control / "train.sh")
assert "--skip-heldout-evaluations" in (control / "train.sh").read_text()
require_fresh()
print(
    json.dumps(
        dict(
            rank=int(rank),
            release=release,
            archive_sha256=digest,
            recipe_sha256=checksum(recipe),
            normalized_recipe=cli["recipe"],
            parent=old_parent["fingerprint"],
            training_worker=profiles["training_worker"],
            evaluation_worker=profiles["evaluation_worker"],
            workers=len(workers),
            runtime_files=len(manifest["files"]),
            trainer="not-found",
            heldout_evaluations="skipped_by_user",
            ordinary_validation="passed",
        )
    )
)
