"""Seal the future-only trainer on the last qualified 31B training worker and recipes."""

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

D = Path(__file__).resolve().parents[1]
prior = D / "candidate-cumulative-worker"
source = D / "native-tool-source"
out = D / "candidate-skip-heldout"
policy = D.parent / "rl-deadline-dec05/future-heldout-policy.json"
authority = "462dac764a382a288ab7ccf03ad0013eadd33cdc66f86b5366068e17f7959395"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.write_text(json.dumps(value, indent=2) + "\n")


os.umask(0o077)
assert digest(policy) == authority
old = read(prior / "profile.json")
assert digest(prior / "profile.tgz") == old["archive_sha256"]
subprocess.run(
    ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=prior / "profile", check=True
)
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=source, text=True
).strip()
changes = subprocess.check_output(
    ["git", "diff", "--name-only", old["commit"], commit], cwd=source, text=True
).splitlines()
assert sorted(changes) == [
    "genealogy_artifacts/posttrain.py",
    "genealogy_artifacts/posttrain_zero3.py",
    "scripts/launch_envscaler.py",
]
with TemporaryDirectory(dir=D) as tmp:
    dest = Path(tmp) / "sealed"
    p = dest / "profile"
    shutil.copytree(
        prior / "profile", p, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    rt = p / "runtime"
    manifest = rt / "rl-release.json"
    data = read(manifest)
    assert data["commit"] == old["commit"] and digest(manifest) == old["release"]
    for path in changes:
        shutil.copyfile(source / path, rt / path)
        data["files"][path] = digest(rt / path)
    assert all(digest(rt / k) == v for k, v in data["files"].items())
    data["commit"] = commit
    manifest.write_bytes(json.dumps(data, sort_keys=True).encode())
    release = digest(manifest)
    write(p / "release.json", dict(commit=commit, release=release))
    bindings = read(p / "bindings.json")
    bindings.update(commit=commit, release=release)
    write(p / "bindings.json", bindings)
    prof = read(p / "profiles.json")
    prof.update(
        release=release,
        heldout_evaluations="skipped_by_user",
        evaluation_policy_sha256=authority,
    )
    write(p / "profiles.json", prof)

    def validate(item):
        name, yaml_sha = item
        recipe = p / "recipes" / (name + ".yaml")
        assert digest(recipe) == yaml_sha
        result = subprocess.run(
            [
                sys.executable,
                str(rt / "scripts/launch_envscaler.py"),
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
            capture_output=True,
            env={
                **os.environ,
                "PYTHONPATH": str(rt),
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
            },
        )
        (D / "future-heldout" / (name + ".log")).write_bytes(
            result.stdout + result.stderr
        )
        result.check_returncode()
        normalized = next(
            json.loads(line)["recipe"]
            for line in result.stdout.splitlines()
            if line.startswith(b"{") and "recipe" in json.loads(line)
        )
        # The recipe digest includes resolved paths. Compare both runtimes on this exact path.
        original_rt = prior / "profile/runtime"
        original = subprocess.run(
            [
                sys.executable,
                str(original_rt / "scripts/launch_envscaler.py"),
                "run",
                str(recipe),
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
            capture_output=True,
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": str(original_rt),
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
            },
        )
        original_digest = next(
            json.loads(line)["recipe"]
            for line in original.stdout.splitlines()
            if line.startswith(b"{") and "recipe" in json.loads(line)
        )
        assert normalized == original_digest
        return name, dict(
            yaml_sha256=yaml_sha, normalized_recipe=normalized, ordinary_cli_exit=0
        )

    with ThreadPoolExecutor(max_workers=3) as ex:
        validated = dict(ex.map(validate, old["recipes"].items()))
    files = sorted(f for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (p / "SHA256SUMS").write_text(
        "".join(f"{digest(f)}  {f.relative_to(p)}\n" for f in files)
    )
    with tarfile.open(dest / "profile.tgz", "w:gz") as archive:
        for f in [*files, p / "SHA256SUMS"]:
            archive.add(f, arcname=str(f.relative_to(p)))
    write(
        dest / "profile.json",
        {
            **old,
            "commit": commit,
            "release": release,
            "archive_sha256": digest(dest / "profile.tgz"),
            "bytes": (dest / "profile.tgz").stat().st_size,
            "prior_release": old["release"],
            "prior_archive_sha256": old["archive_sha256"],
            "validated": validated,
            "heldout_evaluations": "skipped_by_user",
            "evaluation_policy_sha256": authority,
            "changed_runtime_paths": changes,
        },
    )
    dest.rename(out)
print(json.dumps(dict(release=release, commit=commit, validated=validated)))
