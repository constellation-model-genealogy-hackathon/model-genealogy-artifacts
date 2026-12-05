"""Seal the one-file observation correction with the three existing 31B production bindings."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

D = Path(__file__).resolve().parents[1]
BASE = D / "selected-worker-cb48c80f"
TARGET = D / "candidate-turn-close-106"
SOURCE = D / "template-source"
PATH = "genealogy_artifacts/posttrain_rollouts.py"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, record):
    p.write_text(json.dumps(record, indent=2) + "\n")


def seal():
    old = read(BASE / "profile.json")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True
    ).strip()
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", old["commit"], commit], cwd=SOURCE, text=True
    ).splitlines()
    audit = D / "handoff/parent-template/31b-1b-corrected.json"
    proof = read(audit)
    if changed != [PATH] or proof["runtime_commit"] != commit or proof["stops"] != [1]:
        raise ValueError(
            "The source must match the audited single-file runtime correction"
        )
    if (
        not all(x.get("matches_full_template") for x in proof["observation_splice"])
        or len(proof["turn_controls"]) != 6
    ):
        raise ValueError("Missing trained-parent template controls")
    if TARGET.exists():
        current = read(TARGET / "profile.json")
        if current["commit"] != commit or current["archive_sha256"] != sha(
            TARGET / "profile.tgz"
        ):
            raise ValueError("Conflicting sealed template runtime")
        return current
    with TemporaryDirectory(dir=D) as tmp:
        loc = Path(tmp) / "candidate"
        p = loc / "profile"
        shutil.copytree(
            BASE / "profile", p, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        rt = p / "runtime"
        if sha(rt / "rl-release.json") != old["release"]:
            raise ValueError("Source release checksum mismatch")
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=p, check=True)
        new = subprocess.check_output(["git", "show", commit + ":" + PATH], cwd=SOURCE)
        (rt / PATH).write_bytes(new)
        manifest = read(rt / "rl-release.json")
        manifest["commit"] = commit
        manifest["files"][PATH] = sha(rt / PATH)
        assert all(sha(rt / n) == h for n, h in manifest["files"].items())
        (rt / "rl-release.json").write_bytes(
            json.dumps(manifest, sort_keys=True).encode()
        )
        release = sha(rt / "rl-release.json")
        write(p / "release.json", dict(commit=commit, release=release))
        for n in ("profiles.json", "bindings.json"):
            cfg = read(p / n)
            cfg["release"] = release
            if n == "bindings.json":
                cfg["commit"] = commit
            write(p / n, cfg)
        validated = {}
        for endpoint, digest in old["recipes"].items():
            recipe = p / "recipes" / (endpoint + ".yaml")
            assert sha(recipe) == digest
            subprocess.run(
                [
                    sys.executable,
                    str(rt / "scripts/launch_envscaler.py"),
                    "run",
                    str(recipe),
                    "--student",
                    "gemma-31b",
                    "--release",
                    release,
                    "--defer-initial-evaluation",
                    "--validate",
                ],
                cwd=p,
                check=True,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONPATH": str(rt),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdout=subprocess.DEVNULL,
            )
            validated[endpoint] = dict(yaml_sha256=digest, ordinary_cli_exit=0)
        paths = sorted(
            f for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS"
        )
        (p / "SHA256SUMS").write_text(
            "".join(f"{sha(f)}  {f.relative_to(p)}\n" for f in paths)
        )
        with (
            (loc / "profile.tgz").open("wb") as output,
            gzip.GzipFile(fileobj=output, filename="", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w|") as tar,
        ):
            for f in [*paths, p / "SHA256SUMS"]:
                with f.open("rb") as stream:
                    info = tarfile.TarInfo(str(f.relative_to(p)))
                    info.mode = 0o600
                    info.size = f.stat().st_size
                    tar.addfile(info, stream)
        record = {
            **old,
            "commit": commit,
            "release": release,
            "archive_sha256": sha(loc / "profile.tgz"),
            "bytes": (loc / "profile.tgz").stat().st_size,
            "validated": validated,
            "prior_archive_sha256": old["archive_sha256"],
            "prior_release": old["release"],
            "trained_parent_splice_audit_sha256": sha(audit),
            "changed_runtime_paths": changed,
        }
        write(loc / "profile.json", record)
        loc.rename(TARGET)
    return record


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(seal()))
