"""Stage the three approved Richmond recipes under a stable, independently verified directory."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

D = Path(__file__).resolve().parents[1]
R = D.parents[1]
candidate = D / "inactive-worker-cb48c80f"
target = D / "selected-worker-cb48c80f"
approval = R / "outputs/rl-deadline-dec05/gemma-gpt-timestamp-approval.json"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stage():
    request = read(approval)
    receipt = read(candidate / "staged.json")
    former = read(D / "profile.json")
    archive = candidate / "profile.tgz"
    if (
        request["scope"]["gemma31"] != 3
        or request["training_worker"] != receipt["training_worker"]
    ):
        raise ValueError("Wrong Gemma production worker approval")
    if (
        request["evaluation_worker"],
        request["qualification_sha256"],
        request["clock_qualification_sha256"],
    ) != (
        receipt["evaluation_worker"],
        receipt["source_control_sha256"],
        receipt["source_clock_control_sha256"],
    ):
        raise ValueError("Approval and qualified worker disagree")
    if (
        former["archive_sha256"] != receipt["source_profile_sha256"]
        or checksum(archive) != receipt["candidate_profile_sha256"]
    ):
        raise ValueError("Profile lineage mismatch")
    if target.exists():
        current = read(target / "profile.json")
        if current["archive_sha256"] != checksum(target / "profile.tgz") or current[
            "approval_sha256"
        ] != checksum(approval):
            raise ValueError("Conflicting selected profile")
        return current
    with TemporaryDirectory(dir=D) as tmp:
        staged = Path(tmp) / "selected"
        profile = staged / "profile"
        profile.mkdir(parents=True, mode=0o700)
        os.link(archive, staged / "profile.tgz")
        with tarfile.open(archive) as bundle:
            bundle.extractall(profile, filter="data")
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=profile, check=True
        )
        assert (
            checksum(profile / "runtime/rl-release.json")
            == former["release"]
            == receipt["runtime_release"]
        )
        records = {}
        for endpoint, expected in receipt["recipes"].items():
            path = profile / "recipes" / (endpoint + ".yaml")
            assert checksum(path) == expected
            result = subprocess.run(
                [
                    sys.executable,
                    str(profile / "runtime/scripts/launch_envscaler.py"),
                    "run",
                    str(path),
                    "--student",
                    "gemma-31b",
                    "--release",
                    former["release"],
                    "--defer-initial-evaluation",
                    "--validate",
                ],
                check=True,
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONPATH": str(profile / "runtime"),
                },
            )
            # Normalized recipe digests contain the absolute model/worker paths. The
            # durable selection binds exact YAML bytes and the pinned serving contract.
            records[endpoint] = dict(
                ordinary_cli_exit=result.returncode, yaml_sha256=expected
            )
        selected = {
            **former,
            "archive_sha256": checksum(archive),
            "bytes": archive.stat().st_size,
            "recipes": receipt["recipes"],
            "training_worker": receipt["training_worker"],
            "evaluation_worker": receipt["evaluation_worker"],
            "approval_sha256": checksum(approval),
            "prior_archive_sha256": former["archive_sha256"],
            "validated": records,
        }
        (staged / "profile.json").write_text(json.dumps(selected, indent=2) + "\n")
        (staged / "approval.json").write_bytes(approval.read_bytes())
        staged.rename(target)
        return selected


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(stage(), indent=2))
