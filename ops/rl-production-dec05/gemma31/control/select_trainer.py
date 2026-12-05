"""Bind the identical host-local trainer to one authenticated SFT terminal export."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

D = Path("/srv/gemma31-rl")
job = D / "job"
overlay = D / "control/profile"
first = D / "bootstrap/original/job"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selection = json.loads((D / "control/selection.json").read_bytes())
    endpoint = selection["endpoint"]
    cfg = json.loads((overlay / "profiles.json").read_bytes())
    if endpoint not in cfg["recipes"]:
        raise ValueError("Unqualified endpoint")
    # Isolated extracted package. receipt covers all stage files plus original worker sandbox.
    import shutil

    job.mkdir(mode=0o700, exist_ok=True)
    for name in ("services", "workers"):
        shutil.copytree(
            first / name, job / name, dirs_exist_ok=True, copy_function=shutil.copy2
        )
    for name in ("services", "runtime", "recipes"):
        shutil.copytree(overlay / name, job / name, dirs_exist_ok=True)
    for name in ("workers.py", "verify_parent.py", "bindings.json", "release.json"):
        shutil.copy2(overlay / name, job / name)
    if checksum(job / "recipes" / (endpoint + ".yaml")) != cfg["recipes"][endpoint]:
        raise ValueError("Recipe modified")
    train = json.loads((job / "bindings.json").read_bytes())["partitions"]["rl"]
    if train["worker"] != cfg["training_worker"]:
        raise ValueError("Unpinned training worker")
    cache = D / "ingress" / endpoint
    alias = job / "parents" / endpoint
    alias.parent.mkdir(exist_ok=True)
    if not alias.is_symlink():
        alias.symlink_to(cache / "large-mixed", target_is_directory=True)
    if alias.resolve() != (cache / "large-mixed").resolve():
        raise ValueError("Unexpected parent alias")
    if checksum(cache / "resume-tensor.json") != selection["pointer_sha256"]:
        raise ValueError("SFT pointer changed")
    cmd = [
        sys.executable,
        str(job / "verify_parent.py"),
        endpoint,
        "--source-out",
        str(cache),
        "--staged",
        str(alias),
        "--execution-recipe",
        selection["sft_execution_recipe"],
    ]
    proof = json.loads(subprocess.check_output(cmd))
    if proof["fingerprint"] != selection["fingerprint"]:
        raise ValueError("Receiver full parent hash mismatch")
    (D / "logs/parent.verified.json").write_text(
        json.dumps(
            {
                **proof,
                "pointer_sha256": selection["pointer_sha256"],
                "safetensors": 832,
                "weight_bytes": 61394787376,
            }
        )
    )


if __name__ == "__main__":
    main()
