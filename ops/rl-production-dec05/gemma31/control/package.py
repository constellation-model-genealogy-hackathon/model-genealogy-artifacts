"""Seal the H100 training and original evaluation inputs for both Richmond pairs."""

import gzip, hashlib, io, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
import yaml
from types import SimpleNamespace

D = Path(__file__).resolve().parents[1]
R = D.parents[1]
source = D / "source"
sys.path.insert(0, str(source))
from scripts.launch_envscaler import CONTENTS
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
from genealogy_artifacts.posttrain_data import stage_batches


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, indent=2) + "\n")


out = D / "profile"
out.mkdir(exist_ok=True)
if subprocess.check_output(["git", "status", "--porcelain"], cwd=source).strip():
    raise ValueError("Runtime source has uncommitted changes")
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=source, text=True
).strip()
raw = subprocess.check_output(["git", "archive", commit, "--", *CONTENTS], cwd=source)
rt = out / "runtime"
rt.mkdir(exist_ok=True)
inventory = {}
with tarfile.open(fileobj=io.BytesIO(raw)) as t:
    for item in t:
        if item.isfile():
            p = rt / item.name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(t.extractfile(item).read())
            inventory[item.name] = sha(p)
manifest = json.dumps({"commit": commit, "files": inventory}, sort_keys=True).encode()
(rt / "rl-release.json").write_bytes(manifest)
release = sha(rt / "rl-release.json")
write(out / "release.json", {"commit": commit, "release": release})
old = R / "outputs/gemma31-1b-rl-dec05/job"
corrected = R / "outputs/rl-16-dec05-finland/trainer-packet-two-repairs/job"
shutil.copytree(old / "workers", out / "workers", dirs_exist_ok=True)
shutil.copy2(corrected / "workers.py", out / "workers.py")
shutil.copy2(old / "verify_parent.py", out / "verify_parent.py")
shutil.copytree(
    corrected / "services/rl-bundle", out / "services/rl-bundle", dirs_exist_ok=True
)
newpin = "71073952a5f6f454c71de679b798053252eeb22b50ce1257768adef1e3cb7186"
evalpin = "44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773"
recipes = out / "recipes"
recipes.mkdir(exist_ok=True)
canonical = R / "outputs/rl-16-dec05"
index = json.loads((old / "bindings.json").read_bytes())
index["parents"] = [p for p in index["parents"] if p["student"] == "gemma-31b"]
index["release"] = release
index["partitions"]["rl"]["worker"] = newpin
profiles = {}
controls = {}
for b in index["parents"]:
    endpoint = b["id"]
    path = recipes / (endpoint + ".yaml")
    baseline = yaml.safe_load((canonical / "recipes" / path.name).read_bytes())
    # Real H100 full-context TP2 graph has 1.09 GB of KV per row, excluding prefill.
    config = baseline
    config["model"]["replicated_initializer"] = True
    config["datasets"]["rl"]["worker_sha256"] = newpin
    config["datasets"]["rl"]["replica_urls"] = [
        f"http://127.0.0.1:{i}" for i in (18871, 18872, 18873)
    ]
    step = config["stages"][0]
    step.update(agent_rollout_batch_size=8, rollout_session_batch_size=8)
    assert config["datasets"]["evaluation"]["worker_sha256"] == evalpin
    assert tuple(
        step[k]
        for k in (
            "steps",
            "checkpoint_every",
            "export_at",
            "batch_size",
            "samples_per_prompt",
            "context",
            "update_epochs",
        )
    ) == (16, 8, [8], 32, 8, 16384, 1)
    assert (
        step["rollout_tensor_parallel_size"] == 2
        and step["rollout_backend"] == "tensor_parallel_envscaler"
    )
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    checkenv = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(rt)}
    with (D / "validation.log").open("a") as log:
        subprocess.run(
            [
                sys.executable,
                str(rt / "scripts/launch_envscaler.py"),
                "run",
                str(path),
                "--student",
                "gemma-31b",
                "--release",
                release,
                "--validate",
                "--defer-initial-evaluation",
            ],
            stdout=log,
            stderr=log,
            env=checkenv,
            check=True,
        )
    cfg = read_posttrain_recipe(path)
    data = json.loads((old / "workers/rl.json").read_bytes())
    draws = [
        [item["task_id"] for _, item in rows]
        for rows in stage_batches(cfg.stages[0], {"rl": data}, cfg.seed)
    ]
    drawsha = hashlib.sha256(
        json.dumps(draws, separators=(",", ":")).encode()
    ).hexdigest()
    controls[endpoint] = {
        "reset_prompts": sum(map(len, draws)),
        "draw_sha256": drawsha,
        "ordinary_recipe_digest": cfg.digest,
    }
    profiles[endpoint] = b["yaml_sha256"] = sha(path)
write(out / "bindings.json", index)
write(
    out / "profiles.json",
    {
        "recipes": profiles,
        "training_worker": newpin,
        "evaluation_worker": evalpin,
        "release": release,
        "validation": controls,
    },
)
files = [
    p
    for p in sorted(out.rglob("*"))
    if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
]
(out / "SHA256SUMS").write_text(
    "".join(sha(p) + "  " + str(p.relative_to(out)) + "\n" for p in files)
)
with (
    (D / "profile.tgz").open("wb") as fd,
    gzip.GzipFile(fileobj=fd, mtime=0, filename="") as gz,
    tarfile.open(fileobj=gz, mode="w|") as t,
):
    for p in [*files, out / "SHA256SUMS"]:
        raw = p.read_bytes()
        e = tarfile.TarInfo(str(p.relative_to(out)))
        e.size = len(raw)
        e.mode = 0o600
        t.addfile(e, io.BytesIO(raw))
write(
    D / "profile.json",
    {
        "archive_sha256": sha(D / "profile.tgz"),
        "release": release,
        "commit": commit,
        "recipes": profiles,
        "bytes": (D / "profile.tgz").stat().st_size,
    },
)
