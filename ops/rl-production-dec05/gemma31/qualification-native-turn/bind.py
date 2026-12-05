"""Seal the native-tool-turn release and verify each 31B recipe against its immediate predecessor."""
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

base = Path(__file__).resolve().parent.parent
prior = base / "candidate-turn-close-106"
target = base / "candidate-native-tool-turn-incident"
repair = base.parent / "rl-16-dec05-france/recovery/incident-location"
qual = json.loads((repair/"qualification.json").read_bytes())
assert (qual["matching_responses"], qual["matching_terminal_rewards"], qual["reproduced_errors"], qual["all_correct_followups"]) == (300,50,50,True)
old_worker, new_worker = qual["source"], qual["new_train_worker"]
source = base / "native-tool-source"
old = json.loads((prior / "profile.json").read_bytes())
paths = {"genealogy_artifacts/" + name + ".py" for name in (
    "posttrain_rollouts", "posttrain_recipe", "posttrain_zero3", "posttrain_expert_rollout",
)}
def digest(file):
    return sha256(file.read_bytes()).hexdigest()
def write(file, data):
    file.write_text(json.dumps(data, indent=2)+"\n")
def git(*args):
    return subprocess.check_output(["git", *args], cwd=source).decode().strip()

os.umask(0o077)
commit = git("rev-parse", "HEAD")
assert set(git("diff", "--name-only", old["commit"], commit).splitlines()) == paths
assert not git("status", "--porcelain")
subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=prior/"profile", check=True)
with TemporaryDirectory(dir=base) as work:
    dest = Path(work) / "package"
    dest.mkdir()
    p = dest / "profile"
    shutil.copytree(prior/"profile", p, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    rt = p / "runtime"
    manifest = json.loads((rt/"rl-release.json").read_bytes())
    assert manifest["commit"] == old["commit"] and digest(rt/"rl-release.json") == old["release"]
    manifest["commit"] = commit
    for path in paths:
        shutil.copyfile(source/path, rt/path)
        manifest["files"][path] = digest(rt/path)
    assert all(digest(rt/k) == v for k,v in manifest["files"].items())
    (rt/"rl-release.json").write_bytes(json.dumps(manifest, sort_keys=True).encode())
    release = digest(rt/"rl-release.json")
    write(p/"release.json", dict(commit=commit, release=release))
    binding = json.loads((p/"bindings.json").read_bytes())
    profiles = json.loads((p/"profiles.json").read_bytes())
    assert binding["partitions"]["rl"]["worker"] == profiles["training_worker"] == old_worker
    assert binding["partitions"]["evaluation"]["worker"] == qual["unchanged_eval_worker"]
    env = p / "services/rl-bundle/environments.json"
    assert digest(env) == "651f40e1a5291ec16699600589e72074fde606b2aecde16648b8bbd16ddc3d0a"
    assert digest(p/"services/rl-bundle/tasks.json") == qual["training_task_manifest_sha256"]
    shutil.copyfile(repair/"rl-bundle/environments.json",env)
    assert digest(env) == qual["package_env_sha256"]
    adapter = p / "workers.py"
    text = adapter.read_text()
    assert text.count(old_worker) == 1
    adapter.write_text(text.replace(old_worker, new_worker))
    binding["partitions"]["rl"]["worker"] = profiles["training_worker"] = new_worker
    checked, recipes = {}, {}
    for row in binding["parents"]:
        endpoint = row["id"]
        recipe = p / row["recipe"]
        assert digest(recipe) == old["recipes"][endpoint] == row["yaml_sha256"]
        original = recipe.read_text()
        anchor = "  rollout_backend: tensor_parallel_envscaler\n"
        assert original.count(anchor) == 1 and original.count(old_worker) == 1
        recipe.write_text(original.replace(anchor, anchor + "  rollout_action_format: gemma_native_tool_turn_json\n").replace(old_worker, new_worker))
        selected = yaml.safe_load(recipe.read_bytes())
        assert selected["stages"][0].pop("rollout_action_format") == "gemma_native_tool_turn_json"
        assert selected["datasets"]["rl"]["worker_sha256"] == new_worker
        selected["datasets"]["rl"]["worker_sha256"] = old_worker
        assert selected == yaml.safe_load(original)
        row["execution"]["action_format"] = "gemma_native_tool_turn_json"
        row["yaml_sha256"] = recipes[endpoint] = digest(recipe)
        proc = subprocess.run(
            [sys.executable, str(rt/"scripts/launch_envscaler.py"), "run", str(recipe),
             "--release", release, "--student", "gemma-31b", "--optimizer-placement", "cpu",
             "--node-local-output", "--defer-initial-evaluation", "--validate"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES":"", "PYTHONPATH":str(rt), "PYTHONDONTWRITEBYTECODE":"1"},
            capture_output=True,
        )
        (base/"qualification-native-turn"/(endpoint+"-cli.log")).write_bytes(proc.stdout + proc.stderr)
        proc.check_returncode()
        cli = next(json.loads(line)["recipe"] for line in proc.stdout.splitlines() if line.startswith(b"{") and "recipe" in json.loads(line))
        checked[endpoint] = dict(yaml_sha256=digest(recipe), prior_yaml_sha256=old["recipes"][endpoint],
                                 ordinary_cli_exit=0, normalized_recipe=cli)
    profiles.update(recipes=recipes, release=release)
    binding.update(commit=commit, release=release)
    write(p/"profiles.json", profiles)
    write(p/"bindings.json", binding)
    files = sorted(f for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (p/"SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(p)}\n" for f in files))
    with tarfile.open(dest/"profile.tgz", "w:gz") as archive:
        for f in [*files, p/"SHA256SUMS"]:
            archive.add(f, arcname=str(f.relative_to(p)))
    write(dest/"profile.json", dict(
        **{**old, "archive_sha256":digest(dest/"profile.tgz"), "bytes":(dest/"profile.tgz").stat().st_size,
           "commit":commit, "release":release, "recipes":recipes, "validated":checked,
           "prior_archive_sha256":old["archive_sha256"], "prior_release":old["release"],
           "training_worker":new_worker, "worker_qualification_sha256":digest(repair/"qualification.json"),
           "changed_runtime_paths":sorted(paths), "rollout_action_format":"gemma_native_tool_turn_json"},
    ))
    dest.rename(target)
print(json.dumps(dict(commit=commit, release=release, recipes=checked)))
