"""Stage a qualified worker and bind it to the failed trainer’s authentic checkpoint."""

from copy import deepcopy
from hashlib import sha256
import json
import os
import shlex
import sys
from controller import BASE, D, pair, put, read, remote, save, utc, production_profile

lane = sys.argv[1] if len(sys.argv) == 2 else "1b"
directory, profile_name = {
    "1b": ("nutrition-recovery", "candidate-nutrition"),
    "small": ("small-native-failure", "candidate-medical-skip"),
    "1b-cart": ("1b-cart-recovery", "candidate-nutrition-cart"),
    "small-bookmark": ("small-bookmark-recovery", "candidate-bookmark-skip"),
    "small-bulk": ("small-bulk-beds", "candidate-bulk-skip"),
    "gpt-ingredients": ("gpt-ingredient-recovery", "candidate-null-ingredients"),
    "gpt": ("gpt-native-failure", "candidate-cart"),
}[lane]
expected_step = 8 if lane == "gpt-ingredients" else 1
if lane == "gpt-ingredients":
    lane = "gpt"
elif lane == "1b-cart":
    lane = "1b"
elif lane in ("small-bulk", "small-bookmark"):
    lane = "small"
q = D / "overnight" / directory
name = read(D / lane / "selection.json")["endpoint"]
current = read(production_profile(lane) / "profile.json")
profile = D / profile_name
target = read(profile / "profile.json")
qual = read(q / "qualification.json")
dest = f"{BASE}/{directory}/next"
skip = lane == "small"
heldout_flag = "--skip-heldout-evaluations" if skip else "--defer-initial-evaluation"
assert (target.get("heldout_evaluations") == "skipped_by_user") == skip
python = "/srv/distillation/trainer/.venv/bin/python"
job = BASE + "/job"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def canonical(v):
    return sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


assert (
    current["training_worker"] in qual["old_pins"]
    and target["training_worker"] == qual["candidate_pin"]
)
assert (
    current["release"] == target["release"]
    and current["evaluation_worker"] == target["evaluation_worker"]
)
raw = (profile / "profile.tgz").read_bytes()
assert sha256(raw).hexdigest() == target["archive_sha256"]


def stage(r):
    remote(lane, r, "install -m 0700 -d " + dest)
    put(lane, r, dest + "/profile.tgz", raw)
    recipe = f"recipes/{name}.yaml"
    candidate = job + "/recipes/" + name + ".worker-repair.yaml"
    prog = "from pathlib import Path\nfrom genealogy_artifacts.posttrain_recipe import read_posttrain_recipe\nimport json,sys\nprint(json.dumps([read_posttrain_recipe(Path(p)).digest for p in sys.argv[1:]]))\n"
    put(lane, r, dest + "/digests.py", prog.encode())
    cmd = f"""set -eu
cd {dest}; umask 077
echo '{target["archive_sha256"]}  profile.tgz' | sha256sum --quiet -c -
mkdir -p profile; tar xzf profile.tgz -C profile; cd profile; sha256sum --quiet -c SHA256SUMS
ln -sfn {job}/parents parents
cp {recipe} {candidate}
export PYTHONPATH=$PWD/runtime CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
{python} runtime/scripts/launch_envscaler.py run {recipe} --release {target["release"]} --student gemma-31b --node-local-output --optimizer-placement cpu {heldout_flag} --validate >../validate.log 2>&1
{python} ../digests.py {job}/{recipe} {candidate} >../digest.log
tail -1 ../digest.log"""
    return json.loads(remote(lane, r, cmd, timeout=180).splitlines()[-1])


oldnew = pair(stage)
assert oldnew[0] == oldnew[1]
src = read(q / "parent-native.json")
state = deepcopy(src)
contract = state["contract"]
assert (
    src["stage"] == 0
    and src["step"] == read(q / "failure-boundary.json")["restorable_step"] == expected_step
    and src["tag"] == read(q / "failure-boundary.json")["tag"]
)
assert contract["recipe"] == state["report"]["recipe_sha256"] == oldnew[0][0]
assert contract["rl_release"] == current["release"] and (
    (contract.get("heldout_evaluations") == "skipped_by_user")
    if skip
    else contract["deferred_initial_evaluation"]
)
assert set(contract["environment_workers"]) == {
    f"http://127.0.0.1:{p}" for p in range(18869, 18874)
}
for addr, info in contract["environment_workers"].items():
    if addr.endswith(":18870"):
        assert canonical(info) == target["evaluation_worker"]
        continue
    assert canonical(info) == current["training_worker"]
    info["bundle"]["environments.json"] = qual["environment_sha256"]
    assert canonical(info) == target["training_worker"]
contract["recipe"] = state["report"]["recipe_sha256"] = oldnew[0][1]
assert {k: v for k, v in state.items() if k not in ("contract", "report")} == {
    k: v for k, v in src.items() if k not in ("contract", "report")
}
assert {k: v for k, v in state["report"].items() if k != "recipe_sha256"} == {
    k: v for k, v in src["report"].items() if k != "recipe_sha256"
}
history = state["report"]["stages"]["envscaler"]["steps"]
assert [row["step"] for row in history] == list(range(1, expected_step + 1))
if expected_step == 8:
    midpoint = read(D / lane / "portable-8.json")
    assert midpoint["tag"] == src["tag"] and midpoint["all_bytes_rehashed"]
    assert midpoint["portable"] == src["report"]["intermediate_exports"]
    assert read(D / lane / "published-8.json")["fingerprint"] in midpoint["portable"].values()

assert {
    k: v for k, v in contract.items() if k not in ("recipe", "environment_workers")
} == {
    k: v
    for k, v in src["contract"].items()
    if k not in ("recipe", "environment_workers")
}
save(q / "next-native.json", state)
owners = []
for i in range(2):
    owner = read(q / f"owner-{i}.json")
    assert owner["recipe"] == oldnew[0][0]
    save(q / f"next-owner-{i}.json", {**owner, "recipe": oldnew[0][1]})
    owners.append(owner)
assert owners[0]["run_id"] == owners[1]["run_id"]
plan = dict(
    source_tag=state["tag"],
    step=expected_step,
    prior_release=current["release"],
    candidate_release=target["release"],
    run_id=owners[0]["run_id"],
    owner_before=[digest(q / f"owner-{i}.json") for i in range(2)],
    digest_before=digest(q / "parent-native.json"),
    digest_after=digest(q / "next-native.json"),
    prior_recipe=oldnew[0][0],
    next_recipe=oldnew[0][1],
    host_shard_sizes=[
        {n: state["checkpoint_files"][n]["bytes"] for n in ns}
        for ns in state["checkpoint_files_by_host"]
    ],
    training_worker=target["training_worker"],
    evaluation_worker=target["evaluation_worker"],
    archive_sha256=target["archive_sha256"],
    numerical_release_unchanged=True,
    train_and_eval_manifests_unchanged=True,
    recovery_shards=48,
    preserved_history_steps=expected_step,
)
if expected_step == 8:
    plan["original_portable"] = midpoint["portable"]
save(q / "transition.json", plan)
switch = (
    (D / "qualification-tp-recovery/host_switch.py")
    .read_text()
    .replace('root / "qualification-tp-recovery"', f'root / "{directory}"')
    .replace('q / "before-draw2-recovery"', f'q / "before-{directory}"')
    .replace('stage = "gemma-31b-large-250m-each"', f"stage = {name!r}")
)


def finish(r):
    for f in ("next-native.json", f"next-owner-{r}.json", "transition.json"):
        put(lane, r, dest + "/" + f, (q / f).read_bytes())
    put(lane, r, dest + "/host_switch.py", switch.encode())
    put(
        lane,
        r,
        dest + "/check_staged_template.py",
        (D / "control/check_staged_template.py").read_bytes(),
    )


pair(finish)
save(q / "staged.json", dict(utc=utc(), hosts=oldnew, **plan))
