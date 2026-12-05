"""Verify the observed EnvScaler nutrition-summary date failure on the native worker."""

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import ast
import json
import os
import shutil
import sys
import tempfile

q = Path(__file__).resolve().parent
D = q.parents[1]
services = D.parent / "gemma31-1b-rl-dec05/job/services"
sys.path.insert(0, str(services))
from worker import Sandbox

sys.path.insert(0, str(D / "native-tool-source"))
from genealogy_artifacts.posttrain_data import stage_batches
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe

os.umask(0o077)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def isolate(name):
    return D / name / "profile/services/rl-bundle"


original = isolate("candidate-tp-recovery")
prior = isolate("candidate-cumulative-worker")
candidate = q / "rl-bundle"
candidate.mkdir(exist_ok=True)
eid = "env_191_rl"
key = "env_class_code"
method = "get_user_nutrition_summary"
env = read(prior / "environments.json")
model = env[eid][key]
f = next(
    n
    for n in ast.walk(ast.parse(model))
    if isinstance(n, ast.FunctionDef) and n.name == method
)
lines = model.splitlines(keepends=True)
part = "".join(lines[f.lineno - 1 : f.end_lineno])
assert part.count("datetime.fromisoformat(") == 3
helper = """        from datetime import timezone

        def timestamp(value):
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)

"""
marker = "        # Parse and validate dates"
assert part.count(marker) == 1
part = part.replace("datetime.fromisoformat(", "timestamp(").replace(
    marker, helper + marker
)
env[eid][key] = "".join(lines[: f.lineno - 1]) + part + "".join(lines[f.end_lineno :])
(candidate / "environments.json").write_text(
    json.dumps(env, ensure_ascii=False, separators=(",", ":")) + "\n"
)
if not (candidate / "tasks.json").exists():
    os.link(prior / "tasks.json", candidate / "tasks.json")
assert all(
    digest(path / "tasks.json") == digest(original / "tasks.json")
    for path in (prior, candidate)
)
tasks = [t for t in read(prior / "tasks.json") if t["env_id"] == eid]
panel = {t["task_id"] for t in tasks}
exposure = {}
for lane, name, profile in (
    ("1b", "250", "candidate-tp-recovery"),
    ("small", "50", "candidate-skip-heldout"),
    ("gpt", "100", "candidate-cumulative-worker"),
):
    base = D / profile / "profile"
    recipe = read_posttrain_recipe(
        base / "recipes" / f"gemma-31b-large-{name}m-each.yaml"
    )
    roster = read(base / "workers/rl.json")
    exposure[lane] = {
        str(i): [
            sha256(r["task_id"].encode()).hexdigest()
            for _, r in batch
            if r["task_id"] in panel
        ]
        for i, batch in enumerate(
            stage_batches(recipe.stages[0], {"rl": roster}, recipe.seed), 1
        )
    }
assert exposure["1b"]["7"]


def normalized(t):
    t = datetime.fromisoformat(t)
    return (
        t.replace(tzinfo=timezone.utc)
        if t.tzinfo is None
        else t.astimezone(timezone.utc)
    )


def act(box, session, args):
    return box.call(
        "step", dict(session=session, action=dict(name=method, arguments=args))
    )


def observation(reply):
    try:
        return json.loads(reply["observation"])
    except ValueError:
        return ast.literal_eval(reply["observation"])


def pin(b):
    return sha256(
        json.dumps(b.identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


stats = Counter()
reproduced = set()
image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
with tempfile.TemporaryDirectory(dir=q) as work, ExitStack() as closers:
    boxes = []
    for i, path in enumerate((original, prior, candidate)):
        mount = Path(work) / str(i)
        shutil.copytree(path, mount)
        mount.chmod(0o755)
        for f in mount.iterdir():
            f.chmod(0o444)
        b = Sandbox(mount, (services / "upstream").resolve(), image, 18)
        closers.callback(b.close)
        boxes.append(b)
    pins = list(map(pin, boxes))
    assert pins[:2] == [
        read(D / name / "profile.json")["training_worker"]
        for name in ("candidate-tp-recovery", "candidate-cumulative-worker")
    ]
    for t in tasks:
        state = json.loads(t["init_config"])
        meals = state["meal_records"]
        meal = next(iter(meals.values()))
        uid = meal["user_id"]
        anchor = normalized(meal["consumed_at"])
        naive = anchor.replace(tzinfo=None).isoformat()
        aware = anchor.isoformat()
        shift = anchor.astimezone(timezone(timedelta(hours=7))).isoformat()
        starts = [b.call("reset", dict(task_id=t["task_id"], seed=821)) for b in boxes]
        assert all(
            {k: s[k] for k in ("task", "tools", "introduction")}
            == {k: starts[0][k] for k in ("task", "tools", "introduction")}
            for s in starts
        )
        sessions = [s["session"] for s in starts]
        for start, end in (
            (naive, naive),
            (aware, aware),
            (shift, aware),
            (naive, shift),
            (shift, naive),
            ((anchor + timedelta(microseconds=1)).isoformat(), aware),
        ):
            args = dict(user_id=uid, start_date=start, end_date=end)
            old = []
            for b, ss in zip(boxes[:2], sessions[:2], strict=True):
                try:
                    old.append(act(b, ss, args))
                except RuntimeError as e:
                    assert (
                        "can't compare offset-naive and offset-aware datetimes"
                        in str(e)
                        and method in str(e)
                    )
                    old.append(None)
                    stats["original_errors"] += 1
                    reproduced.add(sha256(t["task_id"].encode()).hexdigest())
            assert old[0] == old[1]
            got = act(boxes[-1], sessions[-1], args)
            matching = [
                row
                for row in meals.values()
                if row["user_id"] == uid
                and normalized(start)
                <= normalized(row["consumed_at"])
                <= normalized(end)
            ]
            if normalized(start) > normalized(end):
                assert observation(got)["success"] is False
            else:
                total = sum(
                    cal
                    for row in matching
                    if isinstance(cal := row.get("calories", 0), (int, float))
                    and cal >= 0
                )
                assert observation(got) == {
                    "success": True,
                    "data": {"meal_count": len(matching), "calorie_total": total},
                }
            assert not got["done"]
            if old[0] is not None:
                assert old[0] == got
                stats["original_successes_unchanged"] += 1
            stats["range_checks"] += 1
        for args in (
            dict(user_id=uid, start_date="bad date", end_date=aware),
            dict(user_id="__absent__", start_date=aware, end_date=naive),
        ):
            replies = [act(b, ss, args) for b, ss in zip(boxes, sessions)]
            assert replies[0] == replies[1] == replies[2]
            stats["invalid_responses_unchanged"] += 1
        terminal = [
            b.call(
                "step",
                dict(
                    session=s,
                    action=dict(
                        name="chat_with_user", arguments=dict(content="Task Completed")
                    ),
                ),
            )
            for b, s in zip(boxes, sessions)
        ]
        assert terminal[0] == terminal[1] == terminal[2] and terminal[0]["done"]
        for b, ss in zip(boxes, sessions):
            assert b.call("close", dict(session=ss))["closed"]
        stats["matched_terminal_rewards"] += 1
assert len(tasks) == 50 and set(exposure["1b"]["7"]) <= reproduced
result = dict(
    **stats,
    old_pins=pins[:2],
    candidate_pin=pins[-1],
    environment_sha256=digest(candidate / "environments.json"),
    tasks_sha256=digest(candidate / "tasks.json"),
    affected_task_ids_hashed=exposure,
    draw7_tasks_reproduced=sorted(set(exposure["1b"]["7"]) & reproduced),
    method=method,
    heldout_worker=read(D / "candidate-cumulative-worker/profile.json")[
        "evaluation_worker"
    ],
)
(q / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(pin=pins[-1], counts=stats, draw7=len(exposure["1b"]["7"]))))
