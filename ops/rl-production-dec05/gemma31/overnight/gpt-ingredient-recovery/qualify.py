"""Reproduce nullable ingredient lists and preserve the native invalid-ID outcome."""

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

q = Path(__file__).resolve().parent
d = q.parents[1]
prior = d.parent / "gemma12-richmond-rl-dec05/payload/disallowed-user-validation"
services = prior.parent / "beam-bulk-beds/selected/services"
sys.path.insert(0, str(services))
from worker import Sandbox


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


os.umask(0o077)
live = d / "candidate-cart/profile/services/rl-bundle"
base = prior / "rl-bundle"
target = q / "rl-bundle"
target.mkdir(mode=0o700, exist_ok=True)
trusted = read(prior / "qualification.json")
assert digest(base / "environments.json") == trusted["environment_sha256"]
assert (
    digest(base / "tasks.json")
    == trusted["tasks_sha256"]
    == digest(live / "tasks.json")
)
body = read(base / "environments.json")
env = "env_160_rl"
name = "update_disallowed_ingredients_for_user"
code = body[env]["env_class_code"]
first = code.index("    def " + name + "(")
end = code.index("\n    def ", first + 1)
method = code[first:end]
physical = read(q / "private-leaf.json")["error"]
assert "line 659, in update_disallowed_ingredients_for_user" in physical
assert "TypeError: 'NoneType' object is not iterable" in physical
assert (
    "for iid in ingredient_ids_to_remove"
    in read(live / "environments.json")[env]["env_class_code"].splitlines()[658]
)
for suffix in ("add", "remove"):
    old = f"invalid_{suffix} = [iid for iid in ingredient_ids_to_{suffix} if iid not in self.ingredients]"
    new = old.replace(
        " = ", f" = [None] if ingredient_ids_to_{suffix} is None else ", 1
    )
    assert method.count(old) == 1
    method = method.replace(old, new)
body[env]["env_class_code"] = code[:first] + method + code[end:]
(target / "environments.json").write_text(
    json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n"
)
if not (target / "tasks.json").exists():
    os.link(base / "tasks.json", target / "tasks.json")
tasks = [t for t in read(target / "tasks.json") if t["env_id"] == env]
assert len(tasks) == 50
image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
original_errors = corrected = matches = terminal = 0
with ExitStack() as cleanup:
    temp = Path(cleanup.enter_context(TemporaryDirectory(dir=q)))
    boxes = []
    for i, path in enumerate((live, base, target)):
        readable = temp / str(i)
        shutil.copytree(path, readable)
        readable.chmod(0o755)
        for f in readable.iterdir():
            f.chmod(0o444)
        box = Sandbox(readable, (services / "upstream").resolve(), image, 18)
        cleanup.callback(box.close)
        boxes.append(box)
    pins = [
        sha256(
            json.dumps(b.identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for b in boxes
    ]
    assert pins[:2] == [
        read(d / "gpt/started.json")["profile"]["training_worker"],
        trusted["candidate_pin"],
    ]
    for task in tasks:
        sessions = [
            b.call("reset", dict(task_id=task["task_id"], seed=659)) for b in boxes
        ]
        assert all(
            sessions[0][k] == sessions[1][k] == sessions[2][k]
            for k in ("task", "introduction", "tools")
        )
        state = json.loads(task["init_config"])
        user, profile = next(iter(state["user_profiles"].items()))
        item = next(
            i for i in state["ingredients"] if i not in profile["allowed_ingredients"]
        )

        def call(i, action, args):
            return boxes[i].call(
                "step",
                dict(
                    session=sessions[i]["session"],
                    action=dict(name=action, arguments=args),
                ),
            )

        def update(i, u, add, remove):
            return call(
                i,
                name,
                dict(
                    user_id=u,
                    ingredient_ids_to_add=add,
                    ingredient_ids_to_remove=remove,
                ),
            )

        for add, remove, line in (
            ([], None, 659),
            (None, [], 658),
            (None, None, 658),
            (["missing"], None, 659),
        ):
            normalized = update(
                0,
                user,
                [None] if add is None else add,
                [None] if remove is None else remove,
            )
            assert not normalized["done"]
            for i in (0, 1):
                try:
                    update(i, user, add, remove)
                except RuntimeError as exc:
                    assert f"line {line}, in {name}" in str(
                        exc
                    ) and "'NoneType' object is not iterable" in str(exc)
                else:
                    raise ValueError("Expected authenticated native error")
                original_errors += 1
            assert update(2, user, add, remove) == normalized
            corrected += 1
        for u, add, remove in (
            ("missing", None, None),
            (None, [], []),
            (user, [], []),
            (user, ["missing"], []),
            (user, [], ["missing"]),
            (user, [item], []),
            (user, [], [item]),
        ):
            replies = [update(i, u, add, remove) for i in range(3)]
            assert replies[0] == replies[1] == replies[2]
            matches += 1
        done = [
            call(i, "chat_with_user", dict(content="Task Completed")) for i in range(3)
        ]
        assert done[0] == done[1] == done[2] and done[0]["done"]
        terminal += 1
        for box, session in zip(boxes, sessions):
            assert box.call("close", dict(session=session["session"]))["closed"]
assert (original_errors, corrected, matches, terminal) == (400, 200, 350, 50)
cert = dict(
    method=name,
    old_pins=pins[:2],
    candidate_pin=pins[2],
    heldout_worker=trusted["heldout_worker"],
    original_errors=original_errors,
    corrected_calls=corrected,
    matching_native_responses=matches,
    matched_terminal_rewards=terminal,
    tasks_sha256=digest(target / "tasks.json"),
    environment_sha256=digest(target / "environments.json"),
    physical_line=659,
    original_leaf_sha256=sha256(physical.encode()).hexdigest(),
    prior_qualification_sha256=digest(prior / "qualification.json"),
)
(q / "qualification.json").write_text(json.dumps(cert, indent=2) + "\n")
print(json.dumps(cert))
