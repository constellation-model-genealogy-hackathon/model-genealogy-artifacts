"""Qualify the cumulative train worker against the exact 1B cart failure."""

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
services = (
    d.parent
    / "gemma12-richmond-rl-dec05/payload/meal-timezone-validation/selected/services"
)
sys.path.insert(0, str(services))
from worker import Sandbox


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


os.umask(0o077)
source = d / "candidate-nutrition/profile/services/rl-bundle"
candidate = d / "candidate-bulk-skip/profile/services/rl-bundle"
prior_cart = d / "overnight/gpt-native-failure"
prior_bulk = d / "overnight/small-bulk-beds"
previous = read(prior_cart / "qualification.json")
bulk = read(prior_bulk / "qualification.json")
old, new = [read(p / "environments.json") for p in (source, candidate)]
assert old["env_191_rl"] == new["env_191_rl"]
assert (
    old["env_172_rl"]
    == read(
        d / "candidate-cumulative-worker/profile/services/rl-bundle/environments.json"
    )["env_172_rl"]
)
assert (
    new["env_172_rl"] == read(prior_cart / "rl-bundle/environments.json")["env_172_rl"]
)
assert digest(candidate / "environments.json") == bulk["environment_sha256"]
assert (
    digest(source / "tasks.json")
    == digest(candidate / "tasks.json")
    == previous["tasks_sha256"]
)
assert (
    read(q / "private-leaf.json")["error"]
    == read(prior_cart / "private-leaf.json")["error"]
)
training = read(d / "1b/started.json")["profile"]["training_worker"]
image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
errors = corrected = matches = terminals = 0
with ExitStack() as cleanup:
    root = Path(cleanup.enter_context(TemporaryDirectory(dir=q)))
    boxes = []
    for n, bundle in enumerate((source, candidate)):
        copied = root / str(n)
        shutil.copytree(bundle, copied)
        copied.chmod(0o755)
        for f in copied.iterdir():
            f.chmod(0o444)
        box = Sandbox(copied, (services / "upstream").resolve(), image, 12)
        cleanup.callback(box.close)
        boxes.append(box)
    pins = [
        sha256(
            json.dumps(b.identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for b in boxes
    ]
    assert pins == [training, bulk["candidate_pin"]]
    for task in read(source / "tasks.json"):
        if task["env_id"] != "env_172_rl":
            continue
        init = json.loads(task["init_config"])
        cart = next(iter(init["carts"]))
        prod = next(p for p, v in init["products"].items() if v["stock_quantity"] > 3)
        sessions = [
            b.call("reset", dict(task_id=task["task_id"], seed=324))["session"]
            for b in boxes
        ]

        def call(i, method, **kwargs):
            return boxes[i].call(
                "step",
                dict(session=sessions[i], action=dict(name=method, arguments=kwargs)),
            )

        def add(i, c, p, quantity):
            return call(
                i, "add_product_to_cart", cart_id=c, product_id=p, quantity=quantity
            )

        zero = add(0, cart, prod, 0)
        assert zero == add(1, cart, prod, 0)
        matches += 1
        for value in ("1", "invalid quantity"):
            try:
                add(0, cart, prod, value)
            except RuntimeError as exc:
                assert "line 324, in add_product_to_cart" in str(exc)
                assert "'<=' not supported between instances of 'str' and 'int'" in str(
                    exc
                )
            else:
                raise ValueError("Original native exception was not reproduced")
            errors += 1
            assert add(1, cart, prod, value) == zero
            corrected += 1
        for c, p, value in (
            ("missing", prod, "1"),
            (cart, "missing", "1"),
            (cart, prod, -1),
            (cart, prod, 1),
            (cart, prod, 1.0),
            (cart, prod, True),
            (cart, prod, 10**12),
        ):
            assert add(0, c, p, value) == add(1, c, p, value)
            matches += 1
        rewards = [call(i, "chat_with_user", content="Task Completed") for i in (0, 1)]
        assert rewards[0] == rewards[1] and rewards[0]["done"]
        terminals += 1
        for box, session in zip(boxes, sessions):
            assert box.call("close", dict(session=session))["closed"]
assert (errors, corrected, matches, terminals) == (100, 100, 400, 50)
if not (q / "rl-bundle").exists():
    (q / "rl-bundle").symlink_to(candidate, target_is_directory=True)
result = dict(
    method="add_product_to_cart",
    candidate_pin=pins[1],
    old_pins=[pins[0]],
    original_errors=errors,
    corrected_calls=corrected,
    matching_native_responses=matches,
    matched_terminal_rewards=terminals,
    tasks_sha256=previous["tasks_sha256"],
    environment_sha256=bulk["environment_sha256"],
    heldout_worker=previous["heldout_worker"],
    confirmed_leaf_sha256=sha256(
        read(q / "private-leaf.json")["error"].encode()
    ).hexdigest(),
    prior_cart_qualification_sha256=digest(prior_cart / "qualification.json"),
    cumulative_qualification_sha256=digest(prior_bulk / "qualification.json"),
)
(q / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
