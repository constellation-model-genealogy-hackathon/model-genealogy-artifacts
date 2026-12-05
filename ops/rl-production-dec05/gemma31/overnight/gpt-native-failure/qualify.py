"""Reproduce the cart quantity exception on the original worker and validate the narrow repair."""

import ast
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

q = Path(__file__).resolve().parent
D = q.parents[1]
source = D.parent / "rl-16-dec05-finland/recovery/medical-readiness"
services = (
    D.parent
    / "gemma12-richmond-rl-dec05/payload/meal-timezone-validation/selected/services"
)
sys.path.insert(0, str(services))
from worker import Sandbox


def read(path):
    return json.loads(path.read_bytes())


def worker_pin(box):
    return sha256(
        json.dumps(box.identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


os.umask(0o077)
qualified = read(source / "qualification.json")
a = source / "rl-bundle"
old = D / "candidate-cumulative-worker/profile/services/rl-bundle"
b = q / "rl-bundle"
b.mkdir(exist_ok=True)
env = read(a / "environments.json")
target = env["env_172_rl"]["env_class_code"]
assert target == read(old / "environments.json")["env_172_rl"]["env_class_code"]
method = next(
    n
    for n in ast.walk(ast.parse(target))
    if isinstance(n, ast.FunctionDef) and n.name == "add_product_to_cart"
)
lines = target.splitlines(keepends=True)
assert (
    method.lineno < 324 < method.end_lineno
    and lines[323].strip() == "if quantity <= 0:"
)
lines[323] = lines[323].replace(
    "if quantity <= 0:", "if isinstance(quantity, str) or quantity <= 0:"
)
env["env_172_rl"]["env_class_code"] = "".join(lines)
(b / "environments.json").write_text(
    json.dumps(env, ensure_ascii=False, separators=(",", ":")) + "\n"
)
pin_tasks = qualified["tasks_sha256"]
for bundle in (old, a):
    assert sha256((bundle / "tasks.json").read_bytes()).hexdigest() == pin_tasks
if not (b / "tasks.json").exists():
    os.link(a / "tasks.json", b / "tasks.json")
tasks = [t for t in read(b / "tasks.json") if t["env_id"] == "env_172_rl"]
assert len(tasks) == 50
physical = read(q / "private-leaf.json")["error"]
assert (
    "line 324, in add_product_to_cart" in physical
    and "'<=' not supported between instances of 'str' and 'int'" in physical
)
image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
errors = matches = corrected = terminals = 0
with ExitStack() as cleanup:
    boxes = []
    temp = Path(cleanup.enter_context(TemporaryDirectory(dir=q)))
    for i, bundle in enumerate((old, a, b)):
        readable = temp / str(i)
        shutil.copytree(bundle, readable)
        readable.chmod(0o755)
        for f in readable.iterdir():
            f.chmod(0o444)
        box = Sandbox(readable, (services / "upstream").resolve(), image, 12)
        cleanup.callback(box.close)
        boxes.append(box)
    pins = [worker_pin(box) for box in boxes]
    assert (
        pins[0] == read(D / "gpt/started.json")["profile"]["training_worker"]
        and pins[1] == qualified["new_train_worker"]
    )
    for task in tasks:
        init = json.loads(task["init_config"])
        cart = next(iter(init["carts"]))
        prod = next(p for p, v in init["products"].items() if v["stock_quantity"] > 3)
        sessions = [
            box.call("reset", dict(task_id=task["task_id"], seed=324))["session"]
            for box in boxes
        ]

        def call(i, name, **args):
            return boxes[i].call(
                "step",
                dict(session=sessions[i], action=dict(name=name, arguments=args)),
            )

        def add(i, c, p, n):
            return call(i, "add_product_to_cart", cart_id=c, product_id=p, quantity=n)

        zero = [add(i, cart, prod, 0) for i in range(3)]
        assert zero[0] == zero[1] == zero[2] and not zero[0]["done"]
        matches += 1
        for invalid in ("1", "invalid quantity"):
            for i in (0, 1):
                try:
                    add(i, cart, prod, invalid)
                except RuntimeError as exc:
                    assert (
                        "line 324, in add_product_to_cart" in str(exc)
                        and "'<=' not supported between instances of 'str' and 'int'"
                        in str(exc)
                    )
                else:
                    raise AssertionError(
                        "Original worker accepted the malformed quantity"
                    )
                errors += 1
            assert add(2, cart, prod, invalid) == zero[2]
            corrected += 1
        for c, p, n in (
            ("missing-cart", prod, "1"),
            (cart, "missing-product", "1"),
            (cart, prod, -1),
            (cart, prod, 1),
            (cart, prod, 1.0),
            (cart, prod, True),
            (cart, prod, 10**12),
        ):
            replies = [add(i, c, p, n) for i in range(3)]
            assert replies[0] == replies[1] == replies[2]
            matches += 1
        rewards = [
            call(i, "chat_with_user", content="Task Completed") for i in range(3)
        ]
        assert rewards[0] == rewards[1] == rewards[2] and rewards[0]["done"]
        terminals += 1
        for box, sid in zip(boxes, sessions):
            assert box.call("close", dict(session=sid))["closed"]
result = dict(
    method=method.name,
    old_pins=pins[:2],
    candidate_pin=pins[2],
    matched_terminal_rewards=terminals,
    original_errors=errors,
    matching_native_responses=matches,
    corrected_calls=corrected,
    tasks_sha256=pin_tasks,
    environment_sha256=sha256((b / "environments.json").read_bytes()).hexdigest(),
    heldout_worker=qualified["eval_worker"],
    prior_qualification_sha256=sha256(
        (source / "qualification.json").read_bytes()
    ).hexdigest(),
)
(q / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
