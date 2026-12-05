"""Replay the integer-tag fault against the exact deployed 200M worker and the qualified bookmark worker."""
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
book = d.parent / "gemma12-richmond-rl-dec05/payload/maverick-reasoning-001-recovery"
ingredients = d / "overnight/gpt-ingredient-recovery"
services = book.parent / "disallowed-user-validation/selected/services"
sys.path.insert(0, str(services))
from worker import Sandbox


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(box):
    return sha256(json.dumps(box.identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


os.umask(0o077)
live = d / "candidate-bulk-skip/profile/services/rl-bundle"
prior = book / "rl-bundle"
target = q / "rl-bundle"
target.mkdir(mode=0o700, exist_ok=True)
first = read(book / "qualification.json")
second = read(ingredients / "qualification.json")
common = read(book / "sandbox-source/environments.json")
bookmarks = read(prior / "environments.json")
body = read(ingredients / "rl-bundle/environments.json")
assert digest(prior / "environments.json") == first["environment_sha256"]
assert digest(ingredients / "rl-bundle/environments.json") == second["environment_sha256"]
assert set(body) == set(common) == set(bookmarks)
assert {k for k in body if body[k] != common[k]} == {"env_160_rl"}
assert {k for k in bookmarks if bookmarks[k] != common[k]} == {"env_181_rl"}
assert digest(live / "tasks.json") == digest(prior / "tasks.json") == first["tasks_sha256"] == second["tasks_sha256"]
assert read(live / "environments.json")["env_181_rl"] == common["env_181_rl"]
body["env_181_rl"] = bookmarks["env_181_rl"]
original = body["env_181_rl"]["env_class_code"]
lookup = "        invalid_tags = [tag_id for tag_id in tags if tag_id not in self.tags]"
assert original.splitlines()[365] == lookup
guard = '        if isinstance(tags, int):\n            return {"success": False, "error": "Bookmark tags must be a list of tag IDs."}\n'
body["env_181_rl"]["env_class_code"] = original.replace(lookup, guard + lookup, 1)
physical = read(q / "private-leaf.json")["error"]
assert "line 366, in add_bookmark" in physical and "TypeError: 'int' object is not iterable" in physical
(target / "environments.json").write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n")
if not (target / "tasks.json").exists():
    os.link(live / "tasks.json", target / "tasks.json")
tasks = read(target / "tasks.json")
rows = [t for t in tasks if t["env_id"] == "env_181_rl"]
assert len(tasks) == 1700 and len(rows) == 50
image = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
reproduced = corrected = matching = rewards = 0
with ExitStack() as close:
    tmp = Path(close.enter_context(TemporaryDirectory(dir=q)))
    boxes = []
    for index, bundle in enumerate((live, prior, target)):
        root = tmp / str(index)
        shutil.copytree(bundle, root)
        root.chmod(0o755)
        for path in root.iterdir():
            path.chmod(0o444)
        box = Sandbox(root, (services / "upstream").resolve(), image, 18)
        close.callback(box.close)
        boxes.append(box)
    pins = [identity(box) for box in boxes]
    assert pins[:2] == [read(d / "candidate-bulk-skip/profile.json")["training_worker"], first["candidate_pin"]]
    for task in rows:
        state = json.loads(task["init_config"])
        folder = next(iter(state["folders"]))
        bid, tag = next((k, t) for k, b in state["bookmarks"].items() for t in state["tags"] if t not in b["tags"])
        sessions = [b.call("reset", dict(task_id=task["task_id"], seed=366)) for b in boxes]
        assert all(all(s[k] == sessions[0][k] for k in ("task", "introduction", "tools")) for s in sessions)

        def call(i, method, **args):
            return boxes[i].call("step", dict(session=sessions[i]["session"], action=dict(name=method, arguments=args)))

        def create_args(**changes):
            return dict({"title": "Tag shape check", "url": "https://example.invalid/tag-shape", "folder_id": folder}, **changes)

        for bad in (0, 1, 23, False):
            args = create_args(tags=bad)
            for i in (0, 1):
                try:
                    call(i, "add_bookmark", **args)
                except RuntimeError as exc:
                    kind = type(bad).__name__
                    assert "line 366, in add_bookmark" in str(exc) and f"'{kind}' object is not iterable" in str(exc)
                else:
                    raise ValueError("Original worker did not reproduce scalar tag failure")
                reproduced += 1
            result = call(2, "add_bookmark", **args)
            assert not result["done"] and "Bookmark tags must be a list of tag IDs." in result["observation"]
            corrected += 1
        invalid = next(iter(state["bookmarks"].values()))
        controls = [
            ("add_bookmark", create_args(title="", tags=7)),
            ("add_bookmark", create_args(folder_id="missing-folder", tags=7)),
            ("add_bookmark", create_args(url="invalid", tags=7)),
            ("add_bookmark", create_args(url=invalid["url"], folder_id=invalid["folder_id"], tags=7)),
            ("add_bookmark", create_args(tags=["unknown-tag"])),
            ("get_bookmark_by_id", {"bookmark_id": bid}),
            ("update_bookmark", {"bookmark_id": bid, "tags": []}),
            ("add_tag_to_bookmark", {"bookmark_id": bid, "tag_id": tag}),
            ("get_bookmark_by_id", {"bookmark_id": bid}),
        ]
        for method, args in controls:
            replies = [call(i, method, **args) for i in range(3)]
            assert replies[0] == replies[1] == replies[2]
            matching += 1
        terminal = [call(i, "chat_with_user", content="Task Completed") for i in range(3)]
        assert terminal[0] == terminal[1] == terminal[2] and terminal[0]["done"]
        rewards += 1
        assert all(b.call("close", dict(session=s["session"]))["closed"] for b, s in zip(boxes, sessions))
assert (reproduced, corrected, matching, rewards) == (400, 200, 450, 50)
result = dict(method="add_bookmark", physical_line=366, operand="integer tags", old_pins=pins[:2],
              candidate_pin=pins[2], heldout_worker=first["heldout_worker"], original_errors=reproduced,
              corrected_calls=corrected, matching_native_responses=matching, matched_terminal_rewards=rewards,
              tasks_sha256=digest(target / "tasks.json"), environment_sha256=digest(target / "environments.json"),
              original_leaf_sha256=sha256(physical.encode()).hexdigest(), prior_bookmark_qualification=digest(book / "qualification.json"),
              prior_ingredient_qualification=digest(ingredients / "qualification.json"))
(q / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
