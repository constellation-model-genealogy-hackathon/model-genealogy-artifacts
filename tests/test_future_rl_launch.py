import hashlib
import json
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
import yaml

from genealogy_artifacts import posttrain_rollouts as roll
from genealogy_artifacts.posttrain_data import Task
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
from scripts import launch_envscaler as launch

SHAPES = {
    "apertus-8b": ("apertus1p5_text", 4096, 32),
    "gemma-12b": ("gemma4_unified_text", 3840, 48),
    "gemma-31b": ("gemma4_text", 5376, 60),
    "llama-70b": ("llama", 8192, 80),
    "gpt-oss-20b": ("gpt_oss", 2880, 24),
    "gpt-oss-120b": ("gpt_oss", 2880, 36),
}


@pytest.mark.parametrize("student", SHAPES)
def test_new_binding_preserves_production_objective(tmp_path, student):
    config = yaml.safe_load(
        (launch.ROOT / "configs/distillation/rl/envscaler.yaml").read_text()
    )
    parent = tmp_path / "parent"
    parent.mkdir()
    kind, width, layers = SHAPES[student]
    (parent / "config.json").write_text(
        json.dumps(
            {
                "model_type": kind,
                "hidden_size": width,
                "num_hidden_layers": layers,
            }
        )
    )
    config["model"]["checkpoint"] = "parent"
    recipe = tmp_path / "approved.yaml"
    original = yaml.safe_dump(config)
    recipe.write_text(original)
    args = SimpleNamespace(
        recipe=recipe,
        output=tmp_path / "fresh.yaml",
        h100=True,
        optimizer_placement="cpu",
        apertus_closed_thought=student == "apertus-8b",
        student=None,
    )
    if student == "llama-70b":
        with pytest.raises(ValueError, match="Llama RL"):
            launch.bind(args)
        assert not args.output.exists()
        return
    launch.bind(args)
    assert recipe.read_text() == original
    after = yaml.safe_load(args.output.read_text())
    assert {k: v for k, v in after.items() if k != "stages"} == {
        k: v for k, v in config.items() if k != "stages"
    }
    checked = launch.checked_stage(read_posttrain_recipe(args.output), student)
    common = yaml.safe_load(
        (launch.ROOT / "configs/distillation/common.yaml").read_text()
    )["rl"]
    assert (common["steps"], common["checkpoint_every"], common["retain_steps"]) == (
        16,
        8,
        [8, 16],
    )
    assert (checked["steps"], checked["checkpoint_every"], checked["export_at"]) == (
        16,
        8,
        [8],
    )
    for key in (
        "mix",
        "lr",
        "steps",
        "checkpoint_every",
        "export_at",
        "update_epochs",
        "batch_size",
        "samples_per_prompt",
        "max_new_tokens",
        "temperature",
        "context",
    ):
        assert checked[key] == config["stages"][0][key]
    if student == "apertus-8b":
        assert checked["agent_rollout_batch_size"] == 4
        assert checked["rollout_action_format"] == "apertus_closed_thought_json"
    with pytest.raises(FileExistsError):
        launch.bind(args)
    with pytest.raises(ValueError, match="packed scoring"):
        launch.checked_stage(read_posttrain_recipe(recipe), student)
    old = yaml.safe_load(args.output.read_text())
    old["stages"][0].update(steps=64, checkpoint_every=32, export_at=[32])
    recipe.write_text(yaml.safe_dump(old))
    with pytest.raises(ValueError, match="16 updates"):
        launch.checked_stage(read_posttrain_recipe(recipe), student)
    args.output = tmp_path / "short.yaml"
    launch.bind(args)
    old["stages"][0].update(steps=16, checkpoint_every=8, export_at=[8])
    assert yaml.safe_load(args.output.read_text()) == old
    assert (
        launch.future_student(tmp_path / "pending", student, allow_pending=True)
        == student
    )
    with pytest.raises(FileNotFoundError):
        launch.future_student(tmp_path / "pending", student, allow_pending=False)
    with pytest.raises(ValueError, match="Expected "):
        launch.future_student(parent, "another-student", allow_pending=False)


def test_release_is_immutable_and_detects_drift(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init", "-b", launch.BRANCH.removeprefix("refs/heads/"))
    for name in (
        "genealogy_artifacts/__init__.py",
        "scripts/launch_envscaler.py",
        str(launch.PROFILE),
        str(launch.PRODUCTION),
        "pyproject.toml",
        "uv.lock",
    ):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("")
    git("add", ".")
    git(
        "-c",
        "user.name=QA",
        "-c",
        "user.email=qa@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    git("remote", "add", "origin", str(root))
    monkeypatch.setattr(launch, "ROOT", root)
    output = tmp_path / "release.tgz"
    launch.stage(output)
    with pytest.raises(FileExistsError):
        launch.stage(output)
    extracted = tmp_path / "guest"
    with tarfile.open(output) as archive:
        archive.extractall(extracted, filter="data")
    monkeypatch.setattr(launch, "ROOT", extracted)
    receipt = (extracted / "rl-release.json").read_bytes()
    pin = hashlib.sha256(receipt).hexdigest()
    assert launch.verify_release(pin) == json.loads(receipt)["commit"]
    with pytest.raises(ValueError, match="digest"):
        launch.verify_release("0" * 64)
    (extracted / "uv.lock").write_text("old lock")
    with pytest.raises(ValueError, match="uv.lock"):
        launch.verify_release(pin)


@pytest.mark.parametrize(
    ("tokens", "accepted"),
    [
        ([1, 7, 2, 4, 9], True),
        ([4, 9], True),
        ([1, 7, 4, 9], False),
        ([1, 7, 2, 9], False),
        ([1, 7, 2, 4, 4, 9], False),
        ([1, 7, 2, 4, 2, 9], False),
        ([1, 7, 2, 8, 4, 9], False),
    ],
)
def test_apertus_action_uses_original_tokens_and_raw_reward(
    monkeypatch, tokens, accepted
):
    pieces = {
        1: "<start>",
        2: "<end>",
        4: '{"name":"lookup","arguments":{}}',
        7: "reasoning",
        8: "prose",
        9: "<stop>",
    }
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: "".join(
            pieces[i] for i in ids if not skip_special_tokens or i not in (1, 2, 9)
        )
    )
    calls = []

    def worker(client, source, method, *, session, action):
        calls.append((method, action))
        return {"done": True, "reward": 0.25}

    monkeypatch.setattr(roll, "request_worker", worker)
    item = roll.Trajectory(Task("t", [], agent={"max_turns": 1}), [], [], session="s")
    assert roll.stop_or_advance(
        item, tokenizer, None, tokens, False, 1, 16384, [9], apertus_delimiters=(1, 2)
    )
    assert item.tokens == tokens and item.mask == [True] * len(tokens)
    assert item.reward == (0.25 if accepted else 0.0)
    assert calls == (
        [("step", {"name": "lookup", "arguments": {}})] if accepted else []
    )
