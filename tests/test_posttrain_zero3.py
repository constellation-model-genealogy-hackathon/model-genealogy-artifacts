import json
import os
import subprocess
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    GptOssConfig,
    GptOssForCausalLM,
    PreTrainedTokenizerFast,
)

from genealogy_artifacts.envscaler_worker import EnvScalerSessions, verifier_reward
from genealogy_artifacts.posttrain_data import Task, encode_sft
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe, validate_backend
from genealogy_artifacts.posttrain_rollouts import Trajectory, trim_responses
from genealogy_artifacts.posttrain_updates import group_advantages, token_logps
from genealogy_artifacts.posttrain_weights import prepare


@pytest.fixture
def tiny_gpt_oss(tmp_path):
    path = tmp_path / "model"
    tokens = ["[unk]", "[pad]", "[eos]", "user", "assistant", "one", "two"]
    backend = Tokenizer(
        WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token=tokens[0])
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=tokens[0],
        pad_token=tokens[1],
        eos_token=tokens[2],
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} "
            "{% if m.role == 'assistant' %}[eos] {% endif %}{% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(7)
    model = GptOssForCausalLM(
        GptOssConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=32,
            head_dim=16,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=1,
            num_local_experts=8,
            num_experts_per_tok=1,
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=3,
            tie_word_embeddings=False,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 150000.0,
                "factor": 32.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "truncate": False,
            },
        )
    ).to(torch.bfloat16)
    model.save_pretrained(path)
    return path, model


def test_zero3_validation_without_checkpoint(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("""
version: 2
model: {checkpoint: missing}
datasets: {training: {kind: dapo_math, path: missing.jsonl}}
stages:
  - {name: grpo, kind: rl, mix: {training: 1}, steps: 1, batch_size: 1,
     micro_batch_size: 1, context: 200, lr: 0.00001}
""")
    validate_backend(read_posttrain_recipe(recipe), "zero3")
    recipe.write_text(
        recipe.read_text().replace(
            "checkpoint: missing", "checkpoint: missing, lora: {}"
        )
    )
    with pytest.raises(ValueError, match="full fine-tuning"):
        validate_backend(read_posttrain_recipe(recipe), "zero3")


def test_selected_gpt_oss_values_and_gradients(tiny_gpt_oss):
    _, model = tiny_gpt_oss
    model.float()
    values = []
    gradients = []
    for backend in ("dense", "selected"):
        model.zero_grad()
        logps = token_logps(
            model,
            [[3, 4, 5, 6], [3, 5, 6]],
            [[False, False, True, True], [False, True, False]],
            1,
            temperature=0.8,
            backend=backend,
        )
        logps.sum().backward()
        values.append(logps.detach())
        gradients.append([p.grad.clone() for p in model.parameters()])
    torch.testing.assert_close(*values)
    for dense, selected in zip(*gradients):
        torch.testing.assert_close(dense, selected)


def test_stream_mxfp4_conversion(tiny_gpt_oss, tmp_path):
    path, _ = tiny_gpt_oss
    config_file = path / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    config_file.write_text(json.dumps(config))
    weights_path = path / "model.safetensors"
    weights = load_file(weights_path)
    name = "model.layers.0.mlp.experts.gate_up_proj"
    original = weights.pop(name)
    experts, inner, output = original.shape
    weights[name + "_blocks"] = torch.full(
        (experts, output, inner // 32, 16), 0x42, dtype=torch.uint8
    )
    weights[name + "_scales"] = torch.full(
        (experts, output, inner // 32), 127, dtype=torch.uint8
    )
    save_file({key: value.clone() for key, value in weights.items()}, weights_path)
    out = tmp_path / "bf16"
    prepare(path, out)
    model = AutoModelForCausalLM.from_pretrained(out)
    projection = dict(model.named_parameters())[name]
    assert projection.dtype == torch.bfloat16
    torch.testing.assert_close(projection[:, ::2], torch.ones_like(projection[:, ::2]))
    torch.testing.assert_close(
        projection[:, 1::2], 2 * torch.ones_like(projection[:, 1::2])
    )
    assert (out / "conversion.json").is_file()
    assert (out / "chat_template.jinja").is_file()


def harmony():
    pytest.importorskip("openai_harmony")
    pytest.importorskip("jsonschema")
    from genealogy_artifacts.posttrain_harmony import HarmonyRollout

    return HarmonyRollout()


def test_fractional_ties_are_zero():
    advantages = group_advantages([0.6] * 8 + [0, 1] * 4, 8)
    assert advantages == [0] * 8 + [-1, 1] * 4


def test_envscaler_failed_check_aborts_reward():
    checklist = [{"check_func": "pass"}, {"check_func": "other"}]
    assert (
        verifier_reward(
            checklist, {}, {}, lambda **kw: (True, kw["func_code"] == "pass", None)
        )
        == 0.5
    )
    with pytest.raises(RuntimeError, match="verifier failed: broken"):
        verifier_reward(
            checklist,
            {},
            {},
            lambda **kw: (
                (True, True, None)
                if kw["func_code"] == "pass"
                else (False, None, "broken")
            ),
        )


def test_envscaler_rejects_invalid_function_arguments(monkeypatch):
    session = EnvScalerSessions.__new__(EnvScalerSessions)
    env = SimpleNamespace(
        tools=[{"name": "list_tasks"}],
        env_instance=SimpleNamespace(list_tasks=lambda: []),
        step=lambda _: pytest.fail("invalid action executed"),
    )
    session.sessions = {"s": (env, None)}
    action = {"name": "list_tasks", "arguments": {"bogus": 1}}
    result = session.step("s", action)
    assert result["invalid_action"] is True

    adapter = harmony()
    from openai_harmony import ToolDescription

    row = Trajectory(
        Task("tool", [], agent={"url": "test"}),
        [0],
        [False],
        tools={"list_tasks": ToolDescription.new("list_tasks", "", {})},
    )
    monkeypatch.setattr(adapter, "worker", lambda *a, **k: result)
    tokens = adapter.encoding.encode(
        '<|channel|>commentary to=functions.list_tasks<|message|>{"bogus":1}<|call|>',
        allowed_special="all",
    )
    assert adapter.advance(row, None, None, tokens, False, 1, 2048, adapter.stops)
    assert row.stop_reason == "malformed_action" and row.reward == 0


def test_harmony_role_validation_and_finite_arguments(monkeypatch):
    adapter = harmony()
    encode = adapter.encoding.encode
    prefix = "<|channel|>commentary<|message|>note<|end|><|start|>"
    task = Task("text", [], score=lambda value: float(value == "answer"))
    row = Trajectory(task, [0], [False])
    assert adapter.advance(
        row,
        None,
        None,
        encode(
            prefix + "assistant<|channel|>final<|message|>answer<|return|>",
            allowed_special="all",
        ),
        False,
        1,
        2048,
        adapter.stops,
    )
    assert row.reward == 1
    monkeypatch.setattr(
        adapter, "worker", lambda *a, **k: pytest.fail("invalid dispatch")
    )
    for completion in (
        prefix + "user<|channel|>final<|message|>answer<|return|>",
        prefix + "user to=functions.read<|channel|>commentary<|message|>{}<|call|>",
        '<|channel|>commentary to=functions.read<|message|>{"v":1e999}<|call|>',
    ):
        from openai_harmony import ToolDescription

        row = Trajectory(
            Task("tool", [], agent={"url": "test"}),
            [0],
            [False],
            tools={"read": ToolDescription.new("read", "", {})},
        )
        ids = encode(completion, allowed_special="all")
        assert adapter.advance(row, None, None, ids, False, 1, 2048, adapter.stops)
        assert row.stop_reason == "malformed_completion"
        assert row.reward == 0 and row.tokens[1:] == ids and all(row.mask[1:])


def test_chat_template_date_and_historical_sft(tiny_gpt_oss):
    from transformers import AutoTokenizer

    path, _ = tiny_gpt_oss
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|start|>",
                "<|end|>",
                "<|return|>",
                "2026-11-30",
                "2026-12-01",
                "hidden",
            ]
        }
    )
    tokenizer.chat_template = (
        "{{ strftime_now('%Y-%m-%d') }} "
        "{% for m in messages %}<|start|>{{ m.role }} "
        "{% if m.role == 'assistant' and loop.last and not add_generation_prompt %}"
        "{{ m.thinking }} {{ m.content }}<|return|>"
        "{% else %}{{ m.content }}<|end|>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
    )
    task = Task("text", [{"role": "user", "content": "one"}])
    for stamp in ("2026-11-30", "2026-12-01"):
        adapter = harmony()
        adapter.template_date = stamp
        expected = tokenizer.convert_tokens_to_ids(stamp)
        row = adapter.initial(task, tokenizer, None, None, 0)
        assert row.tokens[0] == expected
        tokens, labels = encode_sft(
            tokenizer,
            {
                "messages": [
                    *task.messages,
                    {"role": "assistant", "content": "two", "thinking": "hidden"},
                    *task.messages,
                    {"role": "assistant", "content": "two", "thinking": "hidden"},
                ]
            },
            template_date=stamp,
        )
        assert tokens[0] == expected
        assert tokenizer.convert_ids_to_tokens(
            [label for label in labels if label != -100]
        ) == ["two", "<|end|>", "hidden", "two", "<|return|>"]


def test_committed_export_detects_replaced_weights(tiny_gpt_oss):
    harmony()
    from genealogy_artifacts.posttrain_zero3 import committed_export, export_fingerprint

    path, model = tiny_gpt_oss
    report = {"stage": "sft"}
    provenance = {"tag": "step", "recipe": "recipe"}
    (path / "report.json").write_text(json.dumps(report))
    fingerprint = export_fingerprint(path)
    (path / "export-provenance.json").write_text(
        json.dumps({**provenance, "fingerprint": fingerprint})
    )
    assert committed_export(path, report, provenance) == fingerprint
    with torch.no_grad():
        model.lm_head.weight.add_(1)
    model.save_pretrained(path)
    with pytest.raises(ValueError, match="content differs"):
        committed_export(path, report, provenance)


def test_harmony_multi_turn_and_mask(monkeypatch):
    adapter = harmony()
    calls = []

    def worker(client, agent, method, **kwargs):
        calls.append((method, kwargs))
        if method == "reset":
            return {
                "session": "s",
                "introduction": "environment",
                "task": "task",
                "tools": [
                    {
                        "name": "read",
                        "parameters": {
                            "type": "object",
                            "required": ["key"],
                            "properties": {"key": {"type": "string"}},
                        },
                    }
                ],
            }
        if method == "close":
            return {"closed": True}
        if kwargs["action"]["name"] == "read":
            return {"done": False, "observation": "long observation " * 100}
        return {"done": True, "reward": 0.75}

    monkeypatch.setattr(adapter, "worker", worker)
    task = Task("task", [], agent={"max_turns": 3, "max_observation_tokens": 8})
    encode = lambda text: adapter.encoding.encode(text, allowed_special="all")  # noqa: E731
    reasoning = "<|channel|>analysis<|message|>private<|end|><|start|>assistant"
    call = encode(
        reasoning + " to=functions.read<|channel|>commentary json<|message|>"
        '{"key":"a"}<|call|>'
    )
    final = encode("<|channel|>final<|message|>answer<|return|>")
    with ExitStack() as stack:
        item = adapter.initial(task, None, None, stack, 0)
        prompt_end = len(item.tokens)
        assert not adapter.advance(
            item, None, None, call, False, 1, 2048, adapter.stops
        )
        next_turn = len(item.tokens)
        assert item.tokens[prompt_end : prompt_end + len(call)] == call
        assert item.tokens[-len(adapter.prefix) :] == adapter.prefix
        assert adapter.advance(item, None, None, final, False, 2, 2048, adapter.stops)
        assert item.tokens[next_turn:] == final
        assert sum(item.mask) == len(call) + len(final)
        assert item.reward == 0.75
    assert [method for method, _ in calls] == ["reset", "step", "step", "close"]
    assert trim_responses([final + [0, 0]], adapter.stops) == [(final, False)]


def test_harmony_final_only_and_worker_failure(monkeypatch):
    adapter = harmony()
    text = (
        "<|channel|>analysis<|message|>hidden<|end|><|start|>assistant"
        "<|channel|>final<|message|>graded<|return|>"
    )
    final = adapter.encoding.encode(text, allowed_special="all")
    task = Task("id", [], score=lambda answer: float(answer == "graded"))
    row = Trajectory(task, [0], [False])
    assert adapter.advance(row, None, None, final, False, 1, 2048, adapter.stops)
    assert row.reward == 1

    unknown = adapter.encoding.encode(
        "<|channel|>commentary to=functions.unknown<|message|>{}<|call|>",
        allowed_special="all",
    )
    row = Trajectory(Task("id", [], agent={"url": "test"}), [0], [False])
    assert adapter.advance(row, None, None, unknown, False, 1, 2048, adapter.stops)
    assert row.stop_reason == "unknown_action"
    row = Trajectory(task, [0], [False])
    adapter.advance(row, None, None, final[:-1], True, 1, 2048, adapter.stops)
    assert row.reward == 0
    assert row.stop_reason == "generation_cap"

    def failed(*args, **kwargs):
        raise OSError("worker disconnected")

    monkeypatch.setattr(adapter, "worker", failed)
    with pytest.raises(OSError, match="worker disconnected"):
        adapter.advance(
            Trajectory(Task("id", [], agent={"url": "test"}), [0], [False]),
            None,
            None,
            final,
            False,
            1,
            2048,
            adapter.stops,
        )


@pytest.mark.skipif(
    not os.getenv("POSTTRAIN_ZERO3_CUDA"), reason="opt-in CUDA integration"
)
def test_zero3_stages_and_resume(tiny_gpt_oss, tmp_path):
    import yaml

    path, original = tiny_gpt_oss
    data = tmp_path / "sft.jsonl"
    data.write_text(json.dumps({"prompt": "one", "completion": "two"}) + "\n")
    recipe = tmp_path / "recipe.yaml"
    stage = {
        "kind": "sft",
        "mix": {"sft": 1.0},
        "steps": 2,
        "batch_size": 3,
        "micro_batch_size": 1,
        "context": 16,
        "lr": 0.01,
        "checkpoint_every": 1,
    }
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "model": {"checkpoint": str(path), "activation_checkpointing": True},
                "datasets": {"sft": {"kind": "sft_jsonl", "path": str(data)}},
                "stages": [dict(stage, name=name) for name in ("first", "second")],
            }
        )
    )
    output = tmp_path / "out"
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        os.environ["POSTTRAIN_ZERO3_CUDA"],
        "-m",
        "genealogy_artifacts.posttrain",
        str(recipe),
        "--backend",
        "zero3",
        "--out",
        str(output),
    ]
    subprocess.run(launch, check=True, timeout=300)
    exported = AutoModelForCausalLM.from_pretrained(output / "second")
    before = original.model.layers[0].mlp.experts.gate_up_proj
    after = exported.model.layers[0].mlp.experts.gate_up_proj
    assert after.isfinite().all() and (before != after).any()
    hook = tmp_path / "interrupted.py"
    hook.write_text("""
import os
import torch
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
from genealogy_artifacts import posttrain_zero3 as zero3
from genealogy_artifacts.posttrain import main

original_load = zero3.load_sharded
def load_and_check(*args, **kwargs):
    model = original_load(*args, **kwargs)
    expected = GptOssRotaryEmbedding(model.config)
    torch.testing.assert_close(
        model.model.rotary_emb.inv_freq.cpu(), expected.inv_freq, rtol=0, atol=0
    )
    return model
zero3.load_sharded = load_and_check

if os.environ["INTERRUPT_AT"] == "save":
    original = zero3.publish
    def fail_publish(path, state):
        if (state["stage"], state["step"]) == (0, 2):
            raise OSError("injected save interruption")
        return original(path, state)
    zero3.publish = fail_publish
elif os.environ["INTERRUPT_AT"] == "export":
    original = zero3.TensorWriter.add
    def fail_export(self, name, tensor):
        original(self, name, tensor)
        raise OSError("injected export interruption")
    zero3.TensorWriter.add = fail_export
elif os.environ["INTERRUPT_AT"] == "final-export":
    original = zero3.TensorWriter.add
    def fail_final_export(self, name, tensor):
        original(self, name, tensor)
        if self.path.parent.name.startswith(".second-"):
            raise OSError("injected final-export interruption")
    zero3.TensorWriter.add = fail_final_export
elif os.environ["INTERRUPT_AT"] == "publish":
    original = zero3.publish
    def fail_post_rename(path, state):
        if (state["stage"], state["step"]) == (1, 0):
            raise OSError("injected publish interruption")
        return original(path, state)
    zero3.publish = fail_post_rename
else:
    original = zero3.CollectiveRollouts.evaluate
    def no_replay(self, recipe, sources, phase):
        assert phase not in ("first", "second"), "committed evaluation was replayed"
        return original(self, recipe, sources, phase)
    zero3.CollectiveRollouts.evaluate = no_replay
main()
""")
    interrupted = tmp_path / "interrupted"
    options = [str(recipe), "--backend", "zero3", "--out", str(interrupted)]
    for point, stage_index, step, resume_args in (
        ("save", 0, 1, []),
        ("export", 0, 2, ["--resume"]),
        ("publish", 0, 2, ["--resume"]),
        ("final-export", 1, 2, ["--resume"]),
    ):
        call = subprocess.run(
            [*launch[:6], str(hook), *options, *resume_args],
            env={**os.environ, "INTERRUPT_AT": point},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert call.returncode and f"injected {point} interruption" in call.stderr, (
            call.stderr
        )
        saved = json.loads((interrupted / "resume-zero3.json").read_text())
        assert (saved["stage"], saved["step"]) == (stage_index, step)
        assert (interrupted / "first").exists() == (
            point in ("publish", "final-export")
        )
        assert not (interrupted / "second").exists()
    subprocess.run(
        [*launch[:6], str(hook), *options, "--resume"],
        env={**os.environ, "INTERRUPT_AT": "recover"},
        check=True,
        timeout=300,
    )
    state = json.loads((interrupted / "resume-zero3.json").read_text())
    assert (state["stage"], state["step"]) == (2, 0)
    resumed = AutoModelForCausalLM.from_pretrained(interrupted / "second")
    torch.testing.assert_close(
        resumed.state_dict(), exported.state_dict(), rtol=0, atol=0
    )

    def optimizer_shards(root):
        tag = json.loads((root / "resume-zero3.json").read_text())["tag"]
        shards = sorted((root / "zero-shards" / tag).glob("*optim_states.pt"))
        assert len(shards) == int(os.environ["POSTTRAIN_ZERO3_CUDA"])
        return shards

    for a, b in zip(
        optimizer_shards(output), optimizer_shards(interrupted), strict=True
    ):
        first = torch.load(a, map_location="cpu", weights_only=False)[
            "optimizer_state_dict"
        ]
        resumed = torch.load(b, map_location="cpu", weights_only=False)[
            "optimizer_state_dict"
        ]
        assert vars(first.pop("loss_scaler")) == vars(resumed.pop("loss_scaler"))
        assert first.pop("zero_stage") == resumed.pop("zero_stage")
        torch.testing.assert_close(first, resumed, rtol=0, atol=0)


@pytest.mark.skipif(
    os.getenv("POSTTRAIN_ZERO3_CUDA") != "2", reason="requires two CUDA GPUs"
)
def test_zero3_fixed_grpo_matches_single_rank(tiny_gpt_oss, tmp_path):
    import yaml

    path, _ = tiny_gpt_oss
    data = tmp_path / "math.jsonl"
    data.write_text(json.dumps({"prompt": "one", "answer": "two"}) + "\n")
    eval_data = tmp_path / "eval.jsonl"
    eval_data.write_text(json.dumps({"prompt": "two", "answer": "one"}) + "\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "model": {"checkpoint": str(path), "activation_checkpointing": True},
                "datasets": {
                    "math": {"kind": "dapo_math", "path": str(data)},
                    "eval": {"kind": "dapo_math", "path": str(eval_data)},
                },
                "evaluations": {
                    "eval": {"limit": 1, "max_new_tokens": 3, "context": 128}
                },
                "stages": [
                    {
                        "name": "grpo",
                        "kind": "rl",
                        "mix": {"math": 1.0},
                        "steps": 3,
                        "batch_size": 3,
                        "samples_per_prompt": 2,
                        "micro_batch_size": 1,
                        "context": 16,
                        "max_new_tokens": 8,
                        "lr": 0.0002,
                        "logprob_backend": "selected",
                        "update_epochs": 2,
                    }
                ],
            }
        )
    )
    script = tmp_path / "fixed.py"
    script.write_text("""
from genealogy_artifacts import posttrain_zero3 as zero3
from genealogy_artifacts.posttrain import main
from genealogy_artifacts.posttrain_rollouts import Trajectory
from transformers import LogitsProcessor, LogitsProcessorList

original_sample = zero3.sample

def staggered_sample(model, tokenizer, prompts, cap, temperature, **kwargs):
    generate = model.generate

    class StaggeredEOS(LogitsProcessor):
        def __call__(self, input_ids, scores):
            emitted = input_ids.shape[1] - max(map(len, prompts))
            eos = model.device.index == 0 or emitted >= 2
            scores.fill_(float("-inf"))
            scores[:, 2 if eos else 5] = 0
            return scores

    def generate_with_staggered_eos(*args, **options):
        options["logits_processor"] = LogitsProcessorList([StaggeredEOS()])
        return generate(*args, **options)

    model.generate = generate_with_staggered_eos
    try:
        return original_sample(model, tokenizer, prompts, cap, temperature, **kwargs)
    finally:
        model.generate = generate

zero3.sample = staggered_sample
original_rollout = zero3.CollectiveRollouts.rollout

def trajectories(self, model, tokenizer, tasks, stage, *, seed, **kwargs):
    if not kwargs["temperature"]:
        self.adapter.stops = [2]
        rows = original_rollout(
            self, model, tokenizer, tasks, stage, seed=seed, **kwargs
        )
        assert len(rows) == 1 and rows[0].tokens[-1] == 2
        assert sum(rows[0].mask) == 1 and not rows[0].truncated
        return rows
    step = seed % 1000000 // 6
    rows = []
    for i, task in enumerate(tasks):
        tokens = [3, 4, (5 if i % 2 else 6), 2]
        mask = [False, False, True, i < 4]
        reward = i % 2 if step == 1 or (step == 0 and i // 2 != 1) else 0
        rows.append(Trajectory(task, tokens, mask, reward))
    return rows

zero3.CollectiveRollouts.rollout = trajectories
main()
""")
    results = []
    for world in (1, 2):
        output = tmp_path / f"world-{world}"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(world),
                str(script),
                str(recipe),
                "--backend",
                "zero3",
                "--out",
                str(output),
            ],
            check=True,
            timeout=300,
        )
        report = json.loads((output / "report.json").read_text())
        steps = report["stages"]["grpo"]["steps"]
        assert [step["policy_updates"] for step in steps] == [2, 2, 0]
        assert all(step["sources"]["math"]["episodes"] == 6 for step in steps)
        results.append((steps, AutoModelForCausalLM.from_pretrained(output / "grpo")))

    (ref_steps, reference), (dist_steps, distributed) = results
    for a, b in zip(ref_steps, dist_steps, strict=True):
        assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=0.025)
        assert a["loss"] == pytest.approx(b["loss"], abs=0.002)
    torch.testing.assert_close(
        reference.state_dict(),
        distributed.state_dict(),
        atol=0.0007,
        rtol=0.02,
    )
