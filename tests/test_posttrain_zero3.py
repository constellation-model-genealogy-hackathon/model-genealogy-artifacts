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
    parsed = read_posttrain_recipe(recipe)
    validate_backend(parsed, "zero3")
    parsed.stages[0]["rollout_backend"] = "gathered_transformers"
    validate_backend(parsed, "zero3")
    with pytest.raises(ValueError, match="requires the ZeRO-3 backend"):
        validate_backend(parsed, "single")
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
@pytest.mark.parametrize("placement", ["cpu", "hybrid"])
def test_zero3_stages_and_resume(tiny_gpt_oss, tmp_path, placement):
    import yaml

    path, original = tiny_gpt_oss
    datasets = {}
    for i, name in enumerate(("sft", "other", "heldout")):
        data = tmp_path / f"{name}.jsonl"
        data.write_text(
            "".join(
                json.dumps(
                    {
                        "id": f"{name}-{j}",
                        "prompt": ("two " if name == "heldout" else "one ") * (j + 1),
                        "completion": "two " * (i + 1),
                    }
                )
                + "\n"
                for j in range(4)
            )
        )
        datasets[name] = {"kind": "sft_jsonl", "path": str(data), "num_samples": 4}
    recipe = tmp_path / "recipe.yaml"
    stage = {
        "kind": "sft",
        "mix": {"sft": 0.5, "other": 0.5},
        "steps": 2,
        "batch_size": 3,
        "micro_batch_size": 1,
        "context": 16,
        "lr": 0.01,
        "checkpoint_every": 1,
        "schedule": "linear",
        "evaluate_at": [1],
    }
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "model": {"checkpoint": str(path), "activation_checkpointing": True},
                "datasets": datasets,
                "evaluations": {
                    "heldout": {"limit": 3, "context": 16, "batch_size": 2}
                },
                "stages": [dict(stage, name=name) for name in ("first", "second")],
            }
        )
    )
    from genealogy_artifacts.posttrain_cache import prepare_cache

    cache = tmp_path / "cache"
    prepare_cache(read_posttrain_recipe(recipe), cache)
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        os.environ["POSTTRAIN_ZERO3_CUDA"],
    ]
    common = [
        str(recipe),
        "--backend",
        "zero3",
        "--optimizer-placement",
        placement,
        "--sft-cache",
        str(cache),
    ]
    hook = tmp_path / "interrupted.py"
    hook.write_text("""
import os
import torch
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
from genealogy_artifacts import posttrain_zero3 as zero3
from genealogy_artifacts.posttrain import main

original_config = zero3.engine_config
def tiny_subgroups(stage, world, placement):
    config = original_config(stage, world, placement)
    config["zero_optimization"]["sub_group_size"] = 256
    return config
zero3.engine_config = tiny_subgroups

original_load = zero3.load_sharded
def load_and_check(*args, **kwargs):
    model = original_load(*args, **kwargs)
    expected = GptOssRotaryEmbedding(model.config)
    torch.testing.assert_close(
        model.model.rotary_emb.inv_freq.cpu(), expected.inv_freq, rtol=0, atol=0
    )
    return model
zero3.load_sharded = load_and_check

if os.environ["INTERRUPT_AT"] == "control":
    from deepspeed.utils import safe_get_full_grad
    original_update = zero3.update
    saved_grads = False
    def record_gradients(engine, mesh, tokenizer, stage, minibatches, info):
        global saved_grads
        if saved_grads:
            return original_update(engine, mesh, tokenizer, stage, minibatches, info)
        old_step = engine.step
        def step(*args, **kwargs):
            gradients = {
                name: safe_get_full_grad(param).cpu()
                for name, param in engine.module.named_parameters()
            }
            if mesh.rank == 0:
                torch.save(gradients, os.environ["GRADIENT_FILE"])
            return old_step(*args, **kwargs)
        engine.step = step
        try:
            return original_update(engine, mesh, tokenizer, stage, minibatches, info)
        finally:
            engine.step = old_step
            saved_grads = True
    zero3.update = record_gradients

if os.environ["INTERRUPT_AT"] == "restore":
    original = zero3.HybridCheckpoint.restore
    def fail_restore(self, validated, step):
        original(self, validated, step)
        if self.rank == 0:
            raise OSError("injected restore interruption")
    zero3.HybridCheckpoint.restore = fail_restore
elif os.environ["INTERRUPT_AT"] == "sidecar":
    original = zero3.HybridCheckpoint.save
    def fail_sidecar(self, folder, step, lr):
        original(self, folder, step, lr)
        if step == 2 and self.rank == 0:
            raise OSError("injected sidecar interruption")
    zero3.HybridCheckpoint.save = fail_sidecar
elif os.environ["INTERRUPT_AT"] == "save":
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
elif os.environ["INTERRUPT_AT"] == "recover":
    original = zero3.CollectiveRollouts.evaluate
    def no_replay(self, recipe, sources, phase):
        assert phase not in ("first", "second"), "committed evaluation was replayed"
        return original(self, recipe, sources, phase)
    zero3.CollectiveRollouts.evaluate = no_replay
main()
""")
    launch.append(str(hook))
    output = tmp_path / "out"
    gradient_file = tmp_path / "first-gradient.pt"
    subprocess.run(
        [*launch, *common, "--out", str(output)],
        check=True,
        timeout=300,
        env={
            **os.environ,
            "INTERRUPT_AT": "control",
            "GRADIENT_FILE": str(gradient_file),
        },
    )
    exported = AutoModelForCausalLM.from_pretrained(output / "second")
    for field in ("mlp.experts.gate_up_proj", "self_attn.q_proj.weight"):
        name = f"model.layers.0.{field}"
        source, trained = original.get_parameter(name), exported.get_parameter(name)
        assert trained.isfinite().all() and (source != trained).any()

    interrupted = tmp_path / "interrupted"
    options = [*common, "--out", str(interrupted)]
    interruption_points = [("save", 0, 1, [])]
    if placement == "hybrid":
        interruption_points = [("sidecar", 0, 1, []), ("restore", 0, 1, ["--resume"])]
    for point, stage_index, step, resume_args in (
        *interruption_points,
        ("export", 0, 2, ["--resume"]),
        ("publish", 0, 2, ["--resume"]),
        ("final-export", 1, 2, ["--resume"]),
    ):
        call = subprocess.run(
            [*launch, *options, *resume_args],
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
        [*launch, *options, "--resume"],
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

    def training_trace(root):
        report = json.loads((root / "report.json").read_text())
        assert report["initial_evaluation"]["heldout"]["supervised_tokens"] == 12
        return [
            (row["sample_ids"], row["lr"], row["loss"])
            for stage in report["stages"].values()
            for row in stage["steps"]
        ]

    trace = training_trace(output)
    assert trace == training_trace(interrupted)

    from genealogy_artifacts.posttrain_cache import load_tokenizer, open_cache
    from genealogy_artifacts.posttrain_updates import sft_nll

    tokenizer = load_tokenizer(path)
    _, data = open_cache(read_posttrain_recipe(recipe), cache, tokenizer)
    sample_ids, _, loss = trace[0]
    rows = [data[name][int(key.rsplit("-", 1)[-1])] for name, key in sample_ids]
    reference_nll = sft_nll(original.float().train(), tokenizer, rows).mean()
    reference_nll.backward()
    assert loss == pytest.approx(reference_nll.item(), abs=0.005)
    gradients = torch.load(gradient_file, weights_only=True)
    for name, param in original.named_parameters():
        torch.testing.assert_close(gradients[name], param.grad, atol=0.004, rtol=0.02)

    for root in (output, interrupted):
        report = json.loads((root / "report.json").read_text())
        assert report["run_timing"]["sft_supervised_tokens_per_second"] > 0
        assert report["run_timing"]["active_seconds"] >= sum(
            report["stage_active_seconds"].values()
        )
    if placement == "hybrid":
        for original_shard, resumed_shard in zip(
            optimizer_shards(output), optimizer_shards(interrupted), strict=True
        ):
            rank = int(original_shard.name.split("_rank_")[1].split("_")[0])
            sidecar = f"hybrid-{rank}"
            assert (original_shard.parent / f"{sidecar}.bin").read_bytes() == (
                resumed_shard.parent / f"{sidecar}.bin"
            ).read_bytes()
            metadata = json.loads(
                (original_shard.parent / f"{sidecar}.json").read_text()
            )
            resumed_metadata = json.loads(
                (resumed_shard.parent / f"{sidecar}.json").read_text()
            )
            assert metadata.pop("tag") == original_shard.parent.name
            assert resumed_metadata.pop("tag") == resumed_shard.parent.name
            assert metadata == resumed_metadata
            assert metadata["groups"] and all(
                group["step"] == 2 for group in metadata["groups"]
            )
            assert metadata["lr"] == 0.005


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


def test_uneven_sft_rank_batches_match_dense_gradient(tiny_gpt_oss):
    from array import array

    from genealogy_artifacts.posttrain_data import Example
    from genealogy_artifacts.posttrain_updates import sft_nll
    from genealogy_artifacts.posttrain_zero3 import dummy_logps, sft_plan

    _, model = tiny_gpt_oss
    model = model.float()
    tokenizer = SimpleNamespace(pad_token_id=1)
    rows = [
        Example("long", array("i", [3, 4, 5, 6]), array("i", [-100, -100, 5, 6])),
        Example("short", array("i", [3, 4, 5]), array("i", [-100, -100, 5])),
        Example("masked", array("i", [3, 6, 5, 4]), array("i", [-100, 6, -100, 4])),
    ]
    batch = list(zip(("first", "second", "second"), rows, strict=True))
    world = 4
    (targets, counts, _, inputs), shards = sft_plan(
        batch, {"context": 8, "micro_batch_size": 2}, world
    )
    assert (targets, inputs) == (5, 11)
    assert counts["second"]["examples"] == 2
    assert [len(shard) for shard in shards] == [1, 1, 1, 0]
    dense = sft_nll(model, tokenizer, rows).sum() / targets
    dense.backward()
    dense_grads = [param.grad.clone() for param in model.parameters()]
    grads = [torch.zeros_like(param) for param in model.parameters()]
    total = 0
    for minibatches in shards:
        model.zero_grad()
        loss = (
            sft_nll(
                model, tokenizer, [row for _, row in minibatches[0]], backend="selected"
            ).sum()
            if minibatches
            else dummy_logps(model, tokenizer, 1, model).sum() * 0
        )
        total += loss.detach() / targets
        (loss * world / targets).backward()
        for grad, param in zip(grads, model.parameters(), strict=True):
            grad.add_(param.grad / world)
    torch.testing.assert_close(total, dense)
    for expected, actual in zip(dense_grads, grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-4)


def test_cache_mixed_frozen_text_exact_labels_and_context(tiny_gpt_oss, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from transformers import AutoTokenizer

    from genealogy_artifacts.posttrain_cache import (
        load_tokenizer,
        open_cache,
        prepare_cache,
    )
    from genealogy_artifacts.recipe import checksum

    model_path, _ = tiny_gpt_oss
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} "
        "{% if m.role == 'assistant' and m.thinking is defined %}"
        "{{ m.thinking }} {% endif %}{{ m.content }} "
        "{% if m.role == 'assistant' %}[eos] {% endif %}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
        "{# Harmony <|channel|> #}"
    )
    tokenizer.save_pretrained(model_path)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    shard = frozen / "part-0.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "request_id": "teacher-id",
                    "prompt": "one",
                    "final_answer": "two",
                    "visible_reasoning": "one one",
                    "input_ids": [3, 5, 4, 6, 2],
                    "labels": [-100, -100, -100, -100, 2],
                }
            ]
        ),
        shard,
    )
    approved = "4" * 64
    (frozen / "dataset.json").write_text(
        json.dumps(
            {
                "recipe_sha256": approved,
                "split": "development",
                "tokenizer": {
                    "tokenizer.json": checksum(model_path / "tokenizer.json")
                },
                "shards": [{"file": shard.name, "sha256": checksum(shard), "rows": 1}],
            }
        )
    )
    eval_file = tmp_path / "heldout.jsonl"
    eval_file.write_text(
        json.dumps(
            {
                "id": "heldout",
                "prompt": "two",
                "completion": "one",
            }
        )
        + "\n"
    )
    source = {"path": str(frozen), "approved_recipe_sha256": approved, "num_samples": 1}
    recipe_file = tmp_path / "recipe.yaml"
    config = {
        "version": 2,
        "model": {"checkpoint": str(model_path)},
        "datasets": {
            "exact": {"kind": "frozen", **source},
            "rerender": {"kind": "frozen_text", **source},
            "heldout": {"kind": "sft_jsonl", "path": str(eval_file)},
        },
        "stages": [
            {
                "name": "sft",
                "kind": "sft",
                "mix": {"exact": 0.5, "rerender": 0.5},
                "steps": 1,
                "batch_size": 2,
                "micro_batch_size": 1,
                "context": 16,
                "lr": 0.001,
            }
        ],
        "evaluations": {"heldout": {"context": 16, "limit": 1, "batch_size": 1}},
    }
    recipe_file.write_text(yaml.safe_dump(config))
    recipe = read_posttrain_recipe(recipe_file)
    cache = tmp_path / "cache"
    manifest = prepare_cache(recipe, cache)
    _, datasets = open_cache(recipe, cache, load_tokenizer(model_path))
    assert datasets["exact"][0].labels.tolist() == [-100, -100, -100, -100, 2]
    assert datasets["rerender"][0].key == "teacher-id"
    assert manifest["datasets"]["rerender"]["supervised_tokens"] == 4
    assert manifest["datasets"]["exact"]["supervised_tokens"] == 1
    assert datasets["heldout"][0].key == "heldout"

    config["datasets"]["rerender"]["visible_reasoning"] = False
    config["stages"][0]["context"] = 4
    recipe_file.write_text(yaml.safe_dump(config))
    changed = read_posttrain_recipe(recipe_file)
    with pytest.raises(ValueError, match="cache differs"):
        open_cache(changed, cache, load_tokenizer(model_path))
    smaller = tmp_path / "smaller"
    summary = prepare_cache(changed, smaller)
    assert summary["datasets"]["rerender"]["supervised_tokens"] == 2
    assert {
        (row["dataset"], row["row_id"])
        for row in map(
            json.loads, (smaller / "over-context.jsonl").read_text().splitlines()
        )
    } == {("exact", "teacher-id"), ("rerender", "teacher-id")}
    with pytest.raises(ValueError, match="exceeds context"):
        open_cache(changed, smaller, load_tokenizer(model_path))


@pytest.mark.skipif(
    not os.getenv("POSTTRAIN_ZERO3_CUDA"), reason="opt-in CUDA integration"
)
def test_apertus_text_zero3_stage(tiny_gpt_oss, tmp_path):
    import yaml
    from transformers import (
        Apertus1p5TextConfig,
        Apertus1p5TextForCausalLM,
        AutoTokenizer,
    )

    template_path, _ = tiny_gpt_oss
    path = tmp_path / "apertus"
    AutoTokenizer.from_pretrained(template_path).save_pretrained(path)
    original = Apertus1p5TextForCausalLM(
        Apertus1p5TextConfig(
            vocab_size=16,
            output_vocab_size=12,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            hidden_act="xielu",
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=3,
        )
    ).bfloat16()
    original.model.layers[0].mlp.act_fn.beta.fill_(0.625)
    original.save_pretrained(path)
    data = tmp_path / "apertus-sft.jsonl"
    data.write_text(json.dumps({"prompt": "one two", "completion": "two"}) + "\n")
    recipe = tmp_path / "apertus-sft.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "model": {"checkpoint": str(path), "activation_checkpointing": True},
                "datasets": {"training": {"kind": "sft_jsonl", "path": str(data)}},
                "stages": [
                    {
                        "name": "sft",
                        "kind": "sft",
                        "mix": {"training": 1},
                        "steps": 1,
                        "batch_size": 1,
                        "micro_batch_size": 1,
                        "context": 16,
                        "lr": 0.01,
                    }
                ],
            }
        )
    )
    output = tmp_path / "apertus-out"
    subprocess.run(
        [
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
        ],
        check=True,
        timeout=180,
    )
    trained = AutoModelForCausalLM.from_pretrained(output / "sft")
    projection = trained.model.layers[0].self_attn.q_proj.weight
    assert trained.config.model_type == "apertus1p5_text"
    assert trained.lm_head.weight.shape == (12, 32)
    torch.testing.assert_close(
        trained.model.layers[0].mlp.act_fn.beta,
        original.model.layers[0].mlp.act_fn.beta,
    )
    assert projection.dtype == torch.bfloat16
    assert projection.isfinite().all()
    assert (projection != original.model.layers[0].self_attn.q_proj.weight).any()


def test_host_preflight_reads_parent_cgroup_and_reclaimable_cache(
    tmp_path, monkeypatch
):
    from genealogy_artifacts import posttrain_zero3

    parent = tmp_path / "parent"
    leaf = parent / "leaf"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("max")
    (parent / "memory.max").write_text("1000000000")
    (parent / "memory.current").write_text("900000000")
    (parent / "memory.stat").write_text("anon 600000000\ninactive_file 250000000\n")
    monkeypatch.setattr(posttrain_zero3, "memory_cgroups", lambda: iter((leaf, parent)))
    observed = posttrain_zero3.host_resources(tmp_path)
    assert observed["cgroup_memory_limit"] == 1_000_000_000
    assert observed["usable_host_headroom_bytes"] == 350_000_000


def test_large_microbatch_uses_all_ranks():
    from genealogy_artifacts.posttrain_zero3 import sft_plan

    batch = [
        ("source", SimpleNamespace(key=i, tokens=[1, 2], labels=[-100, 2]))
        for i in range(32)
    ]
    for width in (1, 2, 8, 32):
        _, shards = sft_plan(batch, {"context": 8, "micro_batch_size": width}, 8)
        assert all(sum(map(len, rank)) == 4 for rank in shards)
        assert all(len(micro) <= width for rank in shards for micro in rank)


def test_cgroup_membership_relative_to_delegated_mount(tmp_path):
    from genealogy_artifacts.posttrain_zero3 import memory_cgroups

    membership = tmp_path / "membership"
    mountinfo = tmp_path / "mountinfo"
    mount = tmp_path / "cgroup"
    mountinfo.write_text(f"1 0 0:29 /pods/podX {mount} rw - cgroup2 cgroup rw\n")
    for path in ("/trainer/work", "/pods/podX/trainer/work"):
        membership.write_text(f"0::{path}\n")
        assert list(memory_cgroups(membership, mountinfo)) == [
            mount / "trainer" / "work",
            mount / "trainer",
            mount,
        ]


def test_120b_gpu_transients_include_full_precision_reduction():
    from genealogy_artifacts.posttrain_weights import construct_sharded_model
    from genealogy_artifacts.posttrain_zero3 import gpu_transient_bytes

    # GPT-OSS 120B dimensions, with no parameter storage allocated.
    config = GptOssConfig(
        hidden_size=2880,
        intermediate_size=2880,
        num_hidden_layers=36,
        num_local_experts=128,
        vocab_size=201088,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
    )
    with torch.device("meta"):
        model = construct_sharded_model(config)
    largest, transient = gpu_transient_bytes(model, 8, 25_000_000)
    assert largest == 2_123_366_400
    # The two expert matrices are gathered together in BF16 while one
    # full BF16 gradient and FP32 collective input can coexist.
    expert_elements = 3 * 128 * 2880 * 2880
    assert transient >= 6 * largest + 4 * expert_elements


def test_scoring_collective_prefetch_is_opt_in_and_reserves_workspace():
    from deepspeed.runtime.zero.config import DeepSpeedZeroConfig

    from genealogy_artifacts.posttrain_zero3 import engine_config, gpu_transient_bytes

    stage = {"max_grad_norm": 1.0, "lr": 1e-5, "weight_decay": 0.0}
    baseline = DeepSpeedZeroConfig(**engine_config(stage, 16)["zero_optimization"])
    stage.update(zero3_cpu_parameter_shards=True, zero3_overlap_comm=True)
    pipelined = DeepSpeedZeroConfig(**engine_config(stage, 16)["zero_optimization"])
    assert not baseline.overlap_comm and baseline.prefetch_bucket_size == 0
    assert pipelined.overlap_comm and pipelined.prefetch_bucket_size == 50_000_000
    assert pipelined.offload_param.pin_memory
    with torch.device("meta"):
        head = torch.nn.Linear(3072, 32_768, bias=False)
    original = gpu_transient_bytes(head, 16, baseline.reduce_bucket_size)
    overlap = gpu_transient_bytes(
        head,
        16,
        pipelined.reduce_bucket_size,
        prefetch_elements=pipelined.prefetch_bucket_size,
    )
    assert overlap[0] == original[0]
    assert overlap[1] - original[1] >= 4 * (head.weight.numel() + 50_000_000)


def test_scalar_timing_fixture_reserves_live_state_and_production_reserves_writes(
    tiny_gpt_oss, tmp_path, monkeypatch
):
    from genealogy_artifacts import posttrain_zero3 as zero

    mesh = SimpleNamespace(
        world=1,
        local_world=1,
        host_count=1,
        host_index=0,
        node_local_output=False,
        shard_root=lambda path: path,
        root=lambda f: f(),
        all=lambda f: f(),
        host_gather=lambda x: [x],
        gather_hosts=lambda x: [x],
        on_hosts=lambda f: f(),
    )
    config = {
        "zero_optimization": {
            "offload_optimizer": {"ratio": 1},
            "sub_group_size": 1000000,
            "reduce_bucket_size": 256,
        }
    }
    host = {"usable_host_headroom_bytes": 2**40, "scratch_available_bytes": 2**40}
    monkeypatch.setattr(zero, "host_resources", lambda path: host)
    monkeypatch.setattr(zero, "device_resources", lambda: {"free_bytes": 2**40})
    monkeypatch.setattr(zero, "gpu_topology", lambda devices: {"GPU0": {}})
    source, _ = tiny_gpt_oss
    args = (source, config, tmp_path, mesh)
    options = {"async_rl": True, "needs_restore": False, "committed_bytes": 0}
    layout, production = zero.preflight(*args, **options)
    host["scratch_available_bytes"] = 0
    same_layout, timing = zero.preflight(*args, **options, writes_checkpoints=False)
    total = sum(group["elements"] for group in layout)
    assert same_layout == layout
    assert timing["scratch_bytes_required"] == 0
    assert (
        timing["host_bytes_required"] == production["host_bytes_required"] - 12 * total
    )
    assert (
        timing["gpu_bytes_required_per_rank"]
        == production["gpu_bytes_required_per_rank"]
    )
    with pytest.raises(ValueError, match="Insufficient free scratch"):
        zero.preflight(*args, **options)
    with pytest.raises(ValueError, match="checkpoint workspace"):
        zero.preflight(*args, **options, extra_exports=1, writes_checkpoints=False)
    host["usable_host_headroom_bytes"] = timing["host_bytes_required"] - 1
    with pytest.raises(ValueError, match="Insufficient host"):
        zero.preflight(*args, **options, writes_checkpoints=False)


def test_checkpoint_receipt_rejects_same_size_swap(tmp_path):
    from genealogy_artifacts.posttrain_zero3 import (
        checkpoint_receipt,
        verify_checkpoint_file,
    )

    file = tmp_path / "hybrid-0.bin"
    file.write_bytes(b"stage A")
    receipt = checkpoint_receipt(file)
    file.write_bytes(b"stage B")
    verify_checkpoint_file(file, receipt, verify_digest=False)
    with pytest.raises(ValueError, match="Checkpoint file changed"):
        verify_checkpoint_file(file, receipt, verify_digest=True)


def test_sft_checks_input_and_output_vocab_once_per_source(tiny_gpt_oss, tmp_path):
    from genealogy_artifacts.posttrain_cache import load_tokenizer
    from genealogy_artifacts.posttrain_data import iter_sft

    path, _ = tiny_gpt_oss
    data = tmp_path / "samples.jsonl"
    data.write_text('{"id":"answer","prompt":"one","completion":"two"}\n')
    source = {"kind": "sft_jsonl", "path": str(data)}
    tokenizer = load_tokenizer(path)
    with pytest.raises(
        ValueError, match="label 6 outside the output vocabulary.*answer"
    ):
        list(iter_sft(source, tokenizer, path, vocab={"input": 7, "output": 6}))
    with pytest.raises(
        ValueError, match="input token 6 outside the input vocabulary.*answer"
    ):
        list(iter_sft(source, tokenizer, path, vocab={"input": 6, "output": 7}))


def test_tokenizer_override_checks_semantic_mapping(tiny_gpt_oss, tmp_path):
    import shutil

    from genealogy_artifacts.posttrain_cache import load_model_tokenizer

    path, _ = tiny_gpt_oss
    override = tmp_path / "original-assets"
    shutil.copytree(path, override)
    settings = {"checkpoint": str(path), "tokenizer": str(override)}
    assert load_model_tokenizer(settings).convert_tokens_to_ids("one") == 5
    file = override / "tokenizer.json"
    assets = json.loads(file.read_text())
    vocab = assets["model"]["vocab"]
    vocab["one"], vocab["two"] = vocab["two"], vocab["one"]
    file.write_text(json.dumps(assets))
    with pytest.raises(ValueError, match="differs from the checkpoint tokenizer"):
        load_model_tokenizer(settings)


@pytest.mark.parametrize("kind", ["sft_jsonl", "frozen_text"])
def test_sft_cache_and_uncached_reject_split_overlap(tiny_gpt_oss, tmp_path, kind):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from genealogy_artifacts.posttrain_cache import (
        load_sources,
        load_tokenizer,
        prepare_cache,
    )
    from genealogy_artifacts.posttrain_recipe import PostTrainRecipe
    from genealogy_artifacts.recipe import checksum

    path, _ = tiny_gpt_oss
    sources = {}
    approved = "a" * 64
    for name, answer in (("train", "one"), ("eval", "two")):
        if kind == "sft_jsonl":
            location = tmp_path / f"{name}.jsonl"
            location.write_text(
                json.dumps({"prompt": "one", "completion": answer}) + "\n"
            )
            sources[name] = {"kind": kind, "path": str(location)}
        else:
            location = tmp_path / name
            location.mkdir()
            file = location / "rows.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "request_id": name,
                            "family_id": "shared-family",
                            "prompt": f"{answer} one",
                            "final_answer": answer,
                            "visible_reasoning": "",
                        }
                    ]
                ),
                file,
            )
            (location / "dataset.json").write_text(
                json.dumps(
                    {
                        "recipe_sha256": approved,
                        "split": "development",
                        "shards": [
                            {"file": file.name, "sha256": checksum(file), "rows": 1}
                        ],
                    }
                )
            )
            sources[name] = {
                "kind": kind,
                "path": str(location),
                "approved_recipe_sha256": approved,
            }
    recipe = PostTrainRecipe(
        tmp_path / "recipe.yaml",
        {"checkpoint": str(path)},
        0,
        sources,
        [{"name": "sft", "mix": {"train": 1.0}, "context": 16}],
        {"eval": {"limit": 1, "context": 16}},
    )
    with pytest.raises(ValueError, match="Supervised train/evaluation overlap"):
        prepare_cache(recipe, tmp_path / "cache")
    with pytest.raises(ValueError, match="Supervised train/evaluation overlap"):
        load_sources(recipe, load_tokenizer(path), "2026-11-30")


@pytest.mark.skipif(
    not os.getenv("POSTTRAIN_ZERO3_CUDA"), reason="opt-in CUDA integration"
)
@pytest.mark.parametrize(
    "family,placement,cpu_shards",
    [
        ("apertus", "cpu", False),
        ("gpt_oss", "cpu_shared_grad", False),
        pytest.param("apertus", "cpu", True, id="apertus-cpu-shards"),
    ],
)
def test_apertus_async_rl_checkpoint_resume(
    tiny_gpt_oss, tmp_path, family, placement, cpu_shards
):
    """Hold rank writes through the next update, interrupt, then compare exact state."""
    import yaml
    from transformers import Apertus1p5TextConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_gpt_oss[0])
    base = tmp_path / "apertus"
    tokenizer.save_pretrained(base)
    config = Apertus1p5TextConfig(
        vocab_size=16,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=16384,
        bos_token_id=3,
        pad_token_id=1,
        eos_token_id=2,
    )
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(base)
    if family == "gpt_oss":
        base = tiny_gpt_oss[0]
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": "one", "answer": "two"}) + "\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "seed": 23,
                "model": {"checkpoint": str(base)},
                "datasets": {"math": {"kind": "dapo_math", "path": str(data)}},
                "stages": [
                    {
                        "name": "grpo",
                        "kind": "rl",
                        "mix": {"math": 1.0},
                        "steps": 2,
                        "batch_size": 2,
                        "samples_per_prompt": 2,
                        "micro_batch_size": 1,
                        "lr": 0.002,
                        "context": 16,
                        "max_new_tokens": 4,
                        "export_at": [1],
                        "checkpoint_every": 1,
                    }
                ],
            }
        )
    )
    hook = tmp_path / "hook.py"
    hook.write_text("""
import json, os, sys, threading
from pathlib import Path
from genealogy_artifacts import posttrain_zero3 as z
from genealogy_artifacts.posttrain import main
from genealogy_artifacts.posttrain_rollouts import Trajectory

mode = os.environ["CHECKPOINT_TEST"]
out = Path(sys.argv[sys.argv.index("--out") + 1])
started = threading.Event()
advanced = threading.Event()
def trajectories(self, model, tokenizer, tasks, stage, **kwargs):
    mask = [False, False, True, True]
    return [Trajectory(task, [3, 5, 5 + i % 2, 2], mask.copy(), float(i % 2))
            for i, task in enumerate(tasks)]
if os.environ.get("TEST_BORROWED") == "yes":
    native_rollout = trajectories
    def trajectories(*args, **kwargs):
        if started.is_set():
            advanced.set()
        return native_rollout(*args, **kwargs)
z.CollectiveRollouts.rollout = trajectories
native_write = z.SnapshotEngine.write
def write(snapshot):
    assert threading.current_thread() is not threading.main_thread()
    started.set()
    assert advanced.wait(60), "writer blocked the subsequent rollout or update"
    return native_write(snapshot)
original_update = z.update
updates = 0
def update(*args):
    global updates
    if updates and os.environ.get("TEST_BORROWED") != "yes":
        assert started.wait(30)
        assert json.loads((out / "resume-zero3.json").read_text())["step"] == 0
        assert not (out / "intermediate-checkpoints/grpo/step-000001").exists()
    result = original_update(*args)
    updates += 1
    if updates == 2:
        advanced.set()
    return result
save = z.save_checkpoint
def checkpoint(*args, **kw):
    if mode == "sync":
        kw["pending"] = None
    if mode == "interrupt" and args[3]["step"] == 2:
        assert (out / "intermediate-checkpoints/grpo/step-000001").is_dir()
        assert json.loads((out / "resume-zero3.json").read_text())["step"] == 1
        raise RuntimeError("interrupt after async publication")
    return save(*args, **kw)
z.save_checkpoint = checkpoint
if mode == "interrupt":
    z.SnapshotEngine.write = write
    z.update = update
if mode == "sync":
    export = z.export
    def synchronous(*args, **kw):
        kw.pop("pending", None)
        return export(*args, **kw)
    z.export = synchronous
main()
""")
    world = int(os.environ["POSTTRAIN_ZERO3_CUDA"])
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world}",
        str(hook),
        str(recipe),
        "--backend",
        "zero3",
    ]
    sync, resumed = tmp_path / "sync", tmp_path / "async"
    for mode, directory, extra in [
        ("sync", sync, []),
        ("interrupt", resumed, ["--optimizer-placement", placement]),
        ("resume", resumed, ["--resume", "--optimizer-placement", placement]),
    ]:
        if mode == "interrupt" and cpu_shards:
            document = yaml.safe_load(recipe.read_text())
            document["stages"][0]["zero3_cpu_parameter_shards"] = True
            recipe.write_text(yaml.safe_dump(document))
        run = subprocess.run(
            [*launch, "--out", str(directory), *extra],
            env={
                **os.environ,
                "CHECKPOINT_TEST": mode,
                "TEST_BORROWED": "yes" if placement == "cpu_shared_grad" else "no",
            },
            capture_output=True,
            text=True,
            timeout=300,
        )
        if mode == "interrupt":
            assert (
                run.returncode and "interrupt after async publication" in run.stderr
            ), run.stdout[-1500:] + run.stderr[-6000:]
        else:
            assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-6000:]
    for model in ["intermediate-checkpoints/grpo/step-000001", "grpo"]:
        expected = AutoModelForCausalLM.from_pretrained(sync / model)
        actual = AutoModelForCausalLM.from_pretrained(resumed / model)
        torch.testing.assert_close(
            expected.state_dict(), actual.state_dict(), rtol=0, atol=0
        )

    def shards(run):
        state = json.loads((run / "resume-zero3.json").read_text())
        return run / "zero-shards" / state["tag"]

    for name in sorted(shards(sync).glob("*optim_states.pt")):

        def optimizer(file):
            state = torch.load(file, map_location="cpu", weights_only=False)[
                "optimizer_state_dict"
            ]
            state["loss_scaler"] = vars(state["loss_scaler"])
            state["zero_stage"] = state["zero_stage"].value
            return state

        torch.testing.assert_close(
            optimizer(name), optimizer(shards(resumed) / name.name), rtol=0, atol=0
        )
    for rank in range(world):
        name = f"rng-{rank}.pt"
        expected = torch.load(shards(sync) / name)
        actual = torch.load(shards(resumed) / name)
        assert actual.keys() == expected.keys()
        for key in ("python", "numpy"):
            assert actual[key] == expected[key]
        for key in ("torch", "cuda"):
            assert torch.equal(actual[key], expected[key])


def _expert_rollout_rank(rank, world, model_path, rendezvous):
    from datetime import timedelta

    import deepspeed
    import torch.distributed as dist
    from transformers import AutoTokenizer

    from genealogy_artifacts.posttrain_expert_rollout import ModelParallelSampler
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler
    from genealogy_artifacts.posttrain_weights import load_sharded
    from genealogy_artifacts.posttrain_zero3 import (
        Mesh,
        engine_config,
        gathered_rollout,
        rollout_weight_context,
    )

    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29500",
    )
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=4),
        device_id=torch.device("cuda", rank),
    )
    try:
        mesh = Mesh()
        cfg = engine_config(
            {"lr": 0.002, "weight_decay": 0.0, "max_grad_norm": 1.0}, world
        )
        model = load_sharded(model_path, cfg, mesh=mesh, activation_checkpointing=False)
        engine, _, _, _ = deepspeed.initialize(model=model, config=cfg)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        stage = {
            "rollout_backend": "expert_parallel_envscaler",
            "rollout_decode": "cuda_graph_pipelined",
        }
        inputs = torch.tensor([[3, 4, 6, 5], [5, 6, 3, 4]], device=model.device)
        prompts = [[3, 5, 6], [3, 6, 5, 4], [3, 5, 6]]
        shards = [p for name, p in model.named_parameters() if ".mlp.experts." in name]
        for _ in range(2):
            model.eval()
            with torch.no_grad(), gathered_rollout(engine):
                reference = model(input_ids=inputs, use_cache=False).logits.clone()
                greedy = GraphSampler([2])(model, tokenizer, prompts, 19, 0)
            mesh.all(lambda: _assert_zero_placeholders(shards))
            with rollout_weight_context(engine, mesh, stage):
                actual = model(input_ids=inputs, use_cache=False).logits
                torch.testing.assert_close(actual, reference, atol=0.003, rtol=0.025)
                assert all(p.data_ptr() == p.ds_tensor.data_ptr() for p in shards)
                sampler = ModelParallelSampler(mesh, [2], stage)
                torch.manual_seed(147 + rank)
                if rank:
                    sampler.participate(model, tokenizer)
                else:
                    try:
                        assert sampler(model, tokenizer, prompts, 19, 0) == greedy
                        sampled = sampler(model, tokenizer, prompts[:2], 12, 0.8)
                        assert all(tokens for tokens, _ in sampled)
                    finally:
                        mesh.broadcast(None)
                assert sampler.metrics["decode_graph_captures"] > 0
            mesh.all(lambda: _assert_zero_placeholders(shards))
            model.train()
            before = [p.ds_tensor.clone() for p in shards]
            task = Task("expert-routing", [3, 4])
            item = Trajectory(task, [3, 4, 5, 6], [False, False, True, True])
            from genealogy_artifacts.posttrain_updates import rl_objective

            objective, _ = rl_objective(
                model,
                tokenizer,
                dict(logprob_backend="selected", temperature=0.8, clip_ratio=0.2),
                [(item, 1.0)],
                None,
                forward=engine,
            )
            engine.backward(objective)
            engine.step()
            assert 0 < engine.get_global_grad_norm() < float("inf")
            updated = torch.tensor(
                any(
                    not torch.equal(p.ds_tensor, old)
                    for p, old in zip(shards, before, strict=True)
                ),
                device=model.device,
            )
            dist.all_reduce(updated, op=dist.ReduceOp.MAX)
            assert updated.item()
    finally:
        dist.destroy_process_group()


def _assert_zero_placeholders(shards):
    assert all(p.numel() == 0 for p in shards)


@pytest.mark.skipif(
    os.getenv("POSTTRAIN_ZERO3_CUDA") != "2", reason="requires two CUDA GPUs"
)
def test_expert_parallel_graph_replay_and_grpo_on_live_zero_shards(
    tiny_gpt_oss, tmp_path
):
    path, _ = tiny_gpt_oss
    torch.multiprocessing.spawn(
        _expert_rollout_rank,
        args=(2, path, (tmp_path / "ep-rendezvous").as_uri()),
        nprocs=2,
    )
