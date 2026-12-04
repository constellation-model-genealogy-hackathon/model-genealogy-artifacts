import json
import shutil
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Apertus1p5TextConfig,
    Apertus1p5TextForCausalLM,
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from genealogy_artifacts.lora import (
    adapter_parameters,
    attach_lora,
    initial_adapter_factors,
    load_adapter,
    save_adapter,
)
from genealogy_artifacts.posttrain import load_policy, main, run
from genealogy_artifacts.posttrain_data import encode_sft, iter_sft, stage_batches
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe, source_schedule
from genealogy_artifacts.posttrain_rollouts import rollout
from genealogy_artifacts.posttrain_updates import (
    group_advantages,
    ratio_loss,
    update_sft,
)


def test_mix_quotas_and_resume_suffix():
    mix = {"a": 0.5, "b": 0.2, "c": 0.3}
    rows = source_schedule(mix, 100, 1)
    assert {name: rows.count(name) for name in mix} == {"a": 50, "b": 20, "c": 30}
    spec = {"mix": mix, "steps": 20, "batch_size": 5}
    datasets = {name: list(range(3)) for name in mix}
    batches = list(stage_batches(spec, datasets, 1))
    assert list(stage_batches(spec, datasets, 1, 5)) == batches[5:]
    for name in mix:
        draws = [row for batch in batches for source, row in batch if source == name]
        for offset in range(0, len(draws), 3):
            cycle = draws[offset : offset + 3]
            assert len(set(cycle)) == len(cycle)


def test_group_advantages_and_clipping():
    assert group_advantages([1, 0, 0, 1, 0, 0], 2) == [1, -1, -1, 1, 0, 0]
    old = torch.zeros(4)
    ratios = torch.tensor([2.0, 0.5, 2.0, 0.5]).log()
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])
    torch.testing.assert_close(
        ratio_loss(ratios, old, advantages, 0.2), torch.tensor([-1.2, -0.5, 2.0, 0.8])
    )


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "tiny"
    vocab = [
        "[UNK]",
        "[PAD]",
        "[BOS]",
        "[EOS]",
        "user",
        "assistant",
        "what",
        "is",
        "two",
        "Answer",
        "2",
        "hello",
        "world",
        "four",
        "4",
        ":",
    ]
    raw = Tokenizer(
        WordLevel({value: i for i, value in enumerate(vocab)}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} "
            "{% if m.role == 'assistant' %}[EOS] {% endif %}{% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    tokenizer.save_pretrained(path)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            eos_token_id=3,
            pad_token_id=1,
        )
    )
    model.save_pretrained(path)
    return path, tokenizer, model


def test_assistant_only_labels_across_turns(checkpoint):
    _, tokenizer, _ = checkpoint
    ids, labels = encode_sft(
        tokenizer,
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
                {"role": "user", "content": "two"},
                {"role": "assistant", "content": "four"},
            ]
        },
    )
    assert tokenizer.convert_ids_to_tokens(ids) == [
        "user",
        "hello",
        "assistant",
        "world",
        "[EOS]",
        "user",
        "two",
        "assistant",
        "four",
        "[EOS]",
    ]
    assert [i for i, value in enumerate(labels) if value >= 0] == [3, 4, 8, 9]


@pytest.mark.parametrize("gemma", [False, True])
def test_frozen_text_preserves_reasoning_for_student_templates(
    checkpoint, monkeypatch, gemma
):
    _, tokenizer, _ = checkpoint
    if gemma:
        tokenizer.chat_template = (
            "{# Reasoning comes from reasoning_content or reasoning. #}"
            "{% if enable_thinking %}what {% endif %}"
            "{% for m in messages %}{{ m.role }} "
            "{% if m.get('reasoning') %}<|channel>thought {{ m.reasoning }} {% endif %}"
            "{{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant "
            "{% if not enable_thinking %}four {% endif %}{% endif %}"
        )
    row = {"prompt": "hello", "visible_reasoning": "world", "final_answer": "two"}
    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_data.frozen_examples", lambda *_, **__: [row]
    )
    source = {"kind": "frozen_text", "path": "fixture"}
    (example,) = iter_sft(source, tokenizer, None)
    target = tokenizer.convert_ids_to_tokens(
        [label for label in example.labels if label >= 0]
    )
    assert target.index("world") < target.index("two")
    assert "hello" not in target and "what" not in target


def quota_events(capsys):
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    for event in events:
        if event.get("event") == "stage_dataset_quotas":
            updates = [
                update
                for update in events
                if update.get("stage") == event["stage"] and "step" in update
            ]
            assert all(events.index(event) < events.index(update) for update in updates)
    return [event for event in events if event.get("event") == "stage_dataset_quotas"]


def test_two_stage_recipe_runs_and_reopens(tmp_path, checkpoint, monkeypatch, capsys):
    from genealogy_artifacts import posttrain

    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_data.math_reward",
        lambda text, answer, _key: float(text.strip() == answer),
    )
    sft_row = '{"prompt":"what is two","completion":"Answer: 2"}\n'
    rl_row = '{"prompt":"what is four","solution":"4"}\n'
    for name, rows in {
        "sft": sft_row * 2,
        "sft-other": sft_row * 3,
        "rl": rl_row * 2,
        "rl-other": rl_row * 2,
        "eval": '{"prompt":"what is two now","solution":"2"}\n',
    }.items():
        (tmp_path / f"{name}.jsonl").write_text(rows)
    path = tmp_path / "recipe.yaml"
    path.write_text("""
version: 2
seed: 3
model: {checkpoint: tiny, lora: {}}
datasets:
  sft: {kind: sft_jsonl, path: sft.jsonl, num_samples: 2}
  sft-other: {kind: sft_jsonl, path: sft-other.jsonl}
  rl: {kind: dapo_math, path: rl.jsonl}
  rl-other: {kind: dapo_math, path: rl-other.jsonl, num_samples: 2}
  eval: {kind: dapo_math, path: eval.jsonl}
stages:
  - {name: sft-pass, kind: sft, mix: {sft: 0.6, sft-other: 0.4}, steps: 6,
     batch_size: 2, micro_batch_size: 2, context: 128, lr: 0.005}
  - {name: rl-pass, kind: rl, mix: {rl: 0.7, rl-other: 0.3}, steps: 5, batch_size: 2,
     max_new_tokens: 2, micro_batch_size: 2, context: 128, lr: 0.001,
     samples_per_prompt: 2, evaluate_at: [1], rollout_backend: cached,
     logprob_backend: selected}
evaluations:
  eval: {limit: 1, max_new_tokens: 2, context: 128}
""")
    recipe = read_posttrain_recipe(path)
    assert recipe.model["lora"] == {
        "r": 16,
        "alpha": 32,
        "targets": ["q_proj", "v_proj"],
        "init": "random",
    }
    model, _ = load_policy(recipe.model, torch.device("cpu"))
    for name, value in adapter_parameters(model).items():
        assert value.requires_grad
        assert bool(torch.count_nonzero(value)) == name.endswith("lora_A")
    assert all(
        not value.requires_grad
        for name, value in model.named_parameters()
        if name not in adapter_parameters(model)
    )

    update = posttrain.update_rl
    reference_batches = []
    interrupted_batches = []

    def track(model, tokenizer, stage, batch, *args, **kwargs):
        reference_batches.append([(name, task.key) for name, task in batch])
        return update(model, tokenizer, stage, batch, *args, **kwargs)

    monkeypatch.setattr(posttrain, "update_rl", track)
    report = run(recipe, tmp_path / "out", device="cpu")
    sft_log, rl_log = quota_events(capsys)
    assert sft_log["draw_unit"] == "examples"
    assert rl_log["draw_unit"] == "prompts"
    for event, expected in [
        (sft_log, {"sft": (2, 7, 3, 1), "sft-other": (3, 5, 1, 2)}),
        (rl_log, {"rl": (2, 7, 3, 1), "rl-other": (2, 3, 1, 1)}),
    ]:
        actual = report["stages"][event["stage"]]["totals"]
        for name, (rows, draws, full_epochs, partial_rows) in expected.items():
            quota = event["datasets"][name]
            assert quota["rows"] == rows and quota["draws"] == draws
            assert quota["full_epochs"] == full_epochs
            assert quota["partial_rows"] == partial_rows
            assert quota["epochs"] == draws / rows
            if event["draw_unit"] == "prompts":
                assert draws == actual[name]["prompt_groups"]
                assert quota["rollouts"] == actual[name]["episodes"] == draws * 2
            else:
                assert draws == actual[name]["examples"]
                assert "rollouts" not in quota

    assert report["initial_evaluation"]["eval"]["count"] == 1
    stage = report["stages"]["rl-pass"]
    assert (
        stage["intermediate_evaluations"]["1"]["eval"]["task_ids"]
        == (report["initial_evaluation"]["eval"]["task_ids"])
    )
    assert (tmp_path / "out/rl-pass/adapter_model.safetensors").is_file()
    assert run(recipe, tmp_path / "out", resume=True, device="cpu") == report

    def track_interruption(model, tokenizer, stage, batch, *args, **kwargs):
        interrupted_batches.append([(name, task.key) for name, task in batch])
        return update(model, tokenizer, stage, batch, *args, **kwargs)

    def interrupt(*args, **kwargs):
        if interrupted_batches:
            raise InterruptedError()
        return track_interruption(*args, **kwargs)

    second = tmp_path / "interrupted"
    monkeypatch.setattr(posttrain, "update_rl", interrupt)
    with pytest.raises(InterruptedError):
        run(recipe, second, device="cpu")
    capsys.readouterr()
    monkeypatch.setattr(posttrain, "update_rl", track_interruption)
    resumed = run(recipe, second, resume=True, device="cpu")
    (remaining_log,) = quota_events(capsys)
    assert remaining_log["stage"] == "rl-pass"
    consumed = Counter(name for name, _ in reference_batches[0])
    for name, quota in remaining_log["datasets"].items():
        expected = rl_log["datasets"][name]["draws"] - consumed[name]
        assert quota["draws_remaining"] == expected
        assert quota["rollouts_remaining"] == expected * 2
    assert interrupted_batches == reference_batches
    resumed_stage = resumed["stages"]["rl-pass"]
    assert resumed_stage["totals"] == stage["totals"]
    assert resumed_stage["evaluation"] == stage["evaluation"]
    assert (
        resumed_stage["intermediate_evaluations"] == stage["intermediate_evaluations"]
    )
    assert (second / "rl-pass/adapter_model.safetensors").read_bytes() == (
        tmp_path / "out/rl-pass/adapter_model.safetensors"
    ).read_bytes()

    path.write_text(path.read_text().replace("sft: 0.6", "sft: 0.5"))
    with pytest.raises(ValueError, match="sum to 1"):
        read_posttrain_recipe(path)


def test_tool_observation_is_not_supervised(checkpoint, monkeypatch):
    _, tokenizer, model = checkpoint
    from genealogy_artifacts.posttrain_data import Task

    calls = []

    def request(_client, _agent, operation, **payload):
        calls.append((operation, payload))
        if operation == "reset":
            return {
                "session": "episode",
                "introduction": "hello",
                "tools": [],
                "task": "two",
            }
        if operation == "step" and payload["action"]["name"] == "read":
            return {"done": False, "observation": "four"}
        if operation == "step":
            return {"done": True, "reward": 1}
        return {"closed": True}

    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_rollouts.request_worker", request
    )
    actions = iter(
        [{"name": "read", "arguments": {}}, {"name": "finish", "arguments": {}}]
    )
    texts = []

    def sampler(*_args):
        texts.append(json.dumps(next(actions)))
        return [([13, 3], False)]

    # The sentinel token IDs stand for the two tool actions.
    decode = tokenizer.decode
    monkeypatch.setattr(
        tokenizer,
        "decode",
        lambda ids, **kwargs: texts[-1] if ids == [13, 3] else decode(ids, **kwargs),
    )
    task = Task("x", [], agent={"max_turns": 2, "max_observation_tokens": 10})
    trajectories = rollout(
        model,
        tokenizer,
        [task],
        {"context": 512, "max_new_tokens": 10, "rollout_batch_size": 1},
        temperature=1,
        seed=1,
        sampler=sampler,
    )
    (item,) = trajectories
    assert item.reward == 1
    assert sum(item.mask) == 4
    assert [op for op, _ in calls] == ["reset", "step", "step", "close"]
    positions = [i for i, flag in enumerate(item.mask) if flag]
    assert positions[2] > positions[1] + 1


def test_selected_head_matches_dense_values_and_gradients(checkpoint):
    from genealogy_artifacts.posttrain_updates import token_logps

    _, tokenizer, model = checkpoint
    rows = [[4, 6, 9, 10, 3], [4, 13, 14]]
    masks = [[False, False, True, False, True], [False, False, True]]
    values, gradients = {}, {}
    parameters = (model.model.layers[0].self_attn.q_proj.weight, model.lm_head.weight)
    for backend in ("dense", "selected"):
        values[backend] = token_logps(
            model,
            rows,
            masks,
            tokenizer.pad_token_id,
            temperature=0.85,
            backend=backend,
        )
        gradients[backend] = torch.autograd.grad(values[backend].sum(), parameters)
    torch.testing.assert_close(values["dense"], values["selected"])
    torch.testing.assert_close(gradients["dense"], gradients["selected"])


def test_cached_sampler_matches_reference_on_overlapping_prefixes(checkpoint):
    from genealogy_artifacts.posttrain_rollouts import sample, sample_cached

    _, tokenizer, model = checkpoint
    rows = [[4, 6, 9], [4, 6, 9], [4, 13], [4, 6, 9], [4, 7, 8, 11, 12]]
    for temperature in (0, 0.8):
        torch.manual_seed(13)
        reference = sample(model, tokenizer, rows, 8, temperature)
        torch.manual_seed(13)
        cached = sample_cached(model, tokenizer, rows, 8, temperature)
        assert cached == reference
        if temperature:
            assert len(set(tuple(cached[index][0]) for index in (0, 1, 3))) > 1


def test_rl_moves_probability_toward_rewarded_sample(checkpoint, monkeypatch):
    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory
    from genealogy_artifacts.posttrain_updates import token_logps, update_rl

    _, tokenizer, model = checkpoint
    task = Task("math-problem", [])
    tokens = [[4, 5, 10], [4, 5, 14]]
    flags = [[False, False, True], [False, False, True]]
    generated = [
        Trajectory(task, row, mask, reward=1 - i)
        for i, (row, mask) in enumerate(zip(tokens, flags, strict=True))
    ]
    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_updates.rollout", lambda *_a, **_k: generated
    )
    before = token_logps(model, tokens, flags, tokenizer.pad_token_id).detach()
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    metrics = update_rl(
        model,
        tokenizer,
        {
            "samples_per_prompt": 2,
            "micro_batch_size": 1,
            "update_epochs": 2,
            "clip_ratio": 0.2,
            "max_grad_norm": 1,
            "temperature": 1,
            "logprob_backend": "selected",
        },
        [("math", task)],
        optimizer,
        params,
        seed=0,
    )
    after = token_logps(model, tokens, flags, tokenizer.pad_token_id)
    assert metrics["sources"]["math"]["mixed_reward_groups"] == 1
    assert metrics["policy_updates"] == 2
    assert after[0] > before[0]
    assert after[1] < before[1]


def test_nemotron_count_keyword_lists():
    pytest.importorskip("verifiable_instructions")
    from genealogy_artifacts.posttrain_data import instruction_task

    task = instruction_task(
        {
            "id": 7,
            "prompt": "Write a line with apple once and pear twice.",
            "instruction_id_list": ["count:count_increment_word"],
            "kwargs": [{"keyword1": ["apple"], "keyword2": ["pear"]}],
        },
        "7",
        nemotron=True,
    )
    assert task.score("Apple, pear, pear.") == 1
    assert task.score("Apple and pear.") == 0


def sft_recipe(tmp_path, model="checkpoint: tiny", *, version=2):
    (tmp_path / "sft.jsonl").write_text(
        '{"prompt":"what is two","completion":"Answer: 2"}\n'
        '\n{"prompt":"what is four","completion":"Answer: 4"}\n'
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(f"""
version: {version}
seed: 31
model: {{{model}}}
datasets:
  sft: {{kind: sft_jsonl, path: sft.jsonl, num_samples: 2}}
stages:
  - {{name: supervised, kind: sft, mix: {{sft: 1}}, steps: 5, batch_size: 1,
     micro_batch_size: 1, context: 128, lr: 0.005, checkpoint_every: 1}}
""")
    return recipe


@pytest.mark.parametrize("model", ["checkpoint: tiny", "checkpoint: tiny, lora: null"])
def test_full_fine_tuning_defaults(tmp_path, checkpoint, model):
    _, _, base = checkpoint
    recipe = read_posttrain_recipe(sft_recipe(tmp_path, model))
    assert recipe.model["lora"] is None
    policy, _ = load_policy(recipe.model, torch.device("cpu"))
    assert all(param.requires_grad for param in policy.parameters())
    assert not adapter_parameters(policy)
    run(recipe, tmp_path / "out", device="cpu")
    trained = LlamaForCausalLM.from_pretrained(tmp_path / "out/supervised")
    assert not torch.equal(trained.lm_head.weight, base.lm_head.weight)


def test_load_policy_accepts_direct_legacy_settings(checkpoint):
    path, _, base = checkpoint
    settings = {
        "checkpoint": path,
        "activation_checkpointing": True,
        "method": "lora",
        "lora": {"rank": 2, "alpha": 4, "targets": ["q_proj"]},
    }
    torch.manual_seed(3)
    model, _ = load_policy(settings, torch.device("cpu"))
    assert model.is_gradient_checkpointing
    assert set(adapter_parameters(model)) == {
        "model.layers.0.self_attn.q_proj.lora_A",
        "model.layers.0.self_attn.q_proj.lora_B",
    }
    torch.manual_seed(3)
    reference = LlamaForCausalLM.from_pretrained(path)
    attach_lora(reference, settings["lora"])
    for name, tensor in adapter_parameters(reference).items():
        torch.testing.assert_close(
            adapter_parameters(model)[name], tensor, rtol=0, atol=0
        )
    assert torch.equal(base.lm_head.weight, model.lm_head.weight)


@pytest.mark.parametrize(
    "model", ["checkpoint: tiny", "checkpoint: tiny, method: full"]
)
def test_recipe_v1_requires_actionable_migration(tmp_path, model):
    path = sft_recipe(tmp_path, model, version=1)
    with pytest.raises(
        ValueError, match=r"version: 2.*Remove model.method.*mapping.*rank to r.*null"
    ):
        read_posttrain_recipe(path)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("checkpoint: tiny, method: lora", "Remove model.method"),
        ("checkpoint: tiny, lora: {rank: 2}", "model.lora.rank to model.lora.r"),
        ("checkpoint: tiny, lora: true", "model.lora must be a mapping or null"),
    ],
)
def test_recipe_rejects_old_or_invalid_lora_fields(tmp_path, model, message):
    with pytest.raises(ValueError, match=message):
        read_posttrain_recipe(sft_recipe(tmp_path, model))


@pytest.mark.parametrize("kind", ["jsonl", "json", "parquet", "frozen", "procedural"])
def test_num_samples_matches_actual_rows_on_validate_and_launch(
    tmp_path, monkeypatch, capsys, kind
):
    path = sft_recipe(tmp_path)
    source = "sft: {kind: sft_jsonl, path: sft.jsonl, num_samples: 2}"
    if kind == "json":
        (tmp_path / "rows.json").write_text("[{}, {}]")
        source = source.replace("sft.jsonl", "rows.json")
    if kind in {"parquet", "frozen"}:
        pq.write_table(pa.table({"id": [1, 2]}), tmp_path / "rows.parquet")
        source = source.replace("sft.jsonl", "rows.parquet")
    if kind == "frozen":
        (tmp_path / "dataset.json").write_text(
            json.dumps({"shards": [{"file": "rows.parquet"}]})
        )
        source = (
            "sft: {kind: frozen, path: ., approved_recipe_sha256: example,"
            " num_samples: 2}"
        )
    raw = path.read_text()
    if kind == "procedural":
        raw = raw.replace("kind: sft,", "kind: rl,").replace(
            "context: 128", "context: 256"
        )
        source = (
            "sft: {kind: reasoning_gym, task: chain_sum, size: 2, seed: 0,"
            " num_samples: 2}"
        )
    raw = raw.replace("sft: {kind: sft_jsonl, path: sft.jsonl, num_samples: 2}", source)
    path.write_text(raw)
    monkeypatch.setattr("sys.argv", ["posttrain", str(path), "--validate"])
    main()
    assert capsys.readouterr().out.strip() == read_posttrain_recipe(path).digest
    path.write_text(raw.replace("num_samples: 2", "num_samples: 1"))
    with pytest.raises(ValueError, match=r"Dataset 'sft'.*expected 1, observed 2"):
        main()
    # No model or tokenizer exists here. Launch must check the count first.
    monkeypatch.setattr(
        "sys.argv", ["posttrain", str(path), "--out", str(tmp_path / "out")]
    )
    with pytest.raises(ValueError, match=r"Dataset 'sft'.*expected 1, observed 2"):
        main()
    assert not (tmp_path / "out/resume.pt").exists()


def test_pissa_initialization_and_portable_reload(tmp_path, checkpoint, monkeypatch):
    from genealogy_artifacts import posttrain

    path, _, base = checkpoint
    recipe = read_posttrain_recipe(
        sft_recipe(tmp_path, "checkpoint: tiny, lora: {r: 2, alpha: 4, init: pissa}")
    )
    inputs = torch.tensor([[4, 6, 7, 8, 5]])
    policy, _ = load_policy(recipe.model, torch.device("cpu"))
    with torch.no_grad():
        torch.testing.assert_close(
            policy(inputs).logits, base.eval()(inputs).logits, rtol=0, atol=0
        )
    wrapped = policy.model.layers[0].self_attn.q_proj
    weight = wrapped.base.weight
    u, singular, vh = torch.linalg.svd(weight, full_matrices=False)
    expected = (u[:, :2] * singular[:2]) @ vh[:2]
    torch.testing.assert_close(
        wrapped.scale * (wrapped.lora_B @ wrapped.lora_A), expected
    )
    assert not weight.requires_grad
    assert len(initial_adapter_factors(policy)) == 4
    assert all(
        value.dtype == torch.float32 and not value.requires_grad
        for value in initial_adapter_factors(policy).values()
    )

    exported = posttrain.export_stage
    trained_logits = None

    def capture(directory, model, *args):
        nonlocal trained_logits
        with torch.no_grad():
            trained_logits = model.eval()(inputs).logits
        exported(directory, model, *args)

    monkeypatch.setattr(posttrain, "export_stage", capture)
    run(recipe, tmp_path / "out", device="cpu")
    assert not torch.equal(trained_logits, base(inputs).logits)

    def unexpected_svd(*_args, **_kwargs):
        pytest.fail("Reload should reuse the saved PiSSA factors")

    monkeypatch.setattr(torch.linalg, "svd", unexpected_svd)
    relocated = shutil.copytree(path, tmp_path / "relocated")
    reloaded = load_adapter(
        LlamaForCausalLM.from_pretrained(relocated),
        tmp_path / "out/supervised",
        relocated,
    )
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded(inputs).logits, trained_logits, rtol=0, atol=0
        )
    config = relocated / "config.json"
    config.write_text(config.read_text() + "\n")
    with pytest.raises(ValueError, match="original base checkpoint"):
        load_adapter(base, tmp_path / "out/supervised", relocated)


@pytest.mark.parametrize("layout", ["nested-shards", "explicit-index", "explicit-file"])
def test_safetensors_layout_is_bound_on_load_and_resume(tmp_path, checkpoint, layout):
    _, tokenizer, base = checkpoint
    path = tmp_path / "sharded"
    base.save_pretrained(
        path, max_shard_size="1KB" if layout != "explicit-file" else "1GB"
    )
    tokenizer.save_pretrained(path)
    nested = path / "weights"
    nested.mkdir()
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    name = "lm_head.weight"
    if layout == "explicit-file":
        relative_shard = "weights/alternate.safetensors"
        shutil.copyfile(path / "model.safetensors", path / relative_shard)
        config["transformers_weights"] = relative_shard
        config_path.write_text(json.dumps(config))
        files = {relative_shard}
    else:
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        for filename in sorted(set(weight_map.values())):
            (path / filename).rename(nested / filename)
        index["weight_map"] = {
            name: f"weights/{filename}" for name, filename in weight_map.items()
        }
        relative_shard = index["weight_map"][name]
        files = set(index["weight_map"].values())
        if layout == "explicit-index":
            config_path.write_text(
                json.dumps({**config, "configuration_files": ["config.5.0.0.json"]})
            )
            config["transformers_weights"] = "weights/chosen.safetensors.index.json"
            (path / "config.5.0.0.json").write_text(json.dumps(config))
            index_path.unlink()
            index_path = path / config["transformers_weights"]
            files.add(config["transformers_weights"])
        index_path.write_text(json.dumps(index))
        assert not list(path.glob("*.safetensors"))
    recipe = read_posttrain_recipe(
        sft_recipe(tmp_path, "checkpoint: sharded, lora: {r: 2, init: pissa}")
    )
    output = tmp_path / "out"
    run(recipe, output, device="cpu")
    adapter = output / "supervised"
    stored = json.loads((adapter / "adapter_config.json").read_text())
    assert files <= stored["base"].keys()
    load_adapter(AutoModelForCausalLM.from_pretrained(path), adapter, path)

    if layout == "explicit-file":
        full = read_posttrain_recipe(sft_recipe(tmp_path, "checkpoint: sharded"))
        full_output = tmp_path / "full"
        run(full, full_output, device="cpu")
        tuned = AutoModelForCausalLM.from_pretrained(full_output / "supervised")
        assert not torch.equal(base.lm_head.weight, tuned.lm_head.weight)

    shard = path / relative_shard
    tensors = load_file(shard)
    tensors[name] = tensors[name] + 1
    save_file(tensors, shard, metadata={"format": "pt"})
    other_base = AutoModelForCausalLM.from_pretrained(path)
    assert not torch.equal(base.lm_head.weight, other_base.lm_head.weight)
    with pytest.raises(ValueError, match="original base checkpoint"):
        load_adapter(other_base, adapter, path)
    with pytest.raises(ValueError, match="Resume checkpoint does not match"):
        run(recipe, output, resume=True, device="cpu")


def test_apertus_bf16_pissa_updates_and_reloads(tmp_path, checkpoint):
    from genealogy_artifacts.lora import base_identity
    from genealogy_artifacts.posttrain_data import load_source

    _, tokenizer, _ = checkpoint
    path = tmp_path / "apertus"
    torch.manual_seed(5)
    Apertus1p5TextForCausalLM(
        Apertus1p5TextConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            output_vocab_size=len(tokenizer),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    ).to(torch.bfloat16).save_pretrained(path)
    tokenizer.save_pretrained(path)
    recipe = read_posttrain_recipe(
        sft_recipe(
            tmp_path,
            "checkpoint: apertus, lora: {r: 2, init: pissa, "
            "targets: [q_proj, v_proj, up_proj]}",
        )
    )
    settings = recipe.model["lora"]
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    inputs = torch.tensor([[4, 6, 7, 8, 5]])
    with torch.no_grad():
        baseline = model(inputs).logits
    attach_lora(model, settings)
    params = list(adapter_parameters(model).values())
    assert params and all(param.dtype == torch.float32 for param in params)
    assert model.model.layers[0].self_attn.q_proj.base.weight.dtype == torch.bfloat16
    with torch.no_grad():
        torch.testing.assert_close(model(inputs).logits, baseline, rtol=0, atol=0)
    initial = {
        name: value.clone() for name, value in initial_adapter_factors(model).items()
    }
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(params, lr=0.01)
    rows = load_source(recipe.datasets["sft"], tokenizer, path)
    stats = update_sft(
        model, tokenizer, recipe.stages[0], [("sft", rows[0])], optimizer, params
    )
    assert stats["grad_norm"] > 0
    for name, value in initial_adapter_factors(model).items():
        assert torch.equal(value, initial[name])
    with torch.no_grad():
        trained = model.eval()(inputs).logits
    assert not torch.equal(trained, baseline)

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_adapter(
        model,
        adapter,
        {**settings, "base_checkpoint": str(path), "base": base_identity(path)},
    )
    reloaded = load_adapter(
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16), adapter, path
    )
    with torch.no_grad():
        torch.testing.assert_close(reloaded(inputs).logits, trained, rtol=0, atol=0)

    archive = adapter / "adapter_model.safetensors"
    tensors = load_file(archive)
    del tensors[next(iter(initial))]
    save_file(tensors, archive)
    with pytest.raises(ValueError, match="initial PiSSA factors"):
        load_adapter(
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16),
            adapter,
            path,
        )


@pytest.mark.parametrize("method", ["full", "random", "pissa"])
def test_resume_from_interrupted_stage_keeps_weight_and_optimizer_state(
    tmp_path, checkpoint, monkeypatch, capsys, method
):
    from genealogy_artifacts import posttrain

    settings = "checkpoint: tiny"
    if method != "full":
        settings += f", lora: {{r: 2, init: {method}}}"
    recipe_path = sft_recipe(tmp_path, settings)
    recipe_path.write_text(
        recipe_path.read_text().replace(
            "checkpoint_every: 1", "checkpoint_every: 1, export_at: [2]"
        )
    )
    parsed = read_posttrain_recipe(recipe_path)
    reference = run(parsed, tmp_path / "reference", device="cpu")
    update = posttrain.update_sft
    calls = 0

    def interrupt(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError()
        return update(*args)

    with monkeypatch.context() as patch:
        patch.setattr(posttrain, "update_sft", interrupt)
        with pytest.raises(InterruptedError):
            run(parsed, tmp_path / "interrupted", device="cpu")
    capsys.readouterr()

    def unexpected_svd(*_args, **_kwargs):
        pytest.fail("Resume should reuse the saved PiSSA factors")

    monkeypatch.setattr(torch.linalg, "svd", unexpected_svd)
    atomic_save = posttrain.atomic_save

    def save_without_mapped_checkpoint(path, value):
        maps = Path("/proc/self/maps")
        if maps.is_file():
            assert str(path) not in maps.read_text()
        return atomic_save(path, value)

    monkeypatch.setattr(posttrain, "atomic_save", save_without_mapped_checkpoint)
    actual = run(parsed, tmp_path / "interrupted", resume=True, device="cpu")
    (event,) = quota_events(capsys)
    assert event["datasets"]["sft"] == {
        "rows": 2,
        "draws": 5,
        "full_epochs": 2,
        "partial_rows": 1,
        "epochs": 2.5,
        "draws_remaining": 3,
    }
    milestone = (
        Path("intermediate-checkpoints") / parsed.stages[0]["name"] / "step-000002"
    )
    for directory in ("reference", "interrupted"):
        report = json.loads(
            (tmp_path / directory / milestone / "report.json").read_text()
        )
        assert len(report["steps"]) == 2
    assert reference == actual
    filename = "model.safetensors" if method == "full" else "adapter_model.safetensors"
    left = tmp_path / "reference/supervised" / filename
    right = tmp_path / "interrupted/supervised" / filename
    assert left.read_bytes() == right.read_bytes()


def test_math500_grades_against_answer_not_worked_solution():
    from genealogy_artifacts.posttrain_data import math_task

    task = math_task(
        {"problem": "What is 2 + 2?", "solution": "Working.", "answer": "4"}, "id"
    )
    assert task.score("Answer: 4") == 1
    assert task.score("Answer: 9") == 0


def test_reasoning_generator_has_finite_index_range():
    pytest.importorskip("reasoning_gym")
    from genealogy_artifacts.posttrain_data import ReasoningTasks

    tasks = ReasoningTasks({"task": "countdown", "size": 2, "seed": 40})
    assert [task.key for task in tasks] == ["countdown:40", "countdown:41"]


def test_reasoning_rejects_tasks_outside_supported_set():
    from genealogy_artifacts.posttrain_data import ReasoningTasks

    with pytest.raises(ValueError, match="Unsupported Reasoning Gym task"):
        ReasoningTasks({"task": "simple_equations", "size": 1, "seed": 40})


def test_countdown_checks_syntax_and_operands_before_scoring(monkeypatch):
    pytest.importorskip("reasoning_gym")
    from genealogy_artifacts.posttrain_data import ReasoningTasks

    source = ReasoningTasks({"task": "countdown", "size": 1, "seed": 40})
    row = source.dataset[0]
    task = source[0]
    solution = row["answer"]
    assert task.score(f"Answer: {solution}") == 1
    calls = []

    def score(answer, _row):
        calls.append(answer)
        return 1.0

    monkeypatch.setattr(source.dataset, "score_answer", score)
    assert task.score(f"Answer: {solution}") == 1
    assert task.score(f"Answer: {solution} + 0") == 0
    assert task.score(f"Answer: {solution} ** 2") == 0
    assert task.score("Answer: incomplete arithmetic") == 0
    assert calls == [solution]


def test_rollout_bucketing_keeps_agent_prompts_out_of_text_batches():
    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import rollout_batches

    tasks = [
        Task(str(i), [], agent={"url": "test"} if i % 2 else None) for i in range(7)
    ]
    assert list(
        rollout_batches(tasks, {"rollout_batch_size": 3, "agent_rollout_batch_size": 2})
    ) == [[0, 2, 4], [6], [1, 3], [5]]


def test_interleave_native_session_batches_uses_bounded_decode_and_preserves_turns():
    from types import SimpleNamespace

    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory, rollout

    tasks = [Task(str(i), [], agent={"max_turns": 3}) for i in range(4)]
    closed = []
    seeds = {}
    waves = []

    def initial(task, tokenizer, client, stack, seed):
        i = int(task.key)
        seeds[i] = seed
        stack.callback(closed.append, i)
        return Trajectory(task, [i], [False])

    def generate(model, tokenizer, rows, cap, temperature):
        waves.append([row[0] for row in rows])
        return [([5], False) for _ in rows]

    def advance(item, tokenizer, client, tokens, truncated, turn, context, stops):
        item.tokens.extend(tokens)
        item.mask.append(True)
        assert turn == len(item.tokens) - 1
        done = turn == (1 if int(item.task.key) % 2 == 0 else 3)
        item.reward = float(done)
        return done

    result = rollout(
        torch.nn.Identity(),
        None,
        tasks,
        {
            "max_new_tokens": 8,
            "context": 32,
            "rollout_backend": "replicated_envscaler",
            "rollout_batch_size": 2,
            "agent_rollout_batch_size": 2,
            "rollout_session_batch_size": 4,
        },
        temperature=1,
        seed=17,
        group_size=2,
        episode_indices=[6, 7, 10, 11],
        adapter=SimpleNamespace(initial=initial, advance=advance, stops=[2]),
        sampler=generate,
    )
    assert waves == [[0, 1], [2, 3], [1, 3], [1, 3]]
    assert [t.task.key for t in result] == ["0", "1", "2", "3"]
    assert [t.reward for t in result] == [1.0] * 4
    assert sorted(closed) == [0, 1, 2, 3]
    assert seeds == {0: 20, 1: 20, 2: 22, 3: 22}


def test_evaluation_preserves_rollout_randomness(checkpoint, monkeypatch):
    import random

    from genealogy_artifacts import posttrain

    _, tokenizer, model = checkpoint
    python_before = random.getstate()
    torch_before = torch.get_rng_state()

    def score(*args):
        random.random()
        torch.rand(2)
        return {"held": {}}

    monkeypatch.setattr(posttrain, "evaluate_cases", score)
    assert posttrain.evaluate(model, tokenizer, None, {}, phase="rl/4") == {"held": {}}
    assert random.getstate() == python_before
    assert torch.equal(torch.get_rng_state(), torch_before)


@pytest.mark.parametrize(
    ("response", "reference", "reward"),
    [
        ("The total is 700.\n**Answer: 700**", "700", 1),
        ("**Final answer:** 15", "15", 1),
        ("**Answer:**\n15", "15", 1),
        ("Answer: 12 dollars", "12", 1),
        ("Answer: $1,200.00", "1200", 1),
        (r"\[ \text{Answer: } 2000 \text{ gallons} \]", "2000", 1),
        ("On the final line, the answer is: Answer: 500", "500", 1),
        ("First we obtain \\boxed{7}.\nAnswer: 8", "7", 0),
        ("Answer: 11 minutes", "12", 0),
    ],
)
def test_math_reward_normalizes_final_numeric_answer(response, reference, reward):
    from genealogy_artifacts.posttrain_data import math_reward

    assert math_reward(response, reference, "word-problem") == reward


def test_frozen_text_uses_full_prefix_and_supervises_only_final_turn(
    checkpoint, monkeypatch
):
    _, tokenizer, _ = checkpoint
    prefix = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
        {"role": "user", "content": "two"},
    ]
    row = {
        "prompt": "hello",
        "visible_reasoning": None,
        "final_answer": "four",
        "generation_json": json.dumps({"conversation_prefix": prefix}),
    }
    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_data.frozen_examples", lambda *_, **__: [row]
    )
    (example,) = iter_sft({"kind": "frozen_text", "path": "fixture"}, tokenizer, None)
    assert tokenizer.convert_ids_to_tokens(list(example.tokens)) == [
        "user",
        "hello",
        "assistant",
        "world",
        "[EOS]",
        "user",
        "two",
        "assistant",
        "four",
        "[EOS]",
    ]
    assert [i for i, token in enumerate(example.labels) if token >= 0] == [8, 9]
