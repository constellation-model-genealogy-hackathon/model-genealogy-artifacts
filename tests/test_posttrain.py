import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from genealogy_artifacts.posttrain import run
from genealogy_artifacts.posttrain_data import encode_sft, stage_batches
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe, source_schedule
from genealogy_artifacts.posttrain_rollouts import rollout
from genealogy_artifacts.posttrain_updates import group_advantages, ratio_loss


def test_mix_quotas_and_resume_suffix():
    mix = {"a": 0.5, "b": 0.2, "c": 0.3}
    rows = source_schedule(mix, 100, 1)
    assert {name: rows.count(name) for name in mix} == {"a": 50, "b": 20, "c": 30}
    spec = {"mix": mix, "steps": 20, "batch_size": 5}
    datasets = {name: list(range(3)) for name in mix}
    assert (
        list(stage_batches(spec, datasets, 1, 5))
        == list(stage_batches(spec, datasets, 1))[5:]
    )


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


def test_two_stage_recipe_runs_and_reopens(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(
        "genealogy_artifacts.posttrain_data.math_reward",
        lambda text, answer, _key: float(text.strip() == answer),
    )
    (tmp_path / "sft.jsonl").write_text(
        '{"prompt":"what is two","completion":"Answer: 2"}\n'
    )
    (tmp_path / "rl.jsonl").write_text('{"prompt":"what is four","solution":"4"}\n')
    (tmp_path / "eval.jsonl").write_text(
        '{"prompt":"what is two now","solution":"2"}\n'
    )
    path = tmp_path / "recipe.yaml"
    path.write_text("""
version: 1
seed: 3
model: {checkpoint: tiny}
datasets:
  sft: {kind: sft_jsonl, path: sft.jsonl}
  rl: {kind: dapo_math, path: rl.jsonl}
  eval: {kind: dapo_math, path: eval.jsonl}
stages:
  - {name: sft-pass, kind: sft, mix: {sft: 1}, steps: 1, batch_size: 1,
     micro_batch_size: 1, context: 128, lr: 0.005}
  - {name: rl-pass, kind: rl, mix: {rl: 1}, steps: 2, batch_size: 1, max_new_tokens: 2,
     micro_batch_size: 2, context: 128, lr: 0.001, samples_per_prompt: 2,
     evaluate_at: [1]}
evaluations:
  eval: {limit: 1, max_new_tokens: 2, context: 128}
""")
    recipe = read_posttrain_recipe(path)
    report = run(recipe, tmp_path / "out", device="cpu")
    assert report["initial_evaluation"]["eval"]["count"] == 1
    assert report["stages"]["sft-pass"]["totals"]["sft"]["examples"] == 1
    stage = report["stages"]["rl-pass"]
    assert stage["totals"]["rl"]["episodes"] == 4
    assert (
        stage["intermediate_evaluations"]["1"]["eval"]["task_ids"]
        == (report["initial_evaluation"]["eval"]["task_ids"])
    )
    assert (tmp_path / "out/rl-pass/adapter_model.safetensors").is_file()
    assert run(recipe, tmp_path / "out", resume=True, device="cpu") == report
    path.write_text(path.read_text().replace("mix: {sft: 1}", "mix: {sft: 0.5}"))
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


def test_resume_from_interrupted_stage_keeps_weight_and_optimizer_state(
    tmp_path, checkpoint, monkeypatch
):
    from genealogy_artifacts import posttrain

    (tmp_path / "sft.jsonl").write_text(
        '{"prompt":"what is two","completion":"Answer: 2"}\n'
        '{"prompt":"what is four","completion":"Answer: 4"}\n'
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("""
version: 1
seed: 31
model: {checkpoint: tiny}
datasets:
  sft: {kind: sft_jsonl, path: sft.jsonl}
stages:
  - {name: supervised, kind: sft, mix: {sft: 1}, steps: 4, batch_size: 1,
     micro_batch_size: 1, context: 128, lr: 0.005, checkpoint_every: 1}
""")
    parsed = read_posttrain_recipe(recipe)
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
    actual = run(parsed, tmp_path / "interrupted", resume=True, device="cpu")
    assert reference == actual
    left = tmp_path / "reference/supervised/adapter_model.safetensors"
    right = tmp_path / "interrupted/supervised/adapter_model.safetensors"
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
