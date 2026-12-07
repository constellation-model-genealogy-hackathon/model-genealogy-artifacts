import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from genealogy_artifacts import benchmark, serving
from genealogy_artifacts.distill import parser


def test_bfcl_multi_turn_runs_with_its_own_task_parameters(capsys):
    args = parser().parse_args(
        [
            "benchmark",
            "ifbench",
            "bfcl-multi-turn",
            "gpqa-diamond",
            "--model",
            "openai/student",
            "--log-dir",
            "results",
            "--gpqa-epochs",
            "1",
            "--dry-run",
        ]
    )
    benchmark.run_benchmarks(args)
    ifbench, gpqa, bfcl = capsys.readouterr().out.splitlines()
    assert "@ifbench" in ifbench and "categories=" not in ifbench
    assert "inspect_evals/gpqa_diamond" in gpqa and "--epochs 1" in gpqa
    assert "inspect_evals/bfcl" in bfcl and "--epochs" not in bfcl
    assert all(category in bfcl for category in benchmark.BFCL_MULTI_TURN_CATEGORIES)
    assert "multi_turn_composite" not in bfcl


def test_llama_tool_call_only_normalizes_declared_json_calls():
    tools = [{"type": "function", "function": {"name": "get_record"}}]
    call = serving.llama_tool_call(
        '{"name":"get_record","parameters":{"id":5}}', tools, "request"
    )
    assert call == {
        "id": "request_tool_call_0",
        "type": "function",
        "function": {"name": "get_record", "arguments": '{"id": 5}'},
    }
    unknown = '{"name":"other","parameters":{}}'
    incomplete = '{"name":"get_record","parameters":'
    assert serving.llama_tool_call(unknown, tools, "request") is None
    assert serving.llama_tool_call(incomplete, tools, "request") is None
    assert serving.llama_tool_call('{"answer":42}', tools, "request") is None


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (r"First \boxed{1}. Final \boxed {\frac{2}{3}}.", r"\frac{2}{3}"),
        (r"Final \boxed{\{1,2\}}. The command is \boxed.", r"\{1,2\}"),
        (r"First \boxed{1}. Truncated \boxed{\frac{2}{3}", None),
        (r"Escaped slash \boxed{a\\}", r"a\\"),
        (r"Nothing boxed", None),
        ("\\boxed\t\n{0}", "0"),
        (r"\boxed{}", ""),
    ],
)
def test_math_final_box_handles_last_command_and_nested_groups(completion, expected):
    from genealogy_artifacts.math_scoring import final_box

    assert final_box(completion) == expected


@pytest.mark.parametrize(
    ("answer", "reference", "matches"),
    [
        ("0", "0", True),
        ("-12", "-12", True),
        ("5", "1", False),
        ("5 ", "5 ", None),
        ("-0", "-0", None),
        (None, "0", None),
        ("2/2", "2/2", None),
        ("999999999999999999", "999999999999999998", False),
    ],
)
def test_math_fast_path_accepts_and_rejects_canonical_integers(
    answer, reference, matches
):
    from genealogy_artifacts.math_scoring import integer_grade

    assert integer_grade(answer, reference) is matches


def test_serve_configures_loopback_and_cuda_batching(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "apertus1p5_text"}')
    options = ["serve", "--checkpoint", str(tmp_path), "--dry-run"]
    cli = parser()
    cpu = benchmark.serve_command(cli.parse_args([*options, "--device", "cpu"]))
    assert cpu[1:4] == ["-m", "genealogy_artifacts.serving", "serve"]
    assert cpu[4:7] == [str(tmp_path), "--host", "127.0.0.1"]
    assert cpu[-4:] == ["--dtype", "float32", "--attn-implementation", "sdpa"]
    alias = benchmark.serve_command(
        cli.parse_args([*options, "--device", "cpu", "--model-alias", "fixture-judge"])
    )
    assert alias[3:7] == ["--model-alias", "fixture-judge", "serve", str(tmp_path)]
    cuda = benchmark.serve_command(
        cli.parse_args(
            [*options, "--continuous-batching", "--max-batch-tokens", "2048"]
        )
    )
    assert cuda[-7:] == [
        "--dtype",
        "bfloat16",
        "--attn-implementation",
        "paged|sdpa",
        "--continuous-batching",
        "--cb-max-batch-tokens",
        "2048",
    ]
    paged = benchmark.serve_command(
        cli.parse_args([*options, "--attention", "sdpa", "--continuous-batching"])
    )
    assert paged[-3:] == [
        "--attn-implementation",
        "paged|sdpa",
        "--continuous-batching",
    ]
    small = ["--cache-page-size", "64"]
    with pytest.raises(ValueError, match="requires --continuous-batching"):
        benchmark.serve_command(cli.parse_args([*options, *small]))
    paged_small = benchmark.serve_command(
        cli.parse_args(
            [*options, "--attention", "sdpa", "--continuous-batching", *small]
        )
    )
    assert paged_small[-2:] == ["--cb-block-size", "64"]
    cache_budget = [*options, "--continuous-batching", "--cache-memory-fraction"]
    fraction = benchmark.serve_command(cli.parse_args([*cache_budget, ".75"]))
    assert fraction[-2:] == ["--cb-max-memory-percent", "0.75"]
    with pytest.raises(ValueError, match="cache-memory-fraction must be in"):
        benchmark.serve_command(cli.parse_args([*cache_budget, "2"]))
    with pytest.raises(ValueError, match="--no-prefix-cache requires"):
        benchmark.serve_command(cli.parse_args([*options, "--no-prefix-cache"]))
    compiled = benchmark.serve_command(
        cli.parse_args(
            [*options, "--continuous-batching", "--compiled-xielu", "--no-prefix-cache"]
        )
    )
    assert compiled[3:6] == ["--no-prefix-cache", "--compiled-xielu", "serve"]
    with pytest.raises(ValueError, match="Paged SDPA requires"):
        benchmark.serve_command(cli.parse_args([*options, "--attention", "paged|sdpa"]))
    with pytest.raises(ValueError, match="requires the CUDA serving path"):
        benchmark.serve_command(
            cli.parse_args([*options, "--device", "cpu", "--continuous-batching"])
        )


@pytest.mark.parametrize(
    "model_type",
    [
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
        "gpt_oss",
        "llama",
    ],
)
def test_local_eval_serves_other_model_families(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    options = ["serve", "--checkpoint", str(tmp_path), "--device", "auto"]
    cli = parser()
    command = benchmark.serve_command(cli.parse_args(options))
    assert command[command.index("--device") + 1] == "auto"
    expected = "eager" if model_type == "gpt_oss" else "sdpa"
    assert command[-4:] == ["--dtype", "bfloat16", "--attn-implementation", expected]
    with pytest.raises(ValueError, match="--compiled-xielu requires an Apertus"):
        benchmark.serve_command(cli.parse_args([*options, "--compiled-xielu"]))
    if model_type == "gpt_oss":
        with pytest.raises(ValueError, match="learned attention sinks"):
            benchmark.serve_command(cli.parse_args([*options, "--attention", "sdpa"]))


@pytest.mark.parametrize(
    "tool_header",
    [
        " to=functions.lookup-order<|channel|>commentary json",
        "<|channel|>commentary to=functions.lookup-order<|constrain|>json",
    ],
)
def test_harmony_stream_separates_reasoning_tools_and_final_text(tool_header):
    from transformers.utils.chat_parsing import ResponseParser

    parser = ResponseParser(
        serving.HARMONY_RESPONSE_TEMPLATE, prefix="prompt<|start|>assistant"
    )
    reply = (
        "<|channel|>analysis<|message|>Check the order.<|end|>"
        f'<|start|>assistant{tool_header}<|message|>{{"id": 42}}<|call|>'
        "<|start|>assistant<|channel|>final<|message|>Order found.<|return|>"
    )
    for char in reply:
        parser.feed(char)
    result, _ = parser.finalize()
    assert result == {
        "role": "assistant",
        "thinking": "Check the order.",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "lookup-order", "arguments": {"id": 42}},
            }
        ],
        "content": "Order found.",
    }


def test_apertus_keeps_inspect_tool_turns_and_merges_instruction_messages():
    user = {"role": "user", "content": "Run the numerical example"}
    assistant = {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]}
    tool = {"role": "tool", "content": "Done", "tool_call_id": "call-1"}
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        user,
        assistant,
        tool,
        {"role": "developer", "content": "Submit your completed solution."},
        {"role": "system", "content": "Two turns remain."},
    ]
    assert serving.merge_apertus_instructions(messages) == [
        {
            "role": "system",
            "content": "You are a coding assistant.\n\n"
            "Submit your completed solution.\n\nTwo turns remain.",
        },
        user,
        assistant,
        tool,
    ]
    assert messages[-1]["role"] == "system"


def test_continuous_batcher_settings_keep_decoding_modes_distinct():
    from transformers import GenerationConfig

    first = GenerationConfig(do_sample=False, max_new_tokens=4, eos_token_id=[1])
    another = GenerationConfig(
        do_sample=False, temperature=0, max_new_tokens=12, eos_token_id=[1, 2]
    )
    default_greedy = GenerationConfig(max_new_tokens=20)
    sampled = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.95)
    cooler = GenerationConfig(do_sample=True, temperature=0.5, top_p=0.95)
    for setting, left, right in (
        (None, first, another),
        (None, first, default_greedy),
        ("do_sample", first, sampled),
        ("temperature", sampled, cooler),
    ):
        left = serving.shared_batch_settings(left)
        right = serving.shared_batch_settings(right)
        if setting is None:
            assert left == right
        else:
            assert left.get(setting) != right[setting]


def test_chat_stream_terminates_and_closes_native_iterator():
    async def check():
        closed = 0

        async def native_stream():
            nonlocal closed
            try:
                yield "data: {}\n\n"
            finally:
                closed += 1

        stream = serving.finish_chat_stream(native_stream())
        assert [event async for event in stream] == ["data: {}\n\n", "data: [DONE]\n\n"]
        assert closed == 1

        stream = serving.finish_chat_stream(native_stream())
        assert await anext(stream) == "data: {}\n\n"
        await stream.aclose()
        assert closed == 2

    asyncio.run(check())


def test_apertus_reply_parses_parallel_tool_calls_and_thinking(monkeypatch):
    from transformers.utils.chat_parsing import ResponseParser
    from transformers.utils.chat_parsing.content_parsers import CONTENT_PARSERS

    monkeypatch.setitem(CONTENT_PARSERS, "apertus-tool-calls", serving.parse_tool_calls)
    parser = ResponseParser(serving.RESPONSE_TEMPLATE, prefix="Prior tool output")
    completion = (
        "<|inner_prefix|>Check both.<|tools_prefix|>"
        '[{"lookup": {"order": "A1"}}, {"lookup": {"order": "A2"}}]'
        "<|tools_suffix|>"
    )
    events = []
    for char in completion:
        events.extend(parser.feed(char))
    result, final_events = parser.finalize()
    assert result["thinking"] == "Check both."
    assert "content" not in result
    assert [call["function"] for call in result["tool_calls"]] == [
        {"name": "lookup", "arguments": {"order": "A1"}},
        {"name": "lookup", "arguments": {"order": "A2"}},
    ]
    assert (
        next(
            event["value"]
            for event in [*events, *final_events]
            if event["type"] == "region_close" and event["field"] == "tool_calls"
        )
        == result["tool_calls"]
    )

    parser = ResponseParser(serving.RESPONSE_TEMPLATE, prefix="")
    parser.feed(
        "<|inner_prefix|>Reason.<|inner_suffix|>Final answer.<|assistant_end|></s>"
    )
    result, _ = parser.finalize()
    assert result == {
        "role": "assistant",
        "thinking": "Reason.",
        "content": "Final answer.",
    }

    parser = ResponseParser(serving.RESPONSE_TEMPLATE, prefix="")
    parser.feed('<|tools_prefix|>[{"lookup": {"order": "A1"}},')
    result, _ = parser.finalize()
    assert "tool_calls" not in result


def test_benchmark_preflight_binds_separate_judge_and_preserves_task_identity(capsys):
    args = parser().parse_args(
        [
            "benchmark",
            "math-500",
            "omni-math",
            "math-500",
            "--model",
            "openai/apertus",
            "--model-base-url",
            "http://localhost:8000/v1",
            "--inspect-chat-completions",
            "--inspect-max-tokens",
            "8192",
            "--inspect-max-tasks",
            "2",
            "--inspect-checkpoint",
            "turn:10",
            "--omni-judge",
            "openai/gpt-4o",
            "--log-dir",
            "logs",
            "--dry-run",
        ]
    )
    benchmark.run_benchmarks(args)
    command = capsys.readouterr().out
    assert command.count("@math_500") == 1
    assert "@omni_math" in command
    assert "--model-role omni_judge=openai/gpt-4o" in command
    assert "--model-base-url http://localhost:8000/v1" in command
    assert "-M responses_api=false" in command
    assert "--max-tokens 8192" in command
    assert "--max-tasks 2" in command
    assert "--checkpoint=turn:10" in command

    args.omni_judge = "openai/local-judge"
    args.omni_judge_base_url = "http://localhost:8001/v1"
    command = benchmark.inspect_command(args, ["omni-math"])
    role = command[command.index("--model-role") + 1]
    assert command[command.index("--model-base-url") + 1] == args.model_base_url
    assert role.startswith("omni_judge=")
    assert json.loads(role.partition("=")[2]) == {
        "model": "openai/local-judge",
        "model_args": {"base_url": args.omni_judge_base_url, "responses_api": False},
    }


def test_swe_benchmark_selects_exact_cached_sandboxes():
    args = parser().parse_args(
        [
            "benchmark",
            "swe-bench-verified",
            "--model",
            "openai/apertus",
            "--log-dir",
            "logs",
            "--inspect-sample-id",
            "astropy__astropy-12907",
            "--inspect-sandbox-prebuilt",
            "--max-sandboxes",
            "1",
        ]
    )
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("--sample-id") + 1] == "astropy__astropy-12907"
    materialized = command[command.index("-T") + 1]
    assert materialized == 'materialize_ids=["astropy__astropy-12907"]'
    assert command[command.index("--max-sandboxes") + 1] == "1"
    assert "--sandbox-prebuilt" in command
    args.inspect_sample_id = ["astropy__astropy-*"]
    assert "-T" not in benchmark.inspect_command(args, args.tasks)
    args.inspect_sample_id = []
    args.limit = 10
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("-T") + 1] == "materialize_limit=10"


def test_mmlu_subsets_materialize_only_exact_numeric_ids():
    args = parser().parse_args(
        [
            "benchmark",
            "mmlu-pro",
            "--model",
            "mockllm/model",
            "--log-dir",
            "logs",
            "--inspect-sample-id",
            "17",
            "--inspect-sample-id",
            "55",
        ]
    )
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("-T") + 1] == "materialize_ids=[17,55]"
    assert command[command.index("--sample-id") + 1] == "17,55"
    assert "-T" not in benchmark.inspect_command(args, ["mmlu-pro", "ifbench"])
    for selector in ("17*", "017", "mmlu_pro:17"):
        args.inspect_sample_id = [selector]
        assert "-T" not in benchmark.inspect_command(args, args.tasks)

    args.inspect_sample_id = []
    args.limit = 10
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("-T") + 1] == "materialize_limit=10"
    assert command[command.index("--limit") + 1] == "10"
    assert "-T" not in benchmark.inspect_command(args, ["mmlu-pro", "ifbench"])


def test_omni_subsets_preserve_native_inspect_selection():
    args = parser().parse_args(
        [
            "benchmark",
            "omni-math",
            "--model",
            "mockllm/model",
            "--log-dir",
            "logs",
            "--omni-judge",
            "mockllm/model",
            "--limit",
            "10",
        ]
    )
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("-T") + 1] == "materialize_limit=10"
    assert command[command.index("--limit") + 1] == "10"
    args.inspect_sample_id = ["11", "2"]
    command = benchmark.inspect_command(args, args.tasks)
    assert command[command.index("-T") + 1] == "materialize_ids=[11,2]"
    assert command[command.index("--sample-id") + 1] == "11,2"
    assert "-T" not in benchmark.inspect_command(args, ["omni-math", "mmlu-pro"])
    for selector in ("02", "2*", "0"):
        args.inspect_sample_id = [selector]
        assert "-T" not in benchmark.inspect_command(args, args.tasks)


def test_inspect_rejects_failed_and_missing_logs_even_on_zero_exit():
    def emit(records):
        encoded = "\n".join(json.dumps(record) for record in records)
        return [sys.executable, "-c", f"print({encoded!r})"]

    launch = {"event": "launch", "run_id": "test"}
    with pytest.raises(ValueError, match="terminal log for each evaluation"):
        benchmark.run_inspect(emit([launch]), 1)
    done = {
        "event": "done",
        "logs": [{"task": "math_500", "status": "error", "location": "failed.eval"}],
    }
    with pytest.raises(ValueError, match=r"math_500 \(error\).*failed\.eval"):
        benchmark.run_inspect(emit([launch, done]), 1)
    done["logs"][0]["status"] = "success"
    benchmark.run_inspect(emit([launch, done]), 1)


def test_gpqa_epoch_override_is_scoped_to_gpqa(capsys):
    args = parser().parse_args(
        [
            "benchmark",
            "gpqa-diamond",
            "mmlu-pro",
            "--gpqa-epochs",
            "1",
            "--model",
            "mockllm/model",
            "--log-dir",
            "logs",
            "--dry-run",
        ]
    )
    benchmark.run_benchmarks(args)
    mmlu, gpqa = capsys.readouterr().out.splitlines()
    assert "@mmlu_pro" in mmlu and "--epochs" not in mmlu
    assert "inspect_evals/gpqa_diamond" in gpqa and "--epochs 1" in gpqa


def test_tau_smoke_keeps_text_v1_pack(tmp_path):
    options = SimpleNamespace(
        model="openai/apertus",
        model_base_url="http://localhost:8000/v1",
        log_dir=str(tmp_path),
        max_connections=4,
        tau_workers=3,
        tau_user_model=None,
        tau_user_base_url=None,
        tau_domain="retail",
        tau_language=None,
        limit=2,
        dry_run=True,
    )
    with pytest.raises(ValueError, match="domain and one language"):
        benchmark.tau_command(options)
    options.tau_language = "en"
    command = benchmark.tau_command(options)
    assert command[:4] == ["tau2", "run", "--benchmark", "text"]
    assert command[-3:] == ["--num-tasks", "2", "--dry-run"]
    assert command[command.index("--workers") + 1] == "3"
    assert command[command.index("--max-concurrency") + 1] == "2"
    options.tau_user_base_url = "http://127.0.0.1:8001/v1"
    with pytest.raises(ValueError, match="requires --tau-user-model"):
        benchmark.tau_command(options)
    options.tau_user_model = "openai/user-simulator"
    command = benchmark.tau_command(options)
    assert command[command.index("--user-llm") + 1] == "openai/user-simulator"
    assert json.loads(command[command.index("--user-llm-args") + 1]) == {
        "api_base": options.tau_user_base_url
    }
    assert command[command.index("--global-limit") + 1] == "4"
    assert json.loads(command[command.index("--agent-llm-args") + 1]) == {
        "api_base": options.model_base_url
    }
    options.tau_agent_max_tokens = 4096
    command = benchmark.tau_command(options)
    assert json.loads(command[command.index("--agent-llm-args") + 1]) == {
        "api_base": options.model_base_url,
        "max_tokens": 4096,
    }
    options.tau_communicate_judge_base_url = "http://127.0.0.1:8002/v1"
    with pytest.raises(ValueError, match="requires --tau-communicate-judge"):
        benchmark.tau_command(options)
    options.tau_communicate_judge = "openai/local-judge"
    command = benchmark.tau_command(options)
    assert json.loads(command[command.index("--communicate-judge") + 1]) == {
        "model": "openai/local-judge",
        "model_args": {"api_base": options.tau_communicate_judge_base_url},
    }
    options.tau_task_id = ["3", "7"]
    with pytest.raises(ValueError, match="--tau-task-id or --limit"):
        benchmark.tau_command(options)
    options.limit = None
    assert benchmark.tau_command(options)[-4:] == ["--task-ids", "3", "7", "--dry-run"]
    options.tau_max_steps = 32
    command = benchmark.tau_command(options)
    assert command[command.index("--max-steps") + 1] == "32"
    options.tau_task_id = []
    with pytest.raises(ValueError, match="requires --limit or --tau-task-id"):
        benchmark.tau_command(options)


def test_arena_generation_and_judging_are_separate(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    settings = {"bench_name": "arena-hard-v2.0", "model_list": ["apertus"]}
    (config / "gen_answer_config.yaml").write_text(yaml.safe_dump(settings))
    (config / "arena-hard-v2.0.yaml").write_text(
        yaml.safe_dump({**settings, "judge_model": "gpt-4.1"})
    )
    endpoints = config / "endpoints.yaml"
    endpoints.write_text(yaml.safe_dump({"apertus": {}, "gpt-4.1": {}}))
    arena_python = tmp_path / "python"
    arena_python.symlink_to(sys.executable)
    options = SimpleNamespace(
        limit=None,
        arena_checkout=str(tmp_path),
        arena_endpoints=str(endpoints),
        model="apertus",
        model_base_url=None,
        max_connections=7,
        arena_python=str(arena_python),
        arena_phase="answers",
        arena_category="hard_prompt",
    )
    commands, cwd = benchmark.arena_commands(options)
    assert cwd == tmp_path
    assert len(commands) == 1
    assert commands[0][0] == str(arena_python)
    assert commands[0][1:5] == [
        str(benchmark.ARENA_RUNTIME),
        "gen_answer.py",
        "apertus",
        "7",
    ]
    options.arena_phase = "judge"
    commands, _ = benchmark.arena_commands(options)
    assert len(commands) == 1
    assert commands[0][1:5] == [
        str(benchmark.ARENA_RUNTIME),
        "gen_judgment.py",
        "gpt-4.1",
        "7",
    ]
    options.arena_phase = "score"
    options.arena_endpoints = None
    commands, _ = benchmark.arena_commands(options)
    assert commands[0][1:] == [
        str(benchmark.ARENA_RUNTIME),
        "show_result.py",
        benchmark.ARENA_BENCHMARK,
        "gpt-4.1",
        "hard_prompt",
        "apertus",
    ]
    assert "--endpoint-file" not in commands[0]


def test_arena_score_only_loads_the_selected_candidate(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")

    from genealogy_artifacts.arena_runtime import run_score

    monkeypatch.chdir(tmp_path)
    script = tmp_path / "show_result.py"
    script.write_text(
        "import pandas as pd\n"
        "from glob import glob\n"
        "JUDGE_SETTINGS = {'hard_prompt': {'baseline': 'reference'}}\n"
        "def load_judgments(judges, benchmark):\n"
        "    pattern = f'data/{benchmark}/model_judgment/{judges[0]}/*.jsonl'\n"
        "    rows = pd.concat([pd.read_json(p, lines=True) for p in glob(pattern)])\n"
        "    rows['scores'] = rows['scores'].map(float)\n"
        "    return rows\n"
        "def format_confidence_interval(mean, lower, upper, baseline):\n"
        "    return mean\n"
    )
    judgments = tmp_path / "data" / "arena" / "model_judgment" / "judge"
    judgments.mkdir(parents=True)
    questions = tmp_path / "data" / "arena" / "question.jsonl"
    questions.write_text('{"uid":"current","category":"hard_prompt"}\n')
    pd.DataFrame(
        [
            {
                "uid": "current",
                "model": "chosen",
                "category": "hard_prompt",
                "scores": 1,
            },
            {"uid": "stale", "model": "chosen", "category": "hard_prompt", "scores": 0},
        ]
    ).to_json(judgments / "chosen.jsonl", lines=True, orient="records")
    (judgments / "unrelated.jsonl").write_text("malformed elsewhere\n")

    run_score(script, "arena", "judge", "hard_prompt", "chosen")
    assert capsys.readouterr().out.splitlines()[-1].split()[-2:] == ["chosen", "1.0"]

    questions.write_text('{"uid":"001","category":"hard_prompt"}\n')
    candidate = judgments / "chosen.jsonl"
    candidate.write_text(
        '{"uid":"002","model":"chosen","category":"hard_prompt","scores":"bad"}\n'
        '{"uid":"001","model":"chosen","category":"hard_prompt","scores":1}\n'
    )
    original = candidate.read_bytes()
    run_score(script, "arena", "judge", "hard_prompt", "chosen", {"001"})
    output = capsys.readouterr().out
    assert "Scoped Arena-Hard prompts scored: 1" in output
    assert output.splitlines()[-1].split()[-2:] == ["chosen", "1.0"]
    assert candidate.read_bytes() == original


def test_arena_bootstrap_keeps_native_samples_and_confidence_intervals():
    import numpy as np

    from genealogy_artifacts.arena_runtime import bootstrap_scores

    pd = pytest.importorskip("pandas")
    battles = pd.DataFrame(
        {
            "model": ["one/x", "y", "two/x", "y", "z", "x"],
            "scores": [0, 0.5, 1, 0, 1, 0.5],
        }
    ).astype({"scores": object})
    native = battles.assign(model=battles["model"].str.split("/").str[-1])
    saved = np.random.get_state()
    try:
        np.random.seed(42)
        samples = pd.concat(
            [
                native.groupby("model")
                .sample(frac=1, replace=True)
                .groupby("model")
                .mean()
                for _ in range(100)
            ]
        ).astype(float)
        native_next = np.random.rand()
        grouped = samples.groupby("model")
        expected = (
            grouped.mean().reset_index(),
            grouped.quantile(0.05).reset_index().rename(columns={"scores": "lower"}),
            grouped.quantile(0.95).reset_index().rename(columns={"scores": "upper"}),
        )
        np.random.seed(42)
        for before, after in zip(expected, bootstrap_scores(battles), strict=True):
            pd.testing.assert_frame_equal(before, after, check_exact=True)
        assert np.random.rand() == native_next
    finally:
        np.random.set_state(saved)


def test_arena_thinking_adapter_honors_and_reuses_each_endpoint(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from genealogy_artifacts import arena_runtime

    created, closed = [], []

    def create(**options):
        created.append(options)
        return SimpleNamespace(options=options, close=lambda: closed.append(options))

    openai = SimpleNamespace(OpenAI=create)
    monkeypatch.setitem(sys.modules, "openai", openai)

    def upstream(model, api_dict):
        return model, openai.OpenAI(api_key=api_dict["api_key"])

    role = "judge"
    adapter = "openai_thinking"
    endpoints = [
        {
            "api_base": f"http://127.0.0.1:{port}/v1",
            "model_name": model,
            "api_key": "test",
        }
        for port, model in [(8001, "judge-a"), (8002, "judge-b")]
    ]
    endpoint_file = tmp_path / "endpoints.yaml"
    phase_file = tmp_path / "judging.yaml"

    def load_config(path):
        if str(path) == str(phase_file):
            return {"bench_name": "bench", "model_list": ["candidate"]}
        return {role: {"api_type": adapter, "parallel": 8}}

    completion = SimpleNamespace(
        make_config=load_config,
        load_model_answers=lambda path: pytest.fail(f"Unfiltered load from {path}"),
        load_questions=lambda _: [{"uid": "q1"}, {"uid": "q2"}],
        reorg_answer_file=lambda _: pytest.fail("Scoped run reorganized all answers"),
        registered_api_completion={adapter: upstream},
    )
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(completion=completion))
    monkeypatch.setitem(
        sys.modules,
        "utils.judge_utils",
        SimpleNamespace(JUDGE_SETTINGS={"category": {"baseline": "baseline"}}),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path[:])
    answer_dir = tmp_path / "data/bench/model_answer"
    judge_dir = tmp_path / "data/bench/model_judgment" / role
    for directory, files in (
        (answer_dir, ["candidate", "baseline"]),
        (judge_dir, ["candidate"]),
    ):
        directory.mkdir(parents=True)
        for name in files:
            (directory / f"{name}.jsonl").write_text('{"uid": "q1"}\n{"uid": "q2"}\n')
        (directory / "other.jsonl").write_text("malformed unrelated file\n")

    def vendor(*args, **kwargs):
        assert completion.make_config(endpoint_file)[role]["parallel"] == 2
        assert set(completion.load_model_answers("data/bench/model_answer")) == {
            "candidate",
            "baseline",
        }
        judgments = completion.load_model_answers(f"data/bench/model_judgment/{role}")
        assert set(judgments) == {"candidate"}
        complete = completion.registered_api_completion[adapter]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(lambda e: complete(model=role, api_dict=e), endpoints * 4)
            )
        for (model, client), endpoint in zip(results, endpoints * 4, strict=True):
            assert model == endpoint["model_name"]
            assert client.options == {
                "base_url": endpoint["api_base"],
                "api_key": "test",
            }

    monkeypatch.setattr(arena_runtime.runpy, "run_path", vendor)
    arena_runtime.run_phase(
        tmp_path / "gen_judgment.py",
        role,
        2,
        ["--endpoint-file", str(endpoint_file), "--setting-file", str(phase_file)],
    )
    assert len(created) == len(closed) == 2
    assert completion.registered_api_completion[adapter] is upstream

    def vendor_generation(*args, **kwargs):
        answers = completion.load_model_answers("data/bench/model_answer")
        assert set(answers) == {"candidate"}
        assert set(answers["candidate"]) == {"q1"}
        assert completion.load_questions("data/bench/question.jsonl") == [{"uid": "q1"}]
        completion.reorg_answer_file("data/bench/model_answer/candidate.jsonl")

    monkeypatch.setattr(arena_runtime.runpy, "run_path", vendor_generation)
    arena_runtime.run_phase(
        tmp_path / "gen_answer.py",
        role,
        2,
        ["--endpoint-file", str(endpoint_file), "--config-file", str(phase_file)],
        question_ids={"q1"},
    )


def test_single_gpu_zero_keeps_resident_weights_in_stage_two(monkeypatch):
    from accelerate.utils import DistributedType

    from genealogy_artifacts import training

    captured = {}
    monkeypatch.setattr(
        training, "DeepSpeedPlugin", lambda **kwargs: captured.update(kwargs)
    )
    accelerator = SimpleNamespace(
        num_processes=1,
        device=SimpleNamespace(type="cuda"),
        distributed_type=DistributedType.DEEPSPEED,
    )
    monkeypatch.setattr(training, "Accelerator", lambda **kwargs: accelerator)
    settings = SimpleNamespace(
        backend="zero2-local",
        micro_batch_packs=1,
        accumulation=2,
        learning_rate=2e-5,
        local_bf16_optimizer=True,
    )
    assert training.setup_accelerator(settings) is accelerator
    config = captured["hf_ds_config"]
    assert config["zero_optimization"]["stage"] == 2
    assert config["zero_optimization"]["reduce_bucket_size"] == 33_554_432
    assert "offload_param" not in config["zero_optimization"]
    assert config["zero_optimization"]["offload_optimizer"]["device"] == "cpu"
    assert config["bf16"]["bf16_optimizer_states"]
    assert not captured["zero3_init_flag"]
    settings.local_reduce_bucket_elements = 16_777_216
    training.setup_accelerator(settings)
    assert (
        captured["hf_ds_config"]["zero_optimization"]["reduce_bucket_size"]
        == 16_777_216
    )
    settings.backend = "zero3-local"
    settings.local_bf16_optimizer = False
    settings.local_zero3_prefetch_elements = 0
    settings.local_zero3_live_elements = 125_000_000
    settings.local_zero3_reuse_elements = 250_000_000
    training.setup_accelerator(settings)
    config = captured["hf_ds_config"]
    assert config["zero_optimization"]["reduce_bucket_size"] == 16_777_216
    assert config["zero_optimization"]["offload_param"]["device"] == "cpu"
    assert config["zero_optimization"]["stage3_prefetch_bucket_size"] == 0
    assert config["zero_optimization"]["stage3_max_live_parameters"] == 125_000_000
    assert config["zero_optimization"]["stage3_max_reuse_distance"] == 250_000_000
    assert config["bf16"] == {"enabled": True}
    assert captured["zero3_init_flag"]
    settings.local_bf16_master = True
    training.setup_accelerator(settings)
    assert captured["hf_ds_config"]["bf16"] == {
        "enabled": True,
        "bf16_master_weights_and_grads": True,
    }
    settings.local_reduce_bucket_elements = None
    for saved, expected in (
        ({}, 500_000_000),
        ({"local_reduce_bucket_elements": 4096}, 4096),
    ):
        bucket = training.local_reduce_bucket(settings, saved)
        training.setup_accelerator(settings, local_bucket=bucket)
        assert (
            captured["hf_ds_config"]["zero_optimization"]["reduce_bucket_size"]
            == expected
        )


def test_cuda_training_requires_packed_fa4():
    from genealogy_artifacts.training import training_attention

    for backend in ("zero2-local", "zero3-local", "zero3", "fsdp2"):
        assert training_attention(backend) == "flex_fa4"
        assert training_attention(backend, saved="flex_fa4") == "flex_fa4"
    assert training_attention("cpu") == "eager"
    with pytest.raises(ValueError, match="requires --attention flex_fa4"):
        training_attention("zero2-local", requested="sdpa")
    with pytest.raises(ValueError, match="cannot resume attention backend"):
        training_attention("fsdp2", saved="sdpa")


def test_benchmark_retry_preserves_recorded_model_configuration(tmp_path, capsys):
    log = tmp_path / "prior run.eval"
    log.touch()
    args = parser().parse_args(
        [
            "benchmark-retry",
            str(log),
            "--max-connections",
            "4",
            "--inspect-checkpoint",
            "turn:10",
            "--dry-run",
        ]
    )
    benchmark.retry_benchmarks(args)
    line = capsys.readouterr().out
    assert "inspect eval-retry --checkpoint=turn:10 --max-connections 4" in line
    assert f"'{log}'" in line
    assert f"--log-dir {tmp_path}" in line
    assert "--model" not in line
    assert "--max-samples" not in line


def test_benchmark_retry_reuses_only_complete_inspect_logs(tmp_path, monkeypatch):
    finished = {
        "status": "success",
        "eval": {"config": {"epochs": 1}},
        "results": {"total_samples": 2, "completed_samples": 2, "scores": [{}]},
        "reductions": [{"scorer": "choice", "samples": [{}, {}]}],
    }
    headers = {
        "done.eval": finished,
        "partial.eval": {
            **finished,
            "results": dict(finished["results"], completed_samples=1),
        },
        "invalidated.eval": dict(finished, invalidated=True),
        "unscored.eval": {**finished, "results": dict(finished["results"], scores=[])},
        "missing-grade.eval": dict(finished, reductions=[{"samples": [{}]}]),
    }
    for name in headers:
        (tmp_path / name).touch()
    (tmp_path / "alias.eval").symlink_to(tmp_path / "partial.eval")
    read = []
    retried = []

    def dump(command, **kwargs):
        assert command[:4] == ["inspect", "log", "dump", "--header-only"]
        name = Path(command[-1]).name
        read.append(name)
        return SimpleNamespace(returncode=0, stdout=json.dumps(headers[name]))

    monkeypatch.setattr(benchmark.subprocess, "run", dump)
    monkeypatch.setattr(
        benchmark,
        "run_inspect",
        lambda command, count: retried.append((command, count)),
    )
    logs = [str(tmp_path / name) for name in (*headers, "alias.eval", "done.eval")]
    benchmark.retry_benchmarks(parser().parse_args(["benchmark-retry", *logs]))
    assert read == list(headers)
    [(command, count)] = retried
    assert command[-4:] == logs[1:5]
    assert count == 4


def test_benchmark_retry_batches_inspect_headers_across_directories(
    tmp_path, monkeypatch
):
    inspect = tmp_path / "inspect"
    python = tmp_path / "python"
    inspect.write_text("#!/bin/sh\nfrom inspect_ai._cli.main import main\n")
    python.touch(mode=0o700)
    monkeypatch.setattr(benchmark.shutil, "which", lambda name: str(inspect))
    logs = [tmp_path / directory / "run.eval" for directory in ("first", "second")]
    for log in logs:
        log.parent.mkdir()
        log.touch()
    expected = [str(log) for log in logs]

    def read_batch(command, *, input, **kwargs):
        assert command[:3] == [str(python), "-I", "-c"]
        assert json.loads(input) == expected
        finished = {
            "status": "success",
            "eval": {"config": {"epochs": 1}},
            "results": {"total_samples": 1, "completed_samples": 1, "scores": [{}]},
            "reductions": [{"samples": [{}]}],
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps([finished, None]))

    retried = []
    monkeypatch.setattr(benchmark.subprocess, "run", read_batch)
    monkeypatch.setattr(
        benchmark, "run_inspect", lambda command, count: retried.append(command)
    )
    benchmark.retry_benchmarks(parser().parse_args(["benchmark-retry", *expected]))
    assert [command[-1] for command in retried] == expected[1:]


def test_arena_requires_usable_answers_and_two_matching_judgments(tmp_path):
    def write(path, *rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    data = tmp_path / "data" / benchmark.ARENA_BENCHMARK
    write(
        data / "question.jsonl",
        {"uid": "q1", "category": "hard_prompt", "prompt": "question"},
    )
    args = SimpleNamespace(
        model="apertus",
        arena_phase="answers",
        arena_category="hard_prompt",
    )
    benchmark.check_arena_artifacts(args, tmp_path)
    answer = {
        "uid": "q1",
        "messages": [{"role": "assistant", "content": {"answer": "example"}}],
    }
    write(data / "model_answer/apertus.jsonl", answer)
    benchmark.check_arena_artifacts(args, tmp_path, after_answers=True)
    args.arena_phase = "judge"
    baseline = benchmark.ARENA_BASELINES["hard_prompt"]
    config = tmp_path / "config"
    config.mkdir()
    (config / "arena-hard-v2.0.yaml").write_text(
        yaml.safe_dump(
            {
                "judge_model": "gpt-4.1",
                "prompt_template": "{QUESTION}:{ANSWER_A}:{ANSWER_B}",
            }
        )
    )
    with pytest.raises(FileNotFoundError, match=baseline):
        benchmark.check_arena_artifacts(args, tmp_path)
    baseline_path = data / "model_answer" / f"{baseline}.jsonl"
    baseline_answer = {**answer, "messages": [{"content": {"answer": "baseline"}}]}
    write(baseline_path, baseline_answer)
    benchmark.check_arena_artifacts(args, tmp_path)
    args.arena_phase = "score"
    judgment_path = data / "model_judgment/gpt-4.1/apertus.jsonl"
    judgment = {
        "uid": "q1",
        "category": "hard_prompt",
        "model": "apertus",
        "judge": "gpt-4.1",
        "baseline": baseline,
        "games": [
            {
                "score": "A>B",
                "prompt": [{"role": "user", "content": "question:baseline:example"}],
            },
            {
                "score": None,
                "prompt": [{"role": "user", "content": "question:example:baseline"}],
            },
        ],
    }
    write(judgment_path, judgment)
    with pytest.raises(ValueError, match="invalid judgment pairs"):
        benchmark.check_arena_artifacts(args, tmp_path)
    judgment["games"][1]["score"] = "B>A"
    write(judgment_path, judgment)
    benchmark.check_arena_artifacts(args, tmp_path)
    args.arena_phase = "judge"
    _, (_, usable) = benchmark.check_arena_artifacts(args, tmp_path)
    assert usable("q1", judgment)
    baseline_answer["messages"][0]["content"]["answer"] = "new baseline"
    write(baseline_path, baseline_answer)
    _, (_, usable) = benchmark.check_arena_artifacts(args, tmp_path)
    assert not usable("q1", judgment)
    args.arena_phase = "score"
    with pytest.raises(ValueError, match="invalid judgment pairs"):
        benchmark.check_arena_artifacts(args, tmp_path)
    baseline_path.unlink()
    benchmark.check_arena_artifacts(args, tmp_path)


def test_arena_resume_preserves_valid_rows_and_original(tmp_path):
    path = tmp_path / "apertus.jsonl"
    valid = {"uid": "q1", "messages": [{"content": {"answer": "valid"}}]}
    invalid = {"uid": "q2", "messages": [{"content": {"answer": ""}}]}
    original = (json.dumps(valid) + "\n" + json.dumps(invalid) + '\n{"uid":').encode()
    path.write_bytes(original)
    questions = {"q1": {}, "q2": {}}
    benchmark.repair_arena_resume_file(path, questions, benchmark.usable_arena_answer)
    assert benchmark.arena_records(path) == {"q1": valid}
    [backup] = list(tmp_path.glob("*.before-resume"))
    assert backup.read_bytes() == original
    benchmark.repair_arena_resume_file(path, questions, benchmark.usable_arena_answer)
    assert list(tmp_path.glob("*.before-resume")) == [backup]

    conflicting = {"uid": "q1", "messages": [{"content": {"answer": "other"}}]}
    data = json.dumps(valid) + "\n" + json.dumps(conflicting) + "\n"
    path.write_text(data)
    with pytest.raises(ValueError, match="Conflicting usable Arena-Hard rows"):
        benchmark.repair_arena_resume_file(
            path, questions, benchmark.usable_arena_answer
        )
    assert path.read_text() == data


def test_arena_complete_resume_skips_vendor_and_honors_lock(tmp_path, monkeypatch):
    data = tmp_path / "data" / benchmark.ARENA_BENCHMARK
    answers = data / "model_answer"
    answers.mkdir(parents=True)
    (data / "question.jsonl").write_text('{"uid":"q1","category":"hard_prompt"}\n')
    valid = {"uid": "q1", "messages": [{"content": {"answer": "valid"}}]}
    (answers / "apertus.jsonl").write_text(json.dumps(valid) + "\n")
    monkeypatch.setattr(
        benchmark.subprocess, "run", lambda *a, **kw: pytest.fail("Vendor started")
    )
    args = SimpleNamespace(model="apertus", arena_phase="answers")
    with benchmark.arena_phase_lock(tmp_path):
        with pytest.raises(ValueError, match="phase is already running"):
            benchmark.run_arena_phase(args, ["vendor"], tmp_path, None)
    benchmark.run_arena_phase(args, ["vendor"], tmp_path, None)


def test_scoped_arena_repair_keeps_other_rows_byte_for_byte(tmp_path):
    path = tmp_path / "answers.jsonl"
    other = b'{ "uid": "q2",  "messages": [] }\n'
    scoped_invalid = b'{"uid":"q1","messages":[]}\n'
    path.write_bytes(other + scoped_invalid)
    assert (
        benchmark.repair_arena_resume_file(
            path, {"q1": {}}, benchmark.usable_arena_answer, preserve_other=True
        )
        == 0
    )
    assert path.read_bytes() == other
    (backup,) = tmp_path.glob("*.before-resume")
    assert backup.read_bytes() == other + scoped_invalid


def test_tau_cli_passes_the_data_dir_to_the_upstream_worker(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        benchmark.subprocess, "run", lambda command, **kwargs: calls.append(kwargs)
    )
    args = parser().parse_args(
        [
            "benchmark",
            "tau-bench-text-v1",
            "--model",
            "openai/apertus",
            "--log-dir",
            str(tmp_path),
            "--tau-data-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    with pytest.raises(ValueError, match="text.json"):
        benchmark.run_benchmarks(args)
    manifest = tmp_path / "tau2/benchmarks/text.json"
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    benchmark.run_benchmarks(args)
    assert len(calls) == 1
    assert calls[0]["env"]["TAU2_DATA_DIR"] == str(tmp_path)


def test_tau_success_requires_scored_requested_trials(tmp_path):
    output_dir = tmp_path / "run"
    scoped = {
        "benchmark_version": "text-v1",
        "expected_trials": 1,
        "scored_trials": 1,
        "error_trials": 0,
        "unscored_trials": 0,
        "missing_trials": 0,
        "complete": True,
    }
    full = {**scoped, "expected_trials": 900, "missing_trials": 899, "complete": False}

    def command(scope):
        output = (
            "Overall pass@1: incomplete\n"
            f"{json.dumps(full)}\nRequested scope:\n{json.dumps(scope)}\n"
        )
        return [
            sys.executable,
            "-c",
            f"print({output!r})",
            "--save-to",
            str(output_dir),
        ]

    with benchmark.benchmark_lock(tmp_path / ".run.lock", "occupied"):
        with pytest.raises(ValueError, match="τ-bench run is already using"):
            benchmark.run_tau(command(scoped), None)
    assert not output_dir.exists()
    benchmark.run_tau(command(scoped), None)
    partial = {**scoped, "expected_trials": 2, "error_trials": 1}
    # The upstream summary can be marked complete while excluding errors.
    with pytest.raises(ValueError, match="1/2 requested trials .*1 errors"):
        benchmark.run_tau(command(partial), None)


def test_tau_assertion_endpoint_is_bound_across_resumes(tmp_path):
    output = tmp_path / "run"
    endpoint = "http://127.0.0.1:8003/v1"
    alternate = "http://127.0.0.1:8004/v1"
    benchmark.bind_tau_assertion_endpoint(output, endpoint)
    assert not output.exists()
    record = tmp_path / ".run.assertion-judge.json"
    assert json.loads(record.read_text()) == {"base_url": endpoint}
    output.mkdir()
    (output / "benchmark-plan.json").touch()
    benchmark.bind_tau_assertion_endpoint(output, endpoint)
    for changed in (None, alternate):
        with pytest.raises(ValueError, match="new τ-bench output directory"):
            benchmark.bind_tau_assertion_endpoint(output, changed)
    assert json.loads(record.read_text()) == {"base_url": endpoint}
