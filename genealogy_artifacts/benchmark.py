"""Launch capability evaluations with native scorers and concurrent inference."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml

from .serving import APERTUS_TEXT, GEMMA_MODEL_TYPES, PAGED_SDPA

TASK_FILE = Path(__file__).with_name("benchmark_tasks.py")
ARENA_RUNTIME = Path(__file__).with_name("arena_runtime.py")
SERVING_MODEL_TYPES = {APERTUS_TEXT, "llama", "gpt_oss", *GEMMA_MODEL_TYPES}
INSPECT_TASKS = {
    "math-500": f"{TASK_FILE}@math_500",
    "omni-math": f"{TASK_FILE}@omni_math",
    "ifbench": f"{TASK_FILE}@ifbench",
    "mmlu-pro": f"{TASK_FILE}@mmlu_pro",
    "gpqa-diamond": "inspect_evals/gpqa_diamond",
    "bfcl-multi-turn": "inspect_evals/bfcl",
    "swe-bench-verified": f"{TASK_FILE}@swe_bench_verified",
}
BFCL_MULTI_TURN_CATEGORIES = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)
INSPECT_NUMERIC_SUBSETS = {
    "mmlu-pro": r"0|[1-9][0-9]{0,8}",
    "omni-math": r"[1-9][0-9]{0,8}",
}
SWE_INSTANCE_ID = re.compile(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-[0-9]+")
TASKS = (*INSPECT_TASKS, "tau-bench-text-v1", "arena-hard-auto")
ARENA_BENCHMARK = "arena-hard-v2.0"
ARENA_BASELINES = {
    "hard_prompt": "o3-mini-2025-01-31",
    "creative_writing": "gemini-2.0-flash-001",
}
ARENA_VERDICTS = {
    "A>>B",
    "A>B",
    "A=B",
    "A<B",
    "A<<B",
    "B>>A",
    "B>A",
    "B=A",
    "B<A",
    "B<<A",
}


def arena_model_name(args):
    name = args.model.partition("/")[2] or args.model
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Arena-Hard requires a model alias without path components")
    return name


def serve_command(args):
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    config = json.loads((checkpoint / "config.json").read_text())
    model_type = config.get("model_type")
    if model_type not in SERVING_MODEL_TYPES:
        raise ValueError(f"Unsupported model type for local serving: {model_type!r}")
    attention = args.attention or ("eager" if model_type == "gpt_oss" else "sdpa")
    if attention not in {"sdpa", "eager", PAGED_SDPA}:
        raise ValueError(f"Unsupported serving attention {attention!r}")
    if args.continuous_batching and attention == "sdpa":
        attention = PAGED_SDPA
    if model_type == "gpt_oss" and attention != "eager":
        raise ValueError(
            "GPT-OSS requires eager serving attention to preserve "
            "its learned attention sinks"
        )
    if attention == PAGED_SDPA and not args.continuous_batching:
        raise ValueError("Paged SDPA requires --continuous-batching")
    command = [
        sys.executable,
        "-m",
        "genealogy_artifacts.serving",
        "serve",
        str(checkpoint),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--device",
        args.device,
        "--log-level",
        "info",
        "--dtype",
        "float32" if args.device == "cpu" else "bfloat16",
        "--attn-implementation",
        attention,
    ]
    if args.model_alias:
        command[3:3] = ["--model-alias", args.model_alias]
    if adapter := getattr(args, "adapter", None):
        if model_type != APERTUS_TEXT:
            raise ValueError("--adapter requires an Apertus 1.5 text checkpoint")
        command[3:3] = ["--adapter", str(Path(adapter).resolve(strict=True))]
    if args.compiled_xielu:
        if model_type != APERTUS_TEXT:
            raise ValueError("--compiled-xielu requires an Apertus 1.5 text checkpoint")
        command.insert(3, "--compiled-xielu")
    if args.no_prefix_cache:
        if not args.continuous_batching:
            raise ValueError("--no-prefix-cache requires --continuous-batching")
        command.insert(3, "--no-prefix-cache")
    cache_fraction = getattr(args, "cache_memory_fraction", None)
    if cache_fraction is not None:
        if not args.continuous_batching:
            raise ValueError("--cache-memory-fraction requires --continuous-batching")
        if not 0 < cache_fraction <= 1:
            raise ValueError("--cache-memory-fraction must be in (0, 1]")
    if args.continuous_batching:
        if args.device != "cuda":
            raise ValueError("Continuous batching requires the CUDA serving path")
        if model_type in {"gpt_oss", "gemma4", "gemma4_unified"}:
            raise ValueError(
                f"Continuous batching is unavailable for local {model_type} serving"
            )
        command.append("--continuous-batching")
        if args.max_batch_tokens is not None:
            command.extend(["--cb-max-batch-tokens", str(args.max_batch_tokens)])
        if cache_fraction is not None:
            command.extend(["--cb-max-memory-percent", str(cache_fraction)])
        if args.cache_page_size is not None:
            size = args.cache_page_size
            if size < 4:
                raise ValueError("--cache-page-size must be at least 4 tokens")
            command.extend(["--cb-block-size", str(size)])
    elif args.max_batch_tokens is not None:
        raise ValueError("--max-batch-tokens requires --continuous-batching")
    elif args.cache_page_size is not None:
        raise ValueError("--cache-page-size requires --continuous-batching")
    return command


def serve_checkpoint(args):
    command = serve_command(args)
    if args.dry_run:
        print(shlex.join(command))
    else:
        subprocess.run(command, check=True)


def inspect_command(args, tasks):
    numeric_ids = INSPECT_NUMERIC_SUBSETS.get(tasks[0]) if len(tasks) == 1 else None
    swe_subset = len(tasks) == 1 and tasks[0] == "swe-bench-verified"
    command = [
        "inspect",
        "eval",
        "--json",
        *(INSPECT_TASKS[name] for name in tasks),
        "--model",
        args.model,
        "--log-dir",
        args.log_dir,
        "--max-connections",
        str(args.max_connections),
        "--max-samples",
        str(args.max_samples),
    ]
    if args.max_sandboxes is not None:
        command.extend(["--max-sandboxes", str(args.max_sandboxes)])
    if args.model_base_url:
        command.extend(["--model-base-url", args.model_base_url])
    if args.inspect_chat_completions:
        if not args.model.startswith("openai/"):
            raise ValueError(
                "--inspect-chat-completions requires an Inspect openai/ model"
            )
        command.extend(["-M", "responses_api=false"])
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
        if (numeric_ids or swe_subset) and not getattr(args, "inspect_sample_id", ()):
            command.extend(["-T", f"materialize_limit={args.limit}"])
    if args.inspect_max_tokens is not None:
        command.extend(["--max-tokens", str(args.inspect_max_tokens)])
    if args.inspect_max_tasks is not None:
        command.extend(["--max-tasks", str(args.inspect_max_tasks)])
    if sample_ids := getattr(args, "inspect_sample_id", ()):
        command.extend(["--sample-id", ",".join(sample_ids)])
        if numeric_ids and all(re.fullmatch(numeric_ids, item) for item in sample_ids):
            ids = json.dumps([int(item) for item in sample_ids], separators=(",", ":"))
            command.extend(["-T", f"materialize_ids={ids}"])
        elif swe_subset and all(SWE_INSTANCE_ID.fullmatch(item) for item in sample_ids):
            ids = json.dumps(sample_ids, separators=(",", ":"))
            command.extend(["-T", f"materialize_ids={ids}"])
    if getattr(args, "inspect_sandbox_prebuilt", False):
        command.append("--sandbox-prebuilt")
    if checkpoint := getattr(args, "inspect_checkpoint", None):
        command.append(f"--checkpoint={checkpoint}")
    if "gpqa-diamond" in tasks and args.gpqa_epochs is not None:
        command.extend(["--epochs", str(args.gpqa_epochs)])
    if "bfcl-multi-turn" in tasks:
        command.extend(["-T", f"categories={json.dumps(BFCL_MULTI_TURN_CATEGORIES)}"])
    if "omni-math" in tasks:
        if not args.omni_judge:
            raise ValueError("Omni-MATH requires an explicit --omni-judge")
        judge = args.omni_judge
        if args.omni_judge_base_url:
            model_args = {"base_url": args.omni_judge_base_url}
            if args.inspect_chat_completions and judge.startswith("openai/"):
                model_args["responses_api"] = False
            judge = json.dumps({"model": judge, "model_args": model_args})
        command.extend(["--model-role", f"omni_judge={judge}"])
    return command


def run_inspect(command, expected_logs):
    completed = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("event") == "done":
                completed = record.get("logs")
        if status := process.wait():
            raise subprocess.CalledProcessError(status, command)
    if not isinstance(completed, list) or len(completed) != expected_logs:
        raise ValueError("Inspect did not report a terminal log for each evaluation")
    failed = [log for log in completed if log["status"] != "success"]
    if failed:
        details = "\n".join(
            f"{log['task']} ({log['status']})"
            + (f" — {log['location']}" if log.get("location") else "")
            for log in failed
        )
        raise ValueError(f"Inspect evaluations did not succeed\n{details}")
    return completed


def tau_command(args):
    workers = min(args.tau_workers, args.max_connections)
    per_worker = (args.max_connections + workers - 1) // workers
    command = [
        "tau2",
        "run",
        "--benchmark",
        "text",
        "--agent-llm",
        args.model,
        "--save-to",
        str(Path(args.log_dir).resolve() / "tau-text-v1"),
        "--workers",
        str(workers),
        "--max-concurrency",
        str(per_worker),
        "--global-limit",
        str(args.max_connections),
    ]
    agent_args = {}
    if args.model_base_url:
        agent_args["api_base"] = args.model_base_url
    if limit := getattr(args, "tau_agent_max_tokens", None):
        agent_args["max_tokens"] = limit
    if agent_args:
        command.extend(["--agent-llm-args", json.dumps(agent_args)])
    if args.tau_user_model:
        command.extend(["--user-llm", args.tau_user_model])
    if args.tau_user_base_url:
        if not args.tau_user_model:
            raise ValueError("--tau-user-base-url requires --tau-user-model")
        command.extend(
            ["--user-llm-args", json.dumps({"api_base": args.tau_user_base_url})]
        )
    judge = getattr(args, "tau_communicate_judge", None)
    judge_url = getattr(args, "tau_communicate_judge_base_url", None)
    if judge_url and not judge:
        raise ValueError(
            "--tau-communicate-judge-base-url requires --tau-communicate-judge"
        )
    if judge:
        config = {"model": judge}
        if judge_url:
            config["model_args"] = {"api_base": judge_url}
        command.extend(["--communicate-judge", json.dumps(config)])
    if args.tau_domain:
        command.extend(["--domain", args.tau_domain])
    if args.tau_language:
        command.extend(["--language", args.tau_language])
    if args.limit is not None:
        if not (args.tau_domain and args.tau_language):
            raise ValueError("τ-bench --limit requires one domain and one language")
        command.extend(["--num-tasks", str(args.limit)])
    task_ids = getattr(args, "tau_task_id", ())
    if max_steps := getattr(args, "tau_max_steps", None):
        if args.limit is None and not task_ids:
            raise ValueError("--tau-max-steps requires --limit or --tau-task-id")
        command.extend(["--max-steps", str(max_steps)])
    if task_ids:
        if args.limit is not None:
            raise ValueError("Use --tau-task-id or --limit for τ-bench")
        if not (args.tau_domain and args.tau_language):
            raise ValueError("--tau-task-id requires one domain and one language")
        command.extend(["--task-ids", *task_ids])
    if args.dry_run:
        command.append("--dry-run")
    return command


def tau_requested_summary(report):
    decoder = json.JSONDecoder()
    try:
        report = report.lstrip()
        summary, end = decoder.raw_decode(report)
        remainder = report[end:].strip()
        if remainder.startswith("Requested scope:"):
            summary, _ = decoder.raw_decode(
                remainder.removeprefix("Requested scope:").lstrip()
            )
    except json.JSONDecodeError as error:
        raise ValueError("τ-bench did not report a valid coverage summary") from error
    return validate_tau_summary(summary, require_complete=True)


def validate_tau_summary(summary, *, require_complete):
    if not isinstance(summary, dict) or summary.get("benchmark_version") != "text-v1":
        raise ValueError("Expected a τ-bench text-v1 coverage summary")
    fields = (
        "expected_trials",
        "scored_trials",
        "error_trials",
        "unscored_trials",
        "missing_trials",
    )
    counts = [summary.get(key) for key in fields]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("τ-bench reported invalid coverage counts")
    expected, scored, errors, unscored, missing = counts
    if expected == 0 or scored + errors + unscored + missing != expected:
        raise ValueError("τ-bench reported inconsistent coverage counts")
    if require_complete and (summary.get("complete") is not True or scored != expected):
        raise ValueError(
            f"τ-bench scored {scored}/{expected} requested trials "
            f"({errors} errors, {unscored} unscored, {missing} missing)"
        )
    return summary


def score_saved_tau(args):
    root = Path(args.results).resolve()
    if not (root / "benchmark-frame.json").is_file():
        raise ValueError("Supply a saved τ-bench matrix directory containing its frame")
    environment = os.environ.copy()
    if args.tau_data_dir:
        environment["TAU2_DATA_DIR"] = str(Path(args.tau_data_dir).resolve())
    script = """\
import json
from pathlib import Path
import sys
from tau2.metrics.benchmark import load_saved_benchmark

submission = load_saved_benchmark(Path(sys.argv[1])).submission
print(json.dumps({
    "official": submission.summary.model_dump(mode="json"),
    "requested": (submission.requested.model_dump(mode="json")
                  if submission.requested is not None else None),
}))
"""
    process = subprocess.run(
        [args.tau_python, "-c", script, str(root)],
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    result = json.loads(process.stdout)
    official = validate_tau_summary(result["official"], require_complete=False)
    requested = result["requested"]
    selected = (
        validate_tau_summary(requested, require_complete=False)
        if requested is not None
        else official
    )
    result["all_requested_trials_scored"] = (
        selected["scored_trials"] == selected["expected_trials"]
    )
    report = json.dumps(result, indent=2) + "\n"
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    print(report, end="")


def tau_environment(args):
    environment = {}
    if args.tau_data_dir:
        directory = Path(args.tau_data_dir).resolve()
        if not (directory / "tau2/benchmarks/text.json").is_file():
            raise ValueError("--tau-data-dir must contain tau2/benchmarks/text.json")
        environment["TAU2_DATA_DIR"] = str(directory)
    endpoint = args.tau_assertion_judge_base_url
    if endpoint:
        if not (args.model_base_url and args.tau_user_base_url) or (
            args.tau_domain in {None, "airline"}
            and not args.tau_communicate_judge_base_url
        ):
            raise ValueError(
                "--tau-assertion-judge-base-url requires explicit agent, user, "
                "and any communication judge endpoints"
            )
        # The pinned release hardcodes the assertion judge model. LiteLLM uses
        # this fallback for its calls, while explicit role endpoints take priority.
        environment["OPENAI_BASE_URL"] = endpoint
    return {**os.environ, **environment} if environment else None


def bind_tau_assertion_endpoint(path, endpoint):
    record = path.with_name(f".{path.name}.assertion-judge.json")
    previous = json.loads(record.read_bytes())["base_url"] if record.is_file() else None
    if previous == endpoint:
        return
    if path.is_dir() and any(path.iterdir()):
        raise ValueError(
            "Use a new τ-bench output directory to change the assertion endpoint"
        )
    with TemporaryDirectory(prefix=".tau-route-", dir=path.parent) as scratch:
        pending = Path(scratch) / record.name
        pending.write_text(json.dumps({"base_url": endpoint}) + "\n")
        os.replace(pending, record)


def run_tau(command, environment, *, assertion_endpoint=None):
    command = [*command, "--json"]
    path = Path(command[command.index("--save-to") + 1]).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    report = None
    with benchmark_lock(lock_path, f"A τ-bench run is already using {path}") as lock_fd:
        bind_tau_assertion_endpoint(path, assertion_endpoint)
        with subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=(lock_fd,),
        ) as process:
            for line in process.stdout:
                if report is None:
                    print(line, end="", flush=True)
                    if line.startswith("Overall pass@1:"):
                        report = []
                else:
                    report.append(line)
            if status := process.wait():
                raise subprocess.CalledProcessError(status, command)
    try:
        summary = tau_requested_summary("".join(report or ()))
    except ValueError as error:
        raise ValueError(f"{error}. Results saved under {path}") from error
    print(
        f"τ-bench scored all {summary['scored_trials']} requested trials. "
        f"Results saved under {path}."
    )
    if summary.get("score") is not None:
        print(f"Requested pass@1: {summary['score']:.1%}")


def arena_commands(args):
    if args.limit is not None:
        raise ValueError("Arena-Hard scoring requires the configured benchmark set")
    if not args.arena_checkout:
        raise ValueError("Arena-Hard requires --arena-checkout")
    checkout = Path(args.arena_checkout).resolve()
    bench = ARENA_BENCHMARK
    model = arena_model_name(args)
    generation = checkout / "config/gen_answer_config.yaml"
    scoring = checkout / "config/arena-hard-v2.0.yaml"
    gen = yaml.safe_load(generation.read_text())
    judge = yaml.safe_load(scoring.read_text())
    if any(
        c["bench_name"] != bench or c["model_list"] != [model] for c in (gen, judge)
    ):
        raise ValueError(
            f"Both Arena-Hard configs must select only {model!r} and {bench}"
        )
    if args.model_base_url:
        raise ValueError("Set the Arena-Hard model URL in --arena-endpoints")
    # Keep a virtual environment's executable symlink at its original path.
    python = (
        str(Path(args.arena_python).absolute()) if args.arena_python else sys.executable
    )
    ids = getattr(args, "arena_question_id", ())
    scope = ["--question-ids-json", json.dumps(ids)] if ids else []
    if args.arena_phase == "score":
        command = [
            python,
            str(ARENA_RUNTIME),
            "show_result.py",
            *scope,
            bench,
            judge["judge_model"],
            args.arena_category,
            model,
        ]
        return [command], checkout
    if not args.arena_endpoints:
        raise ValueError("Arena-Hard generation and judging require --arena-endpoints")
    endpoints = Path(args.arena_endpoints).resolve()
    is_candidate = args.arena_phase == "answers"
    role = model if is_candidate else judge["judge_model"]
    if role not in yaml.safe_load(endpoints.read_text()):
        raise ValueError(f"Arena-Hard endpoint config is missing {role!r}")
    command = [
        python,
        str(ARENA_RUNTIME),
        "gen_answer.py" if is_candidate else "gen_judgment.py",
        *scope,
        role,
        str(args.max_connections),
        "--config-file" if is_candidate else "--setting-file",
        str(generation if is_candidate else scoring),
        "--endpoint-file",
        str(endpoints),
    ]
    return [command], checkout


def arena_records(path, selection=None):
    records = {}
    wanted = set(selection) if selection is not None else None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if wanted is not None and row["uid"] not in wanted:
                continue
            if row["uid"] in records:
                raise ValueError(
                    f"Duplicate Arena-Hard UID in {path.name}: {row['uid']}"
                )
            records[row["uid"]] = row
    return records


def usable_arena_answer(row):
    try:
        answer = row["messages"][-1]["content"]["answer"]
    except (IndexError, KeyError, TypeError):
        return False
    return isinstance(answer, str) and bool(answer.strip())


def check_arena_answers(path, expected):
    rows = arena_records(path, expected)
    missing = sorted(
        uid for uid in expected if not usable_arena_answer(rows.get(uid, {}))
    )
    if missing:
        raise ValueError(
            f"{path.name} is missing {len(missing)} usable answers; "
            f"first UID: {missing[0]}"
        )
    return {uid: rows[uid]["messages"][-1]["content"]["answer"] for uid in expected}


def usable_arena_judgment(row, category, model, judge):
    games = row.get("games")
    return (
        row.get("category") == category
        and row.get("model") == model
        and row.get("judge") == judge
        and row.get("baseline") == ARENA_BASELINES[category]
        and isinstance(games, list)
        and len(games) == 2
        and all(
            isinstance(game, dict)
            and isinstance(score := game.get("score"), str)
            and score in ARENA_VERDICTS
            for game in games
        )
    )


def arena_judgments(checkout, model, questions, *, portable=False):
    config = yaml.safe_load((checkout / "config/arena-hard-v2.0.yaml").read_text())
    judge = config["judge_model"]
    data = checkout / "data" / ARENA_BENCHMARK
    path = data / "model_judgment" / judge / f"{model}.jsonl"
    answers_dir = data / "model_answer"
    candidate_file = answers_dir / f"{model}.jsonl"
    categories = {q["category"] for q in questions.values()}
    baseline_files = {
        category: answers_dir / f"{baseline}.jsonl"
        for category, baseline in ARENA_BASELINES.items()
        if category in categories
    }
    template = None
    if not portable or all(
        f.is_file() for f in (candidate_file, *baseline_files.values())
    ):
        answers = check_arena_answers(candidate_file, questions)
        baselines = {}
        for category, baseline_file in baseline_files.items():
            selected = [
                uid for uid, q in questions.items() if q["category"] == category
            ]
            baselines.update(check_arena_answers(baseline_file, selected))
        if not config.get("reference"):
            template = config["prompt_template"]

    def usable(uid, row):
        if not usable_arena_judgment(row, questions[uid]["category"], model, judge):
            return False
        if template is None:
            return True
        question = questions[uid]["prompt"]
        a, b = baselines[uid], answers[uid]
        for game, (left, right) in zip(row["games"], ((a, b), (b, a)), strict=True):
            messages = game.get("prompt")
            if not isinstance(messages, list) or not messages:
                return False
            expected = template.format(QUESTION=question, ANSWER_A=left, ANSWER_B=right)
            if messages[-1] != {"role": "user", "content": expected}:
                return False
        return True

    return path, usable


def check_arena_judgments(path, questions, usable, category):
    records = arena_records(path, questions) if path.is_file() else {}
    missing = sorted(uid for uid in questions if not usable(uid, records.get(uid, {})))
    if missing:
        raise ValueError(
            f"Arena-Hard {category} has {len(missing)} missing or invalid "
            f"judgment pairs; first UID: {missing[0]}"
        )


def check_arena_artifacts(args, checkout, *, after_answers=False):
    data = checkout / "data" / ARENA_BENCHMARK
    questions = arena_records(data / "question.jsonl")
    if not questions or any(
        row["category"] not in ARENA_BASELINES for row in questions.values()
    ):
        raise ValueError("Arena-Hard question set is empty or has an unknown category")
    if ids := getattr(args, "arena_question_id", ()):
        selected_ids = set(ids)
        missing = selected_ids - {str(uid) for uid in questions}
        if missing:
            raise ValueError(f"Unknown Arena-Hard question ID: {min(missing)}")
        questions = {
            uid: row for uid, row in questions.items() if str(uid) in selected_ids
        }
    model = arena_model_name(args)
    if args.arena_phase == "answers":
        if after_answers:
            check_arena_answers(data / "model_answer" / f"{model}.jsonl", questions)
        return questions, None
    score = args.arena_phase == "score"
    if score:
        category = args.arena_category
        questions = {
            uid: q for uid, q in questions.items() if q["category"] == category
        }
        if not questions:
            raise ValueError(f"Arena-Hard has no {category} questions")
    path, usable = arena_judgments(checkout, model, questions, portable=score)
    if score:
        check_arena_judgments(path, questions, usable, args.arena_category)
    return questions, (path, usable)


def repair_arena_resume_file(path, questions, usable, *, preserve_other=False):
    if not path.is_file():
        return 0
    remaining = {}
    lines = []
    needs_repair = False
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            complete = line.endswith(b"\n")
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if complete:
                    raise ValueError(
                        f"Malformed Arena-Hard row {number} in {path}"
                    ) from error
                needs_repair = True
                break
            uid = row.get("uid") if isinstance(row, dict) else None
            if preserve_other and isinstance(uid, (str, int)) and uid not in questions:
                lines.append(line if complete else line + b"\n")
                needs_repair |= not complete
                continue
            if (
                not isinstance(uid, (str, int))
                or uid not in questions
                or not usable(row)
            ):
                needs_repair = True
                continue
            if uid in remaining:
                if remaining[uid] != row:
                    raise ValueError(
                        f"Conflicting usable Arena-Hard rows for {uid} in {path}"
                    )
                needs_repair = True
                continue
            remaining[uid] = row
            lines.append(line if complete else line + b"\n")
            needs_repair |= not complete
    if needs_repair:
        backup = path.with_name(f".{path.name}.{uuid4().hex}.before-resume")
        with TemporaryDirectory(prefix=".arena-resume-", dir=path.parent) as scratch:
            repaired = Path(scratch) / path.name
            with repaired.open("wb") as stream:
                stream.writelines(lines)
                stream.flush()
                os.fsync(stream.fileno())
            repaired.chmod(path.stat().st_mode & 0o777)
            os.link(path, backup)
            os.replace(repaired, path)
        print(
            f"Arena-Hard kept {len(remaining)} usable rows. Original saved at {backup}"
        )
    return len(remaining)


@contextmanager
def benchmark_lock(path, busy_message):
    import fcntl

    with path.open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(busy_message) from error
        yield lock.fileno()


def arena_phase_lock(checkout):
    path = checkout / "data" / ARENA_BENCHMARK / ".distill.lock"
    return benchmark_lock(path, f"An Arena-Hard phase is already running in {checkout}")


def run_arena_phase(args, command, checkout, environment):
    with arena_phase_lock(checkout) as lock_fd:
        questions, judgments = check_arena_artifacts(args, checkout)
        model = arena_model_name(args)
        preserve_other = bool(getattr(args, "arena_question_id", ()))
        completed = 0
        if args.arena_phase == "answers":
            path = (
                checkout / "data" / ARENA_BENCHMARK / "model_answer" / f"{model}.jsonl"
            )
            completed = repair_arena_resume_file(
                path, questions, usable_arena_answer, preserve_other=preserve_other
            )
        elif args.arena_phase == "judge":
            path, usable = judgments
            completed = repair_arena_resume_file(
                path,
                questions,
                lambda row: usable(row["uid"], row),
                preserve_other=preserve_other,
            )
        if completed == len(questions):
            print(f"Arena-Hard {args.arena_phase} complete for all {completed} prompts")
            return
        subprocess.run(
            command, cwd=checkout, env=environment, check=True, pass_fds=(lock_fd,)
        )
        if args.arena_phase == "answers":
            check_arena_artifacts(args, checkout, after_answers=True)
        elif args.arena_phase == "judge":
            check_arena_judgments(path, questions, usable, "all categories")


def run_benchmarks(args):
    tasks = tuple(dict.fromkeys(args.tasks))
    if getattr(args, "arena_question_id", ()) and "arena-hard-auto" not in tasks:
        raise ValueError("--arena-question-id requires arena-hard-auto")
    if args.omni_judge_base_url and "omni-math" not in tasks:
        raise ValueError("--omni-judge-base-url requires the omni-math benchmark")
    for option in ("tau_agent_max_tokens", "tau_max_steps"):
        if getattr(args, option, None) and "tau-bench-text-v1" not in tasks:
            raise ValueError(f"--{option.replace('_', '-')} requires tau-bench-text-v1")
    runs = []
    inspect_tasks = [name for name in tasks if name in INSPECT_TASKS]
    if args.inspect_max_tokens is not None and not inspect_tasks:
        raise ValueError("--inspect-max-tokens requires an Inspect benchmark")
    if args.inspect_max_tasks is not None and not inspect_tasks:
        raise ValueError("--inspect-max-tasks requires an Inspect benchmark")
    if getattr(args, "inspect_sample_id", ()) and not inspect_tasks:
        raise ValueError("--inspect-sample-id requires an Inspect benchmark")
    if getattr(args, "inspect_sandbox_prebuilt", False) and not inspect_tasks:
        raise ValueError("--inspect-sandbox-prebuilt requires an Inspect benchmark")
    if getattr(args, "inspect_checkpoint", None) and not inspect_tasks:
        raise ValueError("--inspect-checkpoint requires an Inspect benchmark")
    separate = []
    if args.gpqa_epochs is not None:
        if "gpqa-diamond" not in inspect_tasks:
            raise ValueError("--gpqa-epochs requires the gpqa-diamond benchmark")
        separate.append("gpqa-diamond")
    if "bfcl-multi-turn" in inspect_tasks:
        separate.append("bfcl-multi-turn")
    inspect_groups = [
        [name for name in inspect_tasks if name not in separate],
        *([name] for name in separate),
    ]
    for group in inspect_groups:
        if group:
            runs.append((inspect_command(args, group), None, len(group)))
    if "tau-bench-text-v1" in tasks:
        runs.append((tau_command(args), None, None))
    if "arena-hard-auto" in tasks:
        commands, checkout = arena_commands(args)
        runs.extend((command, checkout, None) for command in commands)
    for command, cwd, expected_logs in runs:
        environment = tau_environment(args) if command[0] == "tau2" else None
        if args.dry_run:
            if cwd:
                print(f"{cwd}: {shlex.join(command)}")
            elif command[0] == "tau2":
                subprocess.run(command, env=environment, check=True)
            else:
                print(shlex.join(command))
        else:
            if cwd:
                run_arena_phase(args, command, cwd, environment)
            elif expected_logs is not None:
                run_inspect(command, expected_logs)
            elif command[0] == "tau2":
                run_tau(
                    command,
                    environment,
                    assertion_endpoint=args.tau_assertion_judge_base_url,
                )
            else:
                subprocess.run(command, cwd=cwd, env=environment, check=True)


def inspect_log_is_complete(path):
    # Keep log parsing in Inspect's environment and avoid loading transcripts.
    query = subprocess.run(
        ["inspect", "log", "dump", "--header-only", path],
        capture_output=True,
        text=True,
        check=False,
    )
    if query.returncode:
        return False
    try:
        log = json.loads(query.stdout)
    except json.JSONDecodeError:
        return False
    return inspect_header_is_complete(log)


def inspect_header_is_complete(log):
    if not isinstance(log, dict) or log.get("status") != "success":
        return False
    results = log.get("results")
    if not isinstance(results, dict) or log.get("invalidated") or log.get("error"):
        return False
    total = results.get("total_samples")
    if (
        type(total) is not int
        or total <= 0
        or results.get("completed_samples") != total
        or not results.get("scores")
    ):
        return False
    try:
        epochs = log["eval"]["config"].get("epochs") or 1
    except (AttributeError, KeyError, TypeError):
        return False
    reductions = log.get("reductions")
    return (
        type(epochs) is int
        and epochs > 0
        and total % epochs == 0
        and isinstance(reductions, list)
        and bool(reductions)
        and all(
            isinstance(record, dict)
            and isinstance(record.get("samples"), list)
            and len(record["samples"]) == total // epochs
            for record in reductions
        )
    )


def inspect_header_statuses(paths):
    """Read several local headers in one Inspect process when installed as a script."""
    executable = shutil.which("inspect") if len(paths) > 1 else None
    if executable is not None:
        try:
            with open(executable, "rb") as script:
                launcher = script.read(1024).decode()
            shebang = launcher.splitlines()[0] if launcher else ""
            sibling = Path(executable).resolve().with_name("python")
            if (
                sibling.is_file()
                and "from inspect_ai._cli.main import main" in launcher
            ):
                interpreter = sibling
            else:
                interpreter = Path(shebang[2:]) if shebang.startswith("#!") else Path()
        except (OSError, UnicodeError):
            interpreter = Path()
        if (
            interpreter.is_absolute()
            and os.access(interpreter, os.X_OK)
            and re.fullmatch(r"python(?:3(?:\.[0-9]+)?)?", interpreter.name)
        ):
            batch = subprocess.run(
                [
                    str(interpreter),
                    "-I",
                    "-c",
                    """
import json
import sys
from inspect_ai.log import read_eval_log

headers = []
for path in json.load(sys.stdin):
    try:
        headers.append(read_eval_log(path, header_only=True).model_dump(mode="json"))
    except Exception:
        headers.append(None)
print(json.dumps(headers))
""",
                ],
                input=json.dumps(paths),
                capture_output=True,
                text=True,
                check=False,
            )
            if not batch.returncode:
                try:
                    headers = json.loads(batch.stdout)
                except json.JSONDecodeError:
                    headers = None
                if isinstance(headers, list) and len(headers) == len(paths):
                    return [inspect_header_is_complete(header) for header in headers]
    return [inspect_log_is_complete(path) for path in paths]


def retry_benchmarks(args):
    command = ["inspect", "eval-retry"]
    if checkpoint := getattr(args, "inspect_checkpoint", None):
        command.append(f"--checkpoint={checkpoint}")
    for option in ("max_connections", "max_samples", "max_sandboxes"):
        value = getattr(args, option)
        if value is not None:
            command.extend([f"--{option.replace('_', '-')}", str(value)])
    by_directory = {}
    for path in dict.fromkeys(Path(log).resolve(strict=True) for log in args.logs):
        by_directory.setdefault(path.parent, []).append(str(path))
    complete = {}
    if not args.dry_run:
        paths = [log for logs in by_directory.values() for log in logs]
        complete = dict(zip(paths, inspect_header_statuses(paths), strict=True))
    for directory, logs in by_directory.items():
        pending = []
        for log in logs:
            if complete.get(log):
                print(f"Inspect evaluation already complete: {log}")
            else:
                pending.append(log)
        if not pending:
            continue
        logs = pending
        retry = [*command, "--log-dir", str(directory), "--json", *logs]
        if args.dry_run:
            print(shlex.join(retry))
        else:
            run_inspect(retry, len(logs))
