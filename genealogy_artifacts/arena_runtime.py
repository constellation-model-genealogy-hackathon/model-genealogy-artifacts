"""Run an upstream Arena-Hard HTTP phase with bounded, reusable connections."""

import json
import runpy
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from functools import partial
from io import StringIO
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch


def bootstrap_scores(battles):
    import numpy as np
    import pandas as pd

    aliases = battles["model"].map(lambda name: name.rsplit("/", 1)[-1])
    groups = list(battles["scores"].groupby(aliases))
    names = [model for model, _ in groups]
    scores = [values.to_numpy(dtype=np.float64) for _, values in groups]
    bootstraps = np.empty((100, len(groups)))
    # Match the upstream round-major order of NumPy random draws.
    for draw in bootstraps:
        for column, values in enumerate(scores):
            sample = np.random.choice(len(values), size=len(values), replace=True)
            draw[column] = values[sample].mean()
    table = pd.DataFrame(
        {"model": names * len(bootstraps), "scores": bootstraps.ravel()}
    )
    grouped = table.groupby("model", as_index=False)
    return (
        grouped.mean(),
        grouped.quantile(0.05).rename(columns={"scores": "lower"}),
        grouped.quantile(0.95).rename(columns={"scores": "upper"}),
    )


def scoped_judgment_stream(candidate, expected):
    result = StringIO()
    with candidate.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if str(row["uid"]) in expected:
                result.write(line)
                if not line.endswith("\n"):
                    result.write("\n")
    result.seek(0)
    return result


def run_score(script, benchmark, judge, category, model, question_ids=None):
    script = Path(script).resolve()
    with patch.object(sys, "path", [str(script.parent), *sys.path]):
        vendor = runpy.run_path(str(script))
    filename = f"{model}.jsonl"
    if Path(filename).name != filename or filename.startswith("."):
        raise ValueError("Arena-Hard scoring requires a model alias")
    data = Path("data") / benchmark
    candidate = data / "model_judgment" / judge / filename
    with (data / "question.jsonl").open(encoding="utf-8") as stream:
        questions = (json.loads(line) for line in stream)
        expected = {str(row["uid"]) for row in questions if row["category"] == category}
    if question_ids is not None:
        expected &= question_ids
    load_judgments = vendor["load_judgments"]
    # Reuse upstream's verdict conversion while restricting the file scan
    # to the candidate that distill already validated.
    source = str(candidate)
    loader_globals = {"glob": lambda _: [source]}
    with ExitStack() as stack:
        if question_ids is not None:
            import pandas as pd

            if not expected:
                raise ValueError(f"Arena-Hard has no selected questions for {category}")
            source = stack.enter_context(scoped_judgment_stream(candidate, expected))
            if not source.read(1):
                raise ValueError(f"Arena-Hard has no usable judgments for {category}")
            source.seek(0)
            # Pandas can coerce a subset of numeric-looking UIDs to integers.
            loader_globals["pd"] = SimpleNamespace(
                read_json=partial(pd.read_json, dtype={"uid": str}),
                concat=pd.concat,
            )
        stack.enter_context(patch.dict(load_judgments.__globals__, loader_globals))
        battles = load_judgments([judge], benchmark)
    selected = battles[
        (battles["model"] == model)
        & (battles["category"] == category)
        & battles["uid"].astype(str).isin(expected)
    ]
    if selected.empty:
        raise ValueError(f"Arena-Hard has no usable judgments for {category}")
    scored = set(selected["uid"].astype(str))
    if question_ids is not None and scored != expected:
        missing = sorted(expected - scored)
        raise ValueError(f"Arena-Hard scorer did not load judgments for {missing}")
    baseline = vendor["JUDGE_SETTINGS"][category]["baseline"]
    leaderboard = vendor["format_confidence_interval"](
        *bootstrap_scores(selected), baseline
    )
    print(f"##### Category: {category} #####")
    if question_ids is not None:
        print(f"Scoped Arena-Hard prompts scored: {len(scored)}")
    print(leaderboard.to_string())


def load_selected_answers(directory, models, question_ids=None):
    answers = {}
    for model in models:
        filename = f"{model}.jsonl"
        if Path(filename).name != filename or filename.startswith("."):
            continue
        path = directory / filename
        try:
            with path.open(encoding="utf-8") as stream:
                rows = (json.loads(line) for line in stream)
                answers[model] = {
                    row["uid"]: row
                    for row in rows
                    if question_ids is None or str(row["uid"]) in question_ids
                }
        except FileNotFoundError:
            continue
    return answers


def run_phase(script, role, limit, vendor_args, question_ids=None):
    endpoint = Path(vendor_args[vendor_args.index("--endpoint-file") + 1]).resolve()
    script = Path(script).resolve()
    sys.path.insert(0, str(script.parent))
    from utils import completion

    load_config = completion.make_config
    settings = load_config(endpoint)[role]
    judging = script.name == "gen_judgment.py"
    phase_flag = "--setting-file" if judging else "--config-file"
    phase = load_config(vendor_args[vendor_args.index(phase_flag) + 1])
    data_dir = Path("data") / phase["bench_name"]
    models = phase["model_list"]
    selected = {data_dir / "model_answer": models}
    if judging:
        from utils.judge_utils import JUDGE_SETTINGS

        baselines = [item["baseline"] for item in JUDGE_SETTINGS.values()]
        selected[data_dir / "model_answer"] = dict.fromkeys(
            [*models, *baselines, *(phase.get("reference") or ())]
        )
        selected[data_dir / "model_judgment" / role] = models

    def load_phase_answers(directory):
        path = Path(directory)
        if path in selected:
            return load_selected_answers(path, selected[path], question_ids)
        return load_answers(directory)

    load_answers = completion.load_model_answers
    parallel = settings.get("parallel", 1)
    if type(parallel) is not int or parallel <= 0:
        raise ValueError(
            f"Arena-Hard parallelism for {role} must be a positive integer"
        )

    def bounded_config(path):
        config = load_config(path)
        if Path(path).resolve() == endpoint and not settings.get("local_engine"):
            config[role]["parallel"] = min(parallel, limit)
        return config

    with ExitStack() as cleanup:
        if question_ids is not None:
            load_questions = completion.load_questions

            def load_scoped_questions(path):
                return [
                    row
                    for row in load_questions(path)
                    if str(row["uid"]) in question_ids
                ]

            cleanup.enter_context(
                patch.object(completion, "load_questions", load_scoped_questions)
            )
            if not judging:
                cleanup.enter_context(
                    patch.object(completion, "reorg_answer_file", lambda _: None)
                )
        cleanup.enter_context(patch.object(completion, "make_config", bounded_config))
        cleanup.enter_context(
            patch.object(completion, "load_model_answers", load_phase_answers)
        )
        api_type = settings.get("api_type")
        if api_type in {"openai", "openai_thinking"}:
            import openai

            create = openai.OpenAI
            clients = {}
            lock = Lock()
            thinking_base_url = ContextVar("thinking_base_url", default=None)

            def pooled_client(*args, **options):
                if (base_url := thinking_base_url.get()) is not None:
                    options.setdefault("base_url", base_url)
                if args or options.keys() - {"base_url", "api_key"}:
                    return create(*args, **options)
                key = (options.get("base_url"), options.get("api_key"))
                with lock:
                    if key not in clients:
                        client = create(**options)
                        cleanup.callback(client.close)
                        clients[key] = client
                    return clients[key]

            cleanup.enter_context(patch.object(openai, "OpenAI", pooled_client))
            if api_type == "openai_thinking":
                adapters = completion.registered_api_completion
                complete = adapters[api_type]

                def route_thinking(**kwargs):
                    # The pinned adapter accepts a custom key but omits the URL
                    # and model override from the selected endpoint.
                    endpoint_settings = kwargs.get("api_dict") or {}
                    token = thinking_base_url.set(endpoint_settings.get("api_base"))
                    try:
                        if "model_name" in endpoint_settings:
                            kwargs["model"] = endpoint_settings["model_name"]
                        return complete(**kwargs)
                    finally:
                        thinking_base_url.reset(token)

                cleanup.enter_context(patch.dict(adapters, {api_type: route_thinking}))
        cleanup.enter_context(patch.object(sys, "argv", [str(script), *vendor_args]))
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    script, *arguments = sys.argv[1:]
    question_ids = None
    if arguments and arguments[0] == "--question-ids-json":
        question_ids = set(json.loads(arguments[1]))
        arguments = arguments[2:]
    if Path(script).name == "show_result.py":
        run_score(script, *arguments, question_ids=question_ids)
    else:
        role, limit, *vendor_args = arguments
        run_phase(script, role, int(limit), vendor_args, question_ids=question_ids)
