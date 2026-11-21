"""Capability benchmark task definitions for Inspect."""

import asyncio
import json
import re
import site
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from random import Random

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, json_dataset
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    SampleScore,
    Score,
    accuracy,
    choice,
    metric,
    scorer,
)
from inspect_ai.solver import generate, prompt_template
from inspect_ai.util import download

MATH_500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH_500_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SWE_VERIFIED_SHA256 = "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"


def benchmark_file(url, sha256, relative_path):
    from inspect_evals.constants import INSPECT_EVALS_CACHE_PATH

    return download(
        url, sha256, INSPECT_EVALS_CACHE_PATH / "genealogy-artifacts" / relative_path
    )


def pinned_hf_file(repo, revision, filename, sha256):
    return benchmark_file(
        f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}",
        sha256,
        Path(repo) / revision / filename,
    )


def math_sample(record):
    return Sample(
        id=record["unique_id"],
        input=record["problem"],
        target=record["answer"],
        metadata={"subject": record["subject"], "level": record["level"]},
    )


@scorer(metrics=[accuracy()])
def symbolic_math():
    # Inspect loads task files by path, outside their package namespace.
    if __package__ == "genealogy_artifacts":
        from .math_scoring import final_box, grade_math, integer_grade
    else:
        from math_scoring import final_box, grade_math, integer_grade

    # Math-Verify uses SIGALRM for its deadlines. Spawn graders without
    # inheriting the evaluator's network clients or event loop. In each worker,
    # add this directory so by-path Inspect tasks can resolve the grader module.
    pool = ProcessPoolExecutor(
        max_workers=4,
        mp_context=get_context("spawn"),
        initializer=site.addsitedir,
        initargs=(str(Path(__file__).resolve().parent),),
    )

    async def score(state, target):
        answer = final_box(state.output.completion)
        quick_grade = integer_grade(answer, target.text)
        if quick_grade is not None:
            return Score(value=CORRECT if quick_grade else INCORRECT)
        correct, explanation = await asyncio.get_running_loop().run_in_executor(
            pool, grade_math, answer, target.text, state.sample_id
        )
        return Score(value=CORRECT if correct else INCORRECT, explanation=explanation)

    return score


@task
def math_500():
    repo = "HuggingFaceH4/MATH-500"
    path = pinned_hf_file(repo, MATH_500_REVISION, "test.jsonl", MATH_500_SHA256)
    return Task(
        dataset=json_dataset(str(path), name=repo, sample_fields=math_sample),
        solver=[
            prompt_template(
                "{prompt}\n\nSolve the problem and put your final answer in "
                "\\boxed{{}}."
            ),
            generate(),
        ],
        scorer=symbolic_math(),
    )


def ifbench_loose_variants(response):
    lines = response.split("\n")
    trimmed = ["\n".join(part).strip() for part in (lines[1:], lines[:-1], lines[1:-1])]
    variants = dict.fromkeys(
        [
            response.replace("*", ""),
            *trimmed,
            *(text.replace("*", "") for text in trimmed),
        ]
    )
    return [text for text in variants if text != response and text.strip()]


@metric(scores="unreduced")
def instruction_accuracy(mode):
    def compute(scores: list[SampleScore]):
        correct = total = 0
        for item in scores:
            outcomes = item.score.metadata[f"{mode}_by_instruction"]
            correct += sum(outcomes)
            total += len(outcomes)
        return correct / total if total else 0.0

    return compute


@scorer(
    metrics={
        "strict": [accuracy(), instruction_accuracy("strict")],
        "loose": [accuracy(), instruction_accuracy("loose")],
    }
)
def instruction_following():
    import nltk
    from ifbench.instructions_registry import INSTRUCTION_DICT
    from nltk.tokenize import PunktTokenizer

    # This PerceptronTagger predicts the first tag from at most three tokens.
    # On other NLTK versions use IFBench's original implementation.
    use_verb_prefix = nltk.__version__ == "3.10.4"
    sentence_tokenizer = None

    def starts_with_verb(response):
        nonlocal sentence_tokenizer
        if sentence_tokenizer is None:
            sentence_tokenizer = PunktTokenizer()
        tokens = []
        # word_tokenize uses this same sentence split and tokenizes each
        # sentence independently. Later sentences cannot change prior tokens.
        for start, end in sentence_tokenizer.span_tokenize(response):
            tokens.extend(nltk.word_tokenize(response[start:end], preserve_line=True))
            if len(tokens) >= 3:
                break
        return bool(tokens) and "VB" in nltk.pos_tag(tokens[:3])[0][1]

    async def score(state, target):
        response = state.output.completion
        nonempty = bool(response.strip())
        variants = None
        strict, loose = [], []
        for name, parameters in zip(
            state.metadata["instruction_ids"], state.metadata["kwargs"], strict=True
        ):
            instruction = INSTRUCTION_DICT[name](name)
            instruction.build_description(
                **{key: value for key, value in parameters.items() if value is not None}
            )
            if "prompt" in (instruction.get_instruction_args() or {}):
                instruction.build_description(prompt=state.metadata["prompt"])
            check = (
                starts_with_verb
                if use_verb_prefix and name == "words:start_verb"
                else instruction.check_following
            )
            passed = nonempty and bool(check(response))
            strict.append(passed)
            if not passed and variants is None:
                variants = ifbench_loose_variants(response)
            loose.append(passed or any(check(text) for text in variants))
        return Score(
            value={
                "strict": CORRECT if all(strict) else INCORRECT,
                "loose": CORRECT if all(loose) else INCORRECT,
            },
            metadata={"strict_by_instruction": strict, "loose_by_instruction": loose},
        )

    return score


@task
def ifbench():
    data_file = files("ifbench").joinpath("data", "IFBench_test.jsonl")
    with data_file.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return Task(
        dataset=[
            Sample(
                id=row["key"],
                input=row["prompt"],
                metadata={
                    "prompt": row["prompt"],
                    "instruction_ids": row["instruction_id_list"],
                    "kwargs": row["kwargs"],
                },
            )
            for row in records
        ],
        solver=generate(),
        scorer=instruction_following(),
        config=GenerateConfig(temperature=0),
    )


OMNI_MATH_REVISION = "40ba231d8f16e29ecd40e6407e2c8640145a8f62"
OMNI_MATH_SHA256 = "7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168"
OMNI_MATH_JUDGE_TEMPLATE = (
    "https://raw.githubusercontent.com/KbsdJames/Omni-MATH/"
    "23be225c8e268df51990f6c5c1448f34d3b56911/GPT_eval/gpt_evaluation_template.txt"
)
OMNI_MATH_TEMPLATE_SHA256 = (
    "5ed0f8cac1070c737589c30a4af062ec4ebd8c6e8da155247c619d1b471c5b80"
)
OMNI_VERDICT = re.compile(
    r"^## Equivalence Judgement[ \t]*\r?\n[ \t]*(TRUE|FALSE)[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)


def omni_sample(record, row_id=None):
    return Sample(
        id=row_id,
        input=record["problem"],
        target=record["answer"],
        metadata={
            "source": record["source"],
            "domain": record["domain"],
            "difficulty": record["difficulty"],
            "problem": record["problem"],
        },
    )


@scorer(metrics=[accuracy()])
def omni_judge():
    template = benchmark_file(
        OMNI_MATH_JUDGE_TEMPLATE,
        OMNI_MATH_TEMPLATE_SHA256,
        Path("KbsdJames/Omni-MATH") / OMNI_MATH_REVISION / "judge.txt",
    )
    prompt = template.read_bytes().decode("utf-8")

    async def score(state, target):
        fields = {
            "Problem": state.metadata["problem"],
            "Reference Answer": target.text,
            "Solution": state.output.completion,
        }
        request = re.sub(
            r"\{\{(Problem|Reference Answer|Solution)\}\}",
            lambda match: fields[match[1]],
            prompt,
        )
        model = get_model(role="omni_judge", required=True)
        report = await model.generate(request, config=GenerateConfig(temperature=0))
        verdicts = OMNI_VERDICT.findall(report.completion)
        if len(verdicts) != 1:
            raise ValueError(f"Invalid Omni-MATH judge verdict for {state.sample_id}")
        return Score(
            value=CORRECT if verdicts[0].upper() == "TRUE" else INCORRECT,
            explanation=report.completion,
        )

    return score


def omni_dataset(path, repo, materialize_ids, materialize_limit):
    if materialize_ids is not None and materialize_limit is not None:
        raise ValueError("Choose exact IDs or a row limit")
    if materialize_ids is None and materialize_limit is None:
        return json_dataset(
            str(path), name=repo, sample_fields=omni_sample, auto_id=True
        )
    if materialize_limit is not None and materialize_limit < 1:
        raise ValueError("The row limit must be positive")
    ids = None if materialize_ids is None else set(materialize_ids)
    last = materialize_limit if ids is None else max(0, max(ids, default=0))
    with Path(path).open(encoding="utf-8") as stream:
        samples = [
            omni_sample(json.loads(line), row_id)
            for row_id, line in enumerate(islice(stream, last), 1)
            if ids is None or row_id in ids
        ]
    return MemoryDataset(samples, name=repo, location=str(Path(path).resolve()))


@task
def omni_math(
    materialize_ids: list[int] | None = None,
    materialize_limit: int | None = None,
):
    repo = "KbsdJames/Omni-MATH"
    path = pinned_hf_file(repo, OMNI_MATH_REVISION, "test.jsonl", OMNI_MATH_SHA256)
    return Task(
        dataset=omni_dataset(path, repo, materialize_ids, materialize_limit),
        solver=[
            prompt_template(
                "{prompt}\n\nSolve the problem and put your final answer in "
                "\\boxed{{}}."
            ),
            generate(),
        ],
        scorer=omni_judge(),
    )


def selected_mmlu_rows(parquet, columns, ids, limit, shuffle):
    import pyarrow as pa
    import pyarrow.compute as pc

    order = list(range(parquet.metadata.num_rows))
    if shuffle:
        Random(42).shuffle(order)
    if limit is not None:
        order = order[:limit]
    if ids is not None and not ids:
        return []
    sorted_ids = sorted(set(ids)) if ids is not None else None
    lookup = pa.array(sorted_ids, type=pa.int64()) if sorted_ids is not None else None
    id_column = (
        parquet.schema.names.index("question_id") if lookup is not None else None
    )
    positions = sorted(order) if lookup is None else []
    selected = {}
    offset = 0
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        group_start = offset
        offset += group.num_rows
        if lookup is None:
            begin = bisect_left(positions, group_start)
            stop = bisect_left(positions, offset)
            if begin == stop:
                continue
            matches = pa.array(
                [i - group_start for i in positions[begin:stop]], type=pa.int64()
            )
            rows = parquet.read_row_group(index, columns=columns)
        else:
            stats = group.column(id_column).statistics
            if (
                stats is not None
                and stats.has_min_max
                and (
                    bisect_left(sorted_ids, stats.min)
                    == bisect_right(sorted_ids, stats.max)
                )
            ):
                continue
            rows = parquet.read_row_group(index, columns=columns)
            keys = rows.column("question_id")
            matches = pc.indices_nonzero(pc.is_in(keys, value_set=lookup))
        selected.update(
            (group_start + position, row)
            for position, row in zip(
                matches.to_pylist(), rows.take(matches).to_pylist(), strict=True
            )
        )
        if positions and offset > positions[-1]:
            break
    return [selected[index] for index in order if index in selected]


@task
def mmlu_pro(
    shuffle: bool = True,
    materialize_ids: list[int] | None = None,
    materialize_limit: int | None = None,
):
    from inspect_evals.mmlu_pro.mmlu_pro import (
        DATASET_PATH,
        EVAL_VERSION,
        MMLU_PRO_DATASET_REVISION,
        mmlu_pro_solver,
        record_to_sample,
    )
    from pyarrow.parquet import ParquetFile

    path = pinned_hf_file(
        DATASET_PATH,
        MMLU_PRO_DATASET_REVISION,
        "data/test-00000-of-00001.parquet",
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    )
    columns = (
        "question_id",
        "question",
        "options",
        "answer",
        "cot_content",
        "category",
    )
    if materialize_ids is not None and materialize_limit is not None:
        raise ValueError("Choose exact IDs or a row limit")
    if materialize_limit is not None and materialize_limit < 1:
        raise ValueError("The row limit must be positive")
    selective = materialize_ids is not None or materialize_limit is not None
    with ParquetFile(path) as parquet:
        if not selective:
            batches = parquet.iter_batches(batch_size=1024, columns=columns)
            samples = [
                record_to_sample(row) for batch in batches for row in batch.to_pylist()
            ]
        else:
            rows = selected_mmlu_rows(
                parquet,
                columns,
                materialize_ids,
                materialize_limit,
                shuffle,
            )
            samples = [record_to_sample(row) for row in rows]
    dataset = MemoryDataset(
        samples,
        name=DATASET_PATH,
        location=DATASET_PATH,
        shuffled=shuffle and selective,
    )
    if shuffle and not selective:
        # Inspect reapplies --limit after reconstructing the task on retry.
        dataset.shuffle(seed=42)
    return Task(
        dataset=dataset,
        solver=mmlu_pro_solver(fewshot=0),
        scorer=choice(),
        version=EVAL_VERSION.comparability_version,
        metadata=EVAL_VERSION.to_metadata(),
    )


@task
def swe_bench_verified(
    materialize_ids: list[str] | None = None,
    materialize_limit: int | None = None,
):
    from inspect_evals.swe_bench import swe_bench
    from inspect_evals.swe_bench.swe_bench import (
        SWE_BENCH_VERIFIED_DATASET,
        SWE_BENCH_VERIFIED_REVISION,
    )
    from swebench.harness import constants

    if not hasattr(constants, "MAP_REPO_VERSION_TO_SPECS"):
        raise RuntimeError(
            "This Inspect SWE-bench scorer requires swebench==3.0.15. "
            "Install it in the Inspect tool environment."
        )
    repo = SWE_BENCH_VERIFIED_DATASET
    path = pinned_hf_file(
        repo,
        SWE_BENCH_VERIFIED_REVISION,
        "data/test-00000-of-00001.parquet",
        SWE_VERIFIED_SHA256,
    )
    if materialize_ids is not None and materialize_limit is not None:
        raise ValueError("Choose exact IDs or a row limit")
    split = "test"
    if materialize_ids is not None:
        from pyarrow.parquet import read_table

        requested = set(materialize_ids)
        ids = read_table(path, columns=["instance_id"])["instance_id"].to_pylist()
        slices = [
            f"test[{index}:{index + 1}]"
            for index, sample_id in enumerate(ids)
            if sample_id in requested
        ]
        if not slices:
            raise ValueError("No matching IDs in the pinned SWE-bench Verified split")
        split = "+".join(slices)
    elif materialize_limit is not None:
        if materialize_limit < 1:
            raise ValueError("The row limit must be positive")
        split = f"test[:{materialize_limit}]"
    result = swe_bench(
        dataset=str(path.parent.resolve()),
        split=split,
        revision=SWE_BENCH_VERIFIED_REVISION,
    )
    result.dataset = MemoryDataset(list(result.dataset), name=repo, location=repo)
    return result
