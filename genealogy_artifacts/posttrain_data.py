"""Local data adapters for fixed teacher targets and verifiable environments."""

import hashlib
import json
import random
import re
from array import array
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable

import pyarrow.parquet as pq

from .frozen import checked_dataset, frozen_rows, frozen_shards
from .math_scoring import final_box, grade_math, integer_grade
from .posttrain_recipe import SFT_KINDS, source_schedule, validate_reasoning_task
from .recipe import checksum, identity, read_json, require_approval
from .tokenization import IGNORE

ANSWER_FORMAT = "\nOn the final line, write Answer: followed by the answer."
FINAL = re.compile(r"(?im)^\s*(?:final\s+)?answer:\s*([^\n]+)")
MATH_ANSWER_LABEL = re.compile(r"(?i)\b(?:final[ \t]+)?answer[ \t]*:(?:\*\*)?\s*")
LATEX_ANSWER_LABEL = re.compile(r"\\text\{\s*((?:final\s+)?answer)\s*:\s*\}", re.I)
LATEX_UNITS = re.compile(r"\\text\{([A-Za-z -]+)\}")
NUMERIC_VALUE = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
NUMERIC_ANSWER = re.compile(
    rf"({NUMERIC_VALUE})(?:[ \t]+(?:cents?|dollars?|seconds?|minutes?|hours?|days?|"
    r"weeks?|months?|years?|gallons?|lit(?:er|re)s?|meters?|feet|inches?|"
    r"miles?|pounds?|kilograms?))?\.?",
    re.IGNORECASE,
)
MATH_DELIMITERS = re.compile(r"^(?:\\[\[(]|\\?\$)+\s*|\s*(?:\\[\])]|\\?\$)+$")


@dataclass
class Example:
    key: str
    tokens: array
    labels: array


@dataclass
class Task:
    key: str
    messages: list
    score: Callable | None = None
    agent: dict | None = None


def chat_ids(tokenizer, messages, *, generate=False, template_date=None):
    options = (
        {"strftime_now": date.fromisoformat(template_date).strftime}
        if template_date is not None
        else {}
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generate,
        return_dict=False,
        **options,
    )


def encode_sft(tokenizer, row, *, template_date=None):
    messages = row.get("messages")
    if messages is None:
        messages = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]},
        ]
    render = partial(chat_ids, tokenizer, template_date=template_date)
    ids = render(messages)
    labels = [IGNORE] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = render(messages[:i], generate=True)
        through = render(messages[: i + 1])
        if i < len(messages) - 1 and ids[: len(through)] != through:
            # GPT-OSS renders historical assistant turns in generation mode.
            suffix = tokenizer.encode("<|start|>assistant", add_special_tokens=False)
            historical = render(messages[: i + 1], generate=True)
            if suffix and historical[-len(suffix) :] == suffix:
                through = historical[: -len(suffix)]
        if (
            not prefix
            or ids[: len(through)] != through
            or through[: len(prefix)] != prefix
        ):
            raise ValueError(
                f"Cannot isolate assistant span for SFT row {row.get('id', i)}"
            )
        labels[len(prefix) : len(through)] = through[len(prefix) :]
    if all(label == IGNORE for label in labels[1:]):
        raise ValueError("SFT examples must supervise at least one next token")
    return ids, labels


def raw_rows(path):
    path = Path(path)
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON array in {path}")
        yield from rows
    elif path.suffix == ".jsonl":
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    else:
        raise ValueError(f"Unsupported dataset file {path}")


def source_count(source):
    if source["kind"] == "reasoning_gym":
        return source["size"]
    path = Path(source["path"])
    if source["kind"] == "frozen":
        report = read_json(path / "dataset.json")
        return sum(
            pq.ParquetFile(shard).metadata.num_rows
            for shard, _ in frozen_shards(path, report)
        )
    if path.suffix == ".parquet":
        return pq.ParquetFile(path).metadata.num_rows
    if path.suffix == ".jsonl":
        with path.open() as handle:
            return sum(bool(line.strip()) for line in handle)
    return sum(1 for _ in raw_rows(path))


def check_source_count(name, source, observed):
    expected = source["num_samples"]
    if expected != observed:
        raise ValueError(
            f"Dataset {name!r} num_samples mismatch: expected {expected}, "
            f"observed {observed}"
        )


def validate_source_counts(datasets):
    for name, source in datasets.items():
        if "num_samples" in source:
            check_source_count(name, source, source_count(source))


def frozen_examples(source, model_path):
    path = Path(source["path"])
    report = checked_dataset(path)
    require_approval(report["recipe_sha256"], source["approved_recipe_sha256"])
    if report["split"] == "evaluation":
        raise ValueError("Frozen evaluation data cannot be used for SFT")
    for name, digest in report["tokenizer"].items():
        candidate = Path(model_path) / name
        if not candidate.is_file() or checksum(candidate) != digest:
            raise ValueError(f"Frozen SFT tokenizer differs at {name}")
    return frozen_rows(path, report, ["request_id", "input_ids", "labels"])


def final_answer(text):
    matches = FINAL.findall(text)
    return (final_box(text) or (matches[-1] if matches else text.strip())).strip()


def math_reward(text, answer, key):
    labelled_text = LATEX_ANSWER_LABEL.sub(r"\1:", text)
    labels = list(MATH_ANSWER_LABEL.finditer(labelled_text))
    if labels:
        field = labelled_text[labels[-1].end() :].split("\n", 1)[0]
        guess = final_box(field) or field
    else:
        guess = final_answer(text)
    guess = guess.strip().strip("*").strip()
    direct = integer_grade(guess, answer)
    if direct is not None:
        return float(direct)
    if re.fullmatch(NUMERIC_VALUE, answer):
        field = LATEX_UNITS.sub(r" \1", MATH_DELIMITERS.sub("", guess)).strip()
        if numeric := NUMERIC_ANSWER.fullmatch(field):
            value = Decimal(numeric[1].replace(",", ""))
            return float(value == Decimal(answer.replace(",", "")))
    if not guess or (integer_grade(answer, answer) is True and guess.isalpha()):
        return 0.0
    success, _ = grade_math(guess, answer, key)
    return float(success)


def math_task(row, key):
    prompt = row.get("prompt", row.get("problem"))
    if isinstance(prompt, list):
        prompt = prompt[-1]["content"]
    answer = row.get("answer", row.get("solution"))
    if answer is None:
        answer = row["reward_model"]["ground_truth"]
    prompt += ANSWER_FORMAT
    answer = str(answer).strip()
    return Task(
        key,
        [{"role": "user", "content": prompt}],
        lambda text: math_reward(text, answer, key),
    )


@lru_cache(maxsize=1)
def nemotron_checkers():
    from verifiable_instructions import instructions, instructions_util
    from verifiable_instructions.instructions_registry import INSTRUCTION_DICT

    def words(text):
        return [
            token
            for token in instructions_util.nltk.word_tokenize(text)
            if any(char.isalnum() for char in token)
        ]

    class CountUnique(instructions.CountUniqueChecker):
        def check_following(self, text):
            tokens = words(text)
            return len(tokens) == len(set(tokens))

    class CountComposition(instructions.CountingCompositionChecker):
        def check_following(self, text):
            parts = re.split(r"(?m)^[ 	]*\*[ 	]+\*[ 	]+\*[ 	]*\r?$", text)
            if parts and not parts[0].strip():
                parts.pop(0)
            if parts and not parts[-1].strip():
                parts.pop()
            args = self.get_instruction_args()
            return len(parts) == 3 and all(
                len(sentences) == args["n_sent"]
                and all(
                    len(words(sentence)) == args["n_words"] for sentence in sentences
                )
                for sentences in map(instructions_util.split_into_sentences, parts)
            )

    # NeMo Gym applies these corrections to the same pinned upstream registry.
    return {
        **INSTRUCTION_DICT,
        "count:count_unique": CountUnique,
        "count:counting_composition": CountComposition,
    }


def instruction_task(row, key, *, nemotron=False):
    if nemotron:
        registry = nemotron_checkers()
    else:
        from ifbench.instructions_registry import INSTRUCTION_DICT

        registry = INSTRUCTION_DICT

    meta = row.get("verifier_metadata") or row
    prompt = meta["prompt"]
    messages = row.get("responses_create_params", {}).get("input") or [
        {"role": "user", "content": prompt}
    ]
    if not meta["instruction_id_list"]:
        raise ValueError(f"Missing verifiable instructions for {key}")
    checks = []
    for name, kwargs in zip(meta["instruction_id_list"], meta["kwargs"], strict=True):
        instruction = registry[name](name)
        options = {k: v for k, v in (kwargs or {}).items() if v is not None}
        if nemotron and name == "count:count_increment_word":
            for option in ("keyword1", "keyword2"):
                value = options.get(option)
                if isinstance(value, list) and len(value) == 1:
                    options[option] = value[0]
        instruction.build_description(**options)
        if "prompt" in (instruction.get_instruction_args() or {}):
            instruction.build_description(prompt=prompt)
        checks.append(instruction.check_following)

    def score(text):
        results = [bool(check(text)) for check in checks]
        if meta.get("grading_mode") == "fraction":
            return sum(results) / len(results)
        return float(all(results))

    return Task(key, messages, score)


class ReasoningTasks:
    def __init__(self, source):
        validate_reasoning_task(source["task"])
        from reasoning_gym import create_dataset

        self.dataset = create_dataset(
            source["task"],
            size=source["size"],
            seed=source["seed"],
            **source.get("arguments", {}),
        )
        self.source = source

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.dataset[index]
        prompt = row["question"] + ANSWER_FORMAT
        key = f"{self.source['task']}:{self.source['seed'] + index}"

        def score(text):
            answer = final_answer(text)
            # The upstream Countdown verifier parses an expression. Permit only
            # the task's arithmetic syntax and supplied integer operands.
            if self.source["task"] == "countdown" and (
                not re.fullmatch(r"[0-9()+*/\s-]+", answer)
                or "**" in answer
                or "//" in answer
                or Counter(re.findall(r"[0-9]+", answer))
                != Counter(map(str, row["metadata"]["numbers"]))
            ):
                return 0.0
            return float(self.dataset.score_answer(answer, row) == 1)

        return Task(key, [{"role": "user", "content": prompt}], score)


def source_identity(source):
    if source["kind"] == "frozen":
        path = Path(source["path"]) / "dataset.json"
    elif "path" in source:
        path = Path(source["path"])
    else:
        return identity(source)
    return checksum(path)


def load_source(source, tokenizer, model_path, *, template_date=None):
    kind = source["kind"]
    if kind == "reasoning_gym":
        return ReasoningTasks(source)
    rows = (
        frozen_examples(source, model_path)
        if kind == "frozen"
        else raw_rows(source["path"])
    )

    def convert(row, key):
        if kind in SFT_KINDS:
            ids, labels = (
                (row["input_ids"], row["labels"])
                if kind == "frozen"
                else encode_sft(tokenizer, row, template_date=template_date)
            )
            if (
                len(ids) != len(labels)
                or not ids
                or labels[0] != IGNORE
                or any(type(i) is not int or i < 0 or i >= len(tokenizer) for i in ids)
                or any(y != IGNORE and y != x for x, y in zip(ids, labels, strict=True))
                or all(y == IGNORE for y in labels)
            ):
                raise ValueError(f"Invalid SFT labels in {key}")
            return Example(key, array("i", ids), array("i", labels))
        if kind == "dapo_math":
            return math_task(row, key)
        if kind in {"nemotron_if", "ifbench"}:
            return instruction_task(row, key, nemotron=kind == "nemotron_if")
        return Task(
            str(row["task_id"]),
            [],
            agent={
                "url": source["url"],
                "timeout": source.get("timeout", 30),
                "max_turns": source.get("max_turns", 8),
                "max_observation_tokens": source.get("max_observation_tokens", 512),
            },
        )

    result = [
        convert(row, str(row.get("request_id", row.get("id", index))))
        for index, row in enumerate(rows)
    ]
    if not result or len({row.key for row in result}) != len(result):
        raise ValueError(f"Empty dataset or duplicate IDs in {source['path']}")
    return result


def shuffled_indices(length, seed):
    indices = list(range(length))
    rng = random.Random(seed)
    while True:
        rng.shuffle(indices)
        yield from indices


def stage_batches(stage, datasets, seed, start=0, *, schedule=None):
    width = stage["batch_size"]
    if schedule is None:
        schedule = source_schedule(stage["mix"], stage["steps"] * width, seed)
    streams = {
        name: shuffled_indices(
            len(datasets[name]), hashlib.sha256(f"{seed}:{name}".encode()).digest()
        )
        for name in stage["mix"]
    }
    for name in schedule[: start * width]:
        next(streams[name])
    for offset in range(start * width, len(schedule), width):
        yield [
            (name, datasets[name][next(streams[name])])
            for name in schedule[offset : offset + width]
        ]
