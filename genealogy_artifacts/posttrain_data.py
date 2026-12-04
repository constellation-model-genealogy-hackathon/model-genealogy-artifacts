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

from .frozen import AGENTIC_APPROVAL_PREFIX, checked_dataset, frozen_rows, frozen_shards
from .math_scoring import final_box, grade_math, integer_grade
from .posttrain_recipe import (
    SFT_KINDS,
    source_schedule,
    stage_draws,
    validate_reasoning_task,
)
from .recipe import checksum, identity, read_json, require_approval
from .tokenization import IGNORE, conversation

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


def chat_ids(
    tokenizer, messages, *, generate=False, template_date=None, enable_thinking=None
):
    options = (
        {"strftime_now": date.fromisoformat(template_date).strftime}
        if template_date is not None
        else {}
    )
    if enable_thinking is not None:
        options["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generate,
        return_dict=False,
        **options,
    )


def encode_sft(
    tokenizer,
    row,
    *,
    template_date=None,
    enable_thinking=None,
    final_turn_only=False,
):
    messages = row.get("messages")
    if messages is None:
        messages = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]},
        ]
    render = partial(
        chat_ids,
        tokenizer,
        template_date=template_date,
        enable_thinking=enable_thinking,
    )
    ids = render(messages)
    labels = [IGNORE] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or (
            final_turn_only and i != len(messages) - 1
        ):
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


def json_array_rows(path):
    """Decode one JSON object at a time from an array of dataset rows."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        buffer = ""

        def read_next():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer:
                buffer = stream.read(65536)
                if not buffer:
                    return ""
                buffer = buffer.lstrip()
            return buffer[0]

        if read_next() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        buffer = buffer[1:]
        if read_next() != "]":
            while True:
                if read_next() != "{":
                    raise ValueError(f"Expected a JSON object in {path}")
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer)
                    except json.JSONDecodeError:
                        chunk = stream.read(65536)
                        if not chunk:
                            raise
                        buffer += chunk
                    else:
                        break
                yield row
                buffer = buffer[end:]
                separator = read_next()
                if separator == "]":
                    break
                if separator != ",":
                    raise ValueError(f"Invalid JSON array separator in {path}")
                buffer = buffer[1:]
        buffer = buffer[1:]
        if read_next():
            raise ValueError(f"Unexpected content after JSON array in {path}")


def raw_rows(path):
    path = Path(path)
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        yield from json_array_rows(path)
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
    if source["kind"] in {"frozen", "frozen_text"}:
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
        if source["kind"] == "envscaler" and "manifest_sha256" in source:
            source_identity(source)
        if "num_samples" in source:
            check_source_count(name, source, source_count(source))


def frozen_manifest(source, *, evaluation=False):
    path = Path(source["path"])
    if (
        "manifest_sha256" in source
        and checksum(path / "dataset.json") != source["manifest_sha256"]
    ):
        raise ValueError(f"Frozen dataset manifest checksum mismatch: {path}")
    report = checked_dataset(path)
    approval = source["approved_recipe_sha256"]
    require_approval(report["recipe_sha256"], approval)
    if approval.startswith(AGENTIC_APPROVAL_PREFIX):
        if source["kind"] != "frozen":
            raise ValueError("Agentic projection requires kind: frozen")
        view = report.get("view_contract")
        if (
            not isinstance(view, dict)
            or AGENTIC_APPROVAL_PREFIX
            + identity({"view": view, "shards": report["shards"]})
            != approval
            or view["tokenizer"]["files"] != report["tokenizer"]
            or view["split"] != report["split"]
        ):
            raise ValueError("Frozen agentic view differs from its approved projection")
    elif "view_contract" in report:
        raise ValueError("Agentic dataset requires an agentic projection approval")
    if report["split"] == "evaluation" and not evaluation:
        raise ValueError("Frozen evaluation data cannot be used for SFT")
    return report


def frozen_examples(source, tokenizer_path, *, evaluation=False):
    path = Path(source["path"])
    report = frozen_manifest(source, evaluation=evaluation)
    columns = ["request_id", "prompt_id", "family_id", "prompt", "generation_json"]
    if source["kind"] == "frozen_text":
        columns.extend(("final_answer", "visible_reasoning"))
    else:
        for name, digest in report["tokenizer"].items():
            candidate = Path(tokenizer_path) / name
            if (
                Path(name).name != name
                or not candidate.is_file()
                or checksum(candidate) != digest
            ):
                raise ValueError(f"Frozen SFT tokenizer differs at {name}")
        columns.extend(("input_ids", "labels"))
    return frozen_rows(path, report, columns)


def frozen_prefix(row):
    generation = json.loads(row.get("generation_json") or "{}")
    return generation.get("conversation_prefix") or [
        {"role": "user", "content": row["prompt"]}
    ]


def sft_membership(row):
    for name in ("request_id", "family_id", "prompt_id"):
        if row.get(name) is not None:
            yield identity([name, row[name]])
    if row.get("messages") is not None:
        messages = []
        for message in row["messages"]:
            if message["role"] == "assistant":
                yield identity(["prompt", messages])
            messages.append([message["role"], message.get("content")])
    elif "prompt" in row:
        prefix = [[msg["role"], msg.get("content")] for msg in frozen_prefix(row)]
        yield identity(["prompt", prefix])


def iter_sft(
    source,
    tokenizer,
    tokenizer_path,
    *,
    template_date=None,
    evaluation=False,
    vocab=None,
    check_membership=None,
):
    kind = source["kind"]
    rows = (
        frozen_examples(source, tokenizer_path, evaluation=evaluation)
        if kind in {"frozen", "frozen_text"}
        else raw_rows(source["path"])
    )
    template = (
        tokenizer.get_chat_template() if kind in {"frozen_text", "sft_jsonl"} else ""
    )
    gemma_thinking = "<|channel>thought" in template and "reasoning_content" in template
    tokenizer_size = len(tokenizer)
    input_width = min(tokenizer_size, vocab["input"]) if vocab else tokenizer_size
    output_width = vocab["output"] if vocab else tokenizer_size
    for index, row in enumerate(rows):
        key = str(row.get("request_id", row.get("id", index)))
        if check_membership:
            check_membership(key, sft_membership(row))
        if kind == "frozen":
            ids, labels = row["input_ids"], row["labels"]
        else:
            if kind == "frozen_text":
                final = row["final_answer"]
                reasoning = (
                    row["visible_reasoning"]
                    if source.get("visible_reasoning", True)
                    else None
                )
                prefix = frozen_prefix(row)
                messages = [*prefix, conversation("", final, None)[-1]]
                if reasoning:
                    if "<|channel|>" in template:
                        messages[-1]["thinking"] = reasoning
                    elif "thoughts" in template:
                        messages = [
                            {
                                **msg,
                                "content": {
                                    "blocks": [
                                        {"type": "response", "text": msg["content"]}
                                    ]
                                },
                            }
                            if msg["role"] == "assistant"
                            else msg
                            for msg in prefix
                        ]
                        messages.append(conversation("", final, reasoning)[-1])
                    elif gemma_thinking:
                        messages[-1]["reasoning"] = reasoning
                    else:
                        messages[-1]["content"] = f"{reasoning}\n\n{final}"
                row = {"id": key, "messages": messages}
            # Gemma's generation prefix closes an empty thought in non-thinking mode.
            ids, labels = encode_sft(
                tokenizer,
                row,
                template_date=template_date,
                enable_thinking=True if gemma_thinking else None,
                final_turn_only=kind == "frozen_text",
            )
        if (
            len(ids) != len(labels)
            or not ids
            or labels[0] != IGNORE
            or all(y == IGNORE for y in labels)
        ):
            raise ValueError(f"Invalid SFT labels in {source['path']}, row {key!r}")
        for token, label in zip(ids, labels, strict=True):
            if type(token) is not int or not 0 <= token < input_width:
                raise ValueError(
                    f"SFT input token {token!r} outside the input vocabulary "
                    f"in {source['path']}, row {key!r}"
                )
            if type(label) is not int or (label != IGNORE and label != token):
                raise ValueError(f"Invalid SFT label in {source['path']}, row {key!r}")
            if label >= output_width:
                raise ValueError(
                    f"SFT label {label} outside the output vocabulary "
                    f"in {source['path']}, row {key!r}"
                )
        yield Example(key, array("i", ids), array("i", labels))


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
    if source["kind"] in {"frozen", "frozen_text"}:
        path = Path(source["path"]) / "dataset.json"
    elif "path" in source:
        path = Path(source["path"])
    else:
        return identity(source)
    digest = checksum(path)
    if "manifest_sha256" in source and digest != source["manifest_sha256"]:
        raise ValueError(f"Dataset manifest checksum mismatch: {path}")
    return digest


def load_source(
    source,
    tokenizer,
    model_path,
    *,
    template_date=None,
    evaluation=False,
    vocab=None,
    check_membership=None,
):
    kind = source["kind"]
    if kind == "reasoning_gym":
        return ReasoningTasks(source)
    if kind in SFT_KINDS:
        result = list(
            iter_sft(
                source,
                tokenizer,
                model_path,
                template_date=template_date,
                evaluation=evaluation,
                vocab=vocab,
                check_membership=check_membership,
            )
        )
        if not result or len({row.key for row in result}) != len(result):
            raise ValueError(f"Empty dataset or duplicate IDs in {source['path']}")
        return result
    rows = raw_rows(source["path"])

    def convert(row, key):
        if kind == "dapo_math":
            return math_task(row, key)
        if kind in {"nemotron_if", "ifbench"}:
            return instruction_task(row, key, nemotron=kind == "nemotron_if")
        return Task(
            str(row["task_id"]),
            [],
            agent={
                "url": source["url"],
                **(
                    {"replica_urls": source["replica_urls"]}
                    if source.get("replica_urls")
                    else {}
                ),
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


def source_indices(length, seed, name):
    return shuffled_indices(length, hashlib.sha256(f"{seed}:{name}".encode()).digest())


def last_targets(row, keep):
    """Keep the final supervised positions and preserve all input tokens."""
    labels = array("i", row.labels)
    remove = sum(label != IGNORE for label in labels) - keep
    if remove < 0:
        raise ValueError("Final draw exceeds supervised positions")
    for i, label in enumerate(labels):
        if not remove:
            break
        if label != IGNORE:
            labels[i] = IGNORE
            remove -= 1
    return Example(row.key, row.tokens, labels)


def stage_batches(stage, datasets, seed, start=0, *, schedule=None):
    if schedule is None:
        schedule = source_schedule(stage["mix"], stage_draws(stage), seed)
    streams = {
        name: source_indices(len(datasets[name]), seed, name) for name in stage["mix"]
    }
    limits = stage.get("final_draw_targets", {})
    last = {}
    if limits:
        for i, name in enumerate(schedule):
            if name in limits:
                last[name] = i
    offset = stage_draws(stage, start)
    for name in schedule[:offset]:
        next(streams[name])
    for step in range(start, stage["steps"]):
        width = (
            stage["batch_sizes"][step]
            if "batch_sizes" in stage
            else stage["batch_size"]
        )
        batch = []
        for i, name in enumerate(schedule[offset : offset + width], offset):
            row = datasets[name][next(streams[name])]
            if last.get(name) == i:
                row = last_targets(row, limits[name])
            batch.append((name, row))
        yield batch
        offset += width
