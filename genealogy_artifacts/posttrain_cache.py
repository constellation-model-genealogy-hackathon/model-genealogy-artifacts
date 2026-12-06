"""Prepare and open memory-mapped supervision for staged post-training."""

import json
import sqlite3
from array import array
from collections import Counter
from contextlib import closing
from datetime import UTC, date, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
from transformers import AutoConfig, AutoTokenizer

from .posttrain_data import (
    Example,
    frozen_manifest,
    iter_sft,
    load_source,
    source_identity,
)
from .posttrain_recipe import SFT_KINDS
from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import IGNORE

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("tokens", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
    ]
)
BATCH_ROWS = 256


def tokenizer_path(recipe):
    return Path(recipe.model.get("tokenizer", recipe.model["checkpoint"]))


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or not tokenizer.chat_template:
        raise ValueError("The tokenizer requires a pad/EOS token and chat template")
    return tokenizer


def tokenizer_semantics(tokenizer):
    return {
        "encoding": identity(
            json.loads(tokenizer.backend_tokenizer.to_str())
            if tokenizer.is_fast
            else tokenizer.get_vocab()
        ),
        "special_tokens": tokenizer.special_tokens_map,
        "special_ids": tokenizer.all_special_ids,
    }


def load_model_tokenizer(settings):
    checkpoint = Path(settings["checkpoint"])
    path = Path(settings.get("tokenizer", checkpoint))
    tokenizer = load_tokenizer(path)
    if path != checkpoint:
        reference = load_tokenizer(checkpoint)
        if tokenizer_semantics(tokenizer) != tokenizer_semantics(reference):
            raise ValueError("model.tokenizer differs from the checkpoint tokenizer")
    return tokenizer


def model_vocab(recipe, tokenizer):
    config = AutoConfig.from_pretrained(
        recipe.model["checkpoint"], local_files_only=True
    ).get_text_config(decoder=True)
    input_width = config.vocab_size
    output_width = getattr(config, "output_vocab_size", None) or input_width
    if not 0 <= tokenizer.pad_token_id < input_width:
        raise ValueError("The tokenizer pad ID is outside the model input vocabulary")
    return {"input": input_width, "output": output_width}


def tokenizer_identity(path, tokenizer):
    files = {
        file.name: checksum(file)
        for file in Path(path).iterdir()
        if file.is_file()
        and file.suffix not in {".safetensors"}
        and (
            file.name.startswith(
                ("tokenizer", "chat_template", "special_tokens", "added_tokens")
            )
            or file.name in {"vocab.json", "vocab.txt", "merges.txt", "spiece.model"}
        )
    }
    return {
        "files": files,
        "template": identity(tokenizer.chat_template),
        "semantics": tokenizer_semantics(tokenizer),
    }


def supervised_contexts(recipe):
    contexts = {
        name: [] for name, spec in recipe.datasets.items() if spec["kind"] in SFT_KINDS
    }
    for stage in recipe.stages:
        for name in stage["mix"].keys() & contexts.keys():
            contexts[name].append([stage["name"], stage["context"], None])
    for name in recipe.evaluations.keys() & contexts.keys():
        spec = recipe.evaluations[name]
        contexts[name].append(["evaluation", spec["context"], spec["limit"]])
    return contexts


def cache_contract(recipe, tokenizer, template_date):
    date.fromisoformat(template_date)
    contexts = supervised_contexts(recipe)
    return {
        "version": 2,
        "template_date": template_date,
        "tokenizer": tokenizer_identity(tokenizer_path(recipe), tokenizer),
        "model_vocabulary": model_vocab(recipe, tokenizer),
        "label_policy": {
            name: checksum(Path(__file__).with_name(name))
            for name in ("posttrain_data.py", "tokenization.py", "posttrain_cache.py")
        },
        "rendering_runtime": {
            name: version(name) for name in ("transformers", "tokenizers", "jinja2")
        },
        "sources": {
            name: {
                "spec": recipe.datasets[name],
                "sha256": source_identity(recipe.datasets[name]),
            }
            for name in contexts
        },
        "contexts": contexts,
    }


class SupervisedSplit:
    def __init__(self, index, recipe):
        self.index = index
        self.training = {name for stage in recipe.stages for name in stage["mix"]}
        self.evaluation = recipe.evaluations.keys() & supervised_contexts(recipe).keys()
        if self.evaluation:
            index.execute(
                "CREATE TABLE split (key TEXT, eval INTEGER, dataset TEXT, row_id TEXT,"
                " PRIMARY KEY (key, eval)) WITHOUT ROWID"
            )

    def checker(self, name):
        if self.evaluation and (name in self.training or name in self.evaluation):
            return partial(self.check, name, name in self.evaluation)
        return None

    def check(self, name, evaluation, row_id, keys):
        for key in keys:
            other = self.index.execute(
                "SELECT dataset, row_id FROM split WHERE key = ? AND eval = ?",
                (key, not evaluation),
            ).fetchone()
            if other:
                raise ValueError(
                    f"Supervised train/evaluation overlap between {name!r} row "
                    f"{row_id!r} and {other[0]!r} row {other[1]!r}"
                )
            self.index.execute(
                "INSERT OR IGNORE INTO split VALUES (?, ?, ?, ?)",
                (key, evaluation, name, row_id),
            )


def context_issues(name, row, index, contexts):
    for phase, context, limit in contexts:
        if (limit is None or index < limit) and len(row.tokens) > context:
            yield {
                "dataset": name,
                "row_id": row.key,
                "phase": phase,
                "input_tokens": len(row.tokens),
                "context": context,
            }


def prepare_cache(recipe, output):
    path = tokenizer_path(recipe)
    tokenizer = load_model_tokenizer(recipe.model)
    template_date = datetime.now(UTC).date().isoformat()
    contract = cache_contract(recipe, tokenizer, template_date)
    if not contract["sources"]:
        raise ValueError("The recipe has no supervised sources")
    summaries = {}
    with new_directory(output) as staging:
        index_path = staging / ".row-ids.sqlite"
        with (
            closing(sqlite3.connect(index_path)) as index,
            (staging / "over-context.jsonl").open("w") as issues,
        ):
            index.execute("CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
            split = SupervisedSplit(index, recipe)
            for name, entry in contract["sources"].items():
                index.execute("DELETE FROM ids")
                spec = entry["spec"]
                totals = Counter(
                    examples=0, input_tokens=0, supervised_tokens=0, over_context=0
                )
                arrow = staging / f"{name}.arrow"
                batch = []
                with (
                    pa.OSFile(str(arrow), "wb") as file,
                    pa.ipc.new_file(file, SCHEMA) as writer,
                ):
                    for i, row in enumerate(
                        iter_sft(
                            spec,
                            tokenizer,
                            path,
                            template_date=template_date,
                            evaluation=name in recipe.evaluations,
                            vocab=contract["model_vocabulary"],
                            check_membership=split.checker(name),
                        )
                    ):
                        try:
                            index.execute("INSERT INTO ids VALUES (?)", (row.key,))
                        except sqlite3.IntegrityError as error:
                            raise ValueError(
                                f"Duplicate SFT row ID in {name}: {row.key}"
                            ) from error
                        totals.update(
                            examples=1,
                            input_tokens=len(row.tokens),
                            supervised_tokens=sum(
                                label != IGNORE for label in row.labels[1:]
                            ),
                        )
                        for issue in context_issues(
                            name, row, i, contract["contexts"][name]
                        ):
                            issues.write(json.dumps(issue) + "\n")
                            totals["over_context"] += 1
                        batch.append(
                            {
                                "id": row.key,
                                "tokens": row.tokens.tolist(),
                                "labels": row.labels.tolist(),
                            }
                        )
                        if len(batch) == BATCH_ROWS:
                            writer.write_batch(
                                pa.RecordBatch.from_pylist(batch, schema=SCHEMA)
                            )
                            batch.clear()
                    if batch:
                        writer.write_batch(
                            pa.RecordBatch.from_pylist(batch, schema=SCHEMA)
                        )
                if not totals["examples"]:
                    raise ValueError(f"Empty supervised source {name}")
                if "num_samples" in spec and totals["examples"] != spec["num_samples"]:
                    raise ValueError(
                        f"{name} num_samples mismatch: {totals['examples']} rows"
                    )
                index.commit()
                summaries[name] = {**totals, "sha256": checksum(arrow)}
        index_path.unlink()
        if cache_contract(recipe, tokenizer, template_date) != contract:
            raise ValueError("SFT inputs changed during cache preparation")
        manifest = {"contract": contract, "datasets": summaries}
        write_json(staging / "manifest.json", manifest)
    return manifest


def _copy_token_array(values):
    # Arrow slices already expose the right offset through their NumPy view.
    data = values.to_numpy()
    result = array("i")
    if data.dtype.isnative and data.itemsize == result.itemsize:
        result.frombytes(memoryview(data).cast("B"))
        return result
    return array("i", data)


class MappedExamples:
    def __init__(self, path, count):
        self.mapping = pa.memory_map(str(path), "r")
        self.reader = pa.ipc.open_file(self.mapping)
        self.count = count
        if (
            self.reader.schema != SCHEMA
            or self.reader.num_record_batches != (count + BATCH_ROWS - 1) // BATCH_ROWS
        ):
            raise ValueError(f"Invalid Arrow SFT cache layout in {path}")
        self.last_batch = -1

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        batch, offset = divmod(i, BATCH_ROWS)
        if self.last_batch != batch:
            self.batch = self.reader.get_batch(batch)
            self.last_batch = batch
        key, tokens, labels = (column[offset] for column in self.batch.columns)
        return Example(
            key.as_py(),
            _copy_token_array(tokens.values),
            _copy_token_array(labels.values),
        )


def open_cache(recipe, directory, tokenizer):
    path = Path(directory)
    manifest = read_json(path / "manifest.json")
    contract = cache_contract(recipe, tokenizer, manifest["contract"]["template_date"])
    if (
        manifest["contract"] != contract
        or manifest["datasets"].keys() != contract["sources"].keys()
    ):
        raise ValueError(
            "SFT cache differs from the current sources, tokenizer, or label policy"
        )
    datasets = {}
    for name, stats in manifest["datasets"].items():
        if stats["over_context"]:
            raise ValueError(
                f"{name} exceeds context limits. See {path / 'over-context.jsonl'}"
            )
        spec = recipe.datasets[name]
        if spec["kind"] in {"frozen", "frozen_text"}:
            frozen_manifest(spec, evaluation=name in recipe.evaluations)
        arrow = path / f"{name}.arrow"
        if checksum(arrow) != stats["sha256"]:
            raise ValueError(f"SFT cache checksum mismatch for {name}")
        datasets[name] = MappedExamples(arrow, stats["examples"])
    return manifest, datasets


def load_sources(recipe, tokenizer, template_date, cached=None):
    datasets = dict(cached or {})
    path = tokenizer_path(recipe)
    contexts = supervised_contexts(recipe)
    vocab = model_vocab(recipe, tokenizer) if contexts and cached is None else None
    with closing(sqlite3.connect("")) as index:
        split = SupervisedSplit(index, recipe)
        for name, spec in recipe.datasets.items():
            if name not in datasets:
                datasets[name] = load_source(
                    spec,
                    tokenizer,
                    path,
                    template_date=template_date,
                    evaluation=name in recipe.evaluations,
                    vocab=vocab,
                    check_membership=split.checker(name),
                )
    if cached is None:
        count = 0
        for name, limits in contexts.items():
            for i, row in enumerate(datasets[name]):
                for issue in context_issues(name, row, i, limits):
                    print(
                        json.dumps({"event": "sft_over_context", **issue}), flush=True
                    )
                    count += 1
        if count:
            raise ValueError(
                f"{count} supervised rows exceed configured context limits"
            )
    return datasets
