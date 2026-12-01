"""Configuration and deterministic dataset scheduling for local post-training."""

import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .lora import TARGETS
from .recipe import identity

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


class UniqueYaml(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("Recipe contains a duplicate YAML key")
        return result


def fields(value, required=(), optional=(), *, scope):
    if not isinstance(value, dict) or set(required) - value.keys():
        raise ValueError(f"{scope} requires {', '.join(required)}")
    if unknown := value.keys() - (set(required) | set(optional)):
        raise ValueError(f"{scope} has unknown fields: {sorted(unknown)}")


def integer(value, scope, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{scope} must be an integer >= {minimum}")


def number(value, scope, minimum=0, *, exclusive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < minimum
        or (exclusive and value == minimum)
    ):
        raise ValueError(f"Invalid value for {scope}: {value}")


SOURCES = {
    "frozen": (("path", "approved_recipe_sha256"), ()),
    "frozen_text": (("path", "approved_recipe_sha256"), ("visible_reasoning",)),
    "sft_jsonl": (("path",), ()),
    "nemotron_if": (("path",), ()),
    "ifbench": (("path",), ()),
    "dapo_math": (("path",), ()),
    "reasoning_gym": (("task", "size", "seed"), ("arguments",)),
    "envscaler": (("path", "url"), ("timeout", "max_turns", "max_observation_tokens")),
}
LORA_DEFAULTS = {
    "r": 16,
    "alpha": 32,
    "targets": ["q_proj", "v_proj"],
    "init": "random",
}
SFT_KINDS = {"frozen", "frozen_text", "sft_jsonl"}
REASONING_GYM_TASKS = ("chain_sum", "countdown")
COMMON = {
    "schedule": "constant",
    "warmup_steps": 0,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "checkpoint_every": 0,
}
RL = {
    "samples_per_prompt": 4,
    "max_new_tokens": 128,
    "temperature": 1.0,
    "clip_ratio": 0.2,
    "update_epochs": 1,
    "rollout_batch_size": 8,
    "agent_rollout_batch_size": 4,
    "agent_micro_batch_size": 1,
    "logprob_backend": "dense",
    "rollout_backend": "transformers",
}


@dataclass(frozen=True)
class PostTrainRecipe:
    path: Path
    model: dict
    seed: int
    datasets: dict
    stages: list
    evaluations: dict

    @property
    def digest(self):
        # Mixture ordering affects ties and therefore belongs in the identity.
        stages = [{**step, "mix": list(step["mix"].items())} for step in self.stages]
        return identity(
            {
                "version": 2,
                "model": self.model,
                "seed": self.seed,
                "datasets": self.datasets,
                "stages": stages,
                "evaluations": self.evaluations,
            }
        )


def validate_stage(step, datasets):
    rl = isinstance(step, dict) and step.get("kind") == "rl"
    fields(
        step,
        (
            "name",
            "kind",
            "mix",
            "steps",
            "batch_size",
            "micro_batch_size",
            "context",
            "lr",
        ),
        COMMON.keys() | {"evaluate_at"} | (RL.keys() if rl else set()),
        scope="stage",
    )
    if not isinstance(step["name"], str) or not NAME.fullmatch(step["name"]):
        raise ValueError("Invalid stage name")
    kind = step["kind"]
    if kind not in ("sft", "rl"):
        raise ValueError(f"Unknown stage kind: {kind}")
    step = {**COMMON, **(RL if rl else {}), **step}
    mix = step["mix"]
    if not isinstance(mix, dict) or not mix:
        raise ValueError("Stage mixture must contain at least one source")
    for source, portion in mix.items():
        if source not in datasets or ((datasets[source]["kind"] in SFT_KINDS) == rl):
            raise ValueError(f"{source} cannot be used for {kind}")
        number(portion, source, exclusive=True)
    if not math.isclose(sum(mix.values()), 1, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Stage mixture portions must sum to 1")
    for key in ("steps", "batch_size", "micro_batch_size", "context"):
        integer(step[key], key)
    integer(step["checkpoint_every"], "checkpoint_every", 0)
    integer(step["warmup_steps"], "warmup_steps", 0)
    if "evaluate_at" in step:
        checkpoints = step["evaluate_at"]
        if (
            not isinstance(checkpoints, list)
            or any(
                type(point) is not int or not 0 < point < step["steps"]
                for point in checkpoints
            )
            or len(set(checkpoints)) != len(checkpoints)
        ):
            raise ValueError("evaluate_at requires distinct steps before the stage end")
        step["evaluate_at"] = sorted(checkpoints)
    number(step["lr"], "lr", exclusive=True)
    number(step["weight_decay"], "weight_decay")
    number(step["max_grad_norm"], "max_grad_norm", exclusive=True)
    if step["schedule"] not in ("constant", "linear", "cosine"):
        raise ValueError("schedule must be constant, linear, or cosine")
    if step["warmup_steps"] >= step["steps"]:
        raise ValueError("warmup_steps must be smaller than steps")
    if step["micro_batch_size"] > step["batch_size"] * (
        step["samples_per_prompt"]
        if rl and type(step["samples_per_prompt"]) is int
        else 1
    ):
        raise ValueError("micro_batch_size exceeds the number of examples in an update")
    if rl:
        integer(step["samples_per_prompt"], "samples_per_prompt", 2)
        for key in (
            "max_new_tokens",
            "update_epochs",
            "rollout_batch_size",
            "agent_rollout_batch_size",
            "agent_micro_batch_size",
        ):
            integer(step[key], key)
        number(step["temperature"], "temperature", exclusive=True)
        number(step["clip_ratio"], "clip_ratio", exclusive=True)
        if step["logprob_backend"] not in ("dense", "selected"):
            raise ValueError("logprob_backend must be dense or selected")
        if step["rollout_backend"] not in ("transformers", "cached"):
            raise ValueError("rollout_backend must be transformers or cached")
        if step["clip_ratio"] >= 1 or step["max_new_tokens"] >= step["context"]:
            raise ValueError("RL requires clip_ratio < 1 and max_new_tokens < context")
    return step


def validate_reasoning_task(task):
    if task not in REASONING_GYM_TASKS:
        supported = ", ".join(REASONING_GYM_TASKS)
        raise ValueError(f"Unsupported Reasoning Gym task {task!r}. Use {supported}.")


def read_posttrain_recipe(path):
    path = Path(path).resolve()
    raw = yaml.load(path.read_text(), Loader=UniqueYaml)
    if (
        isinstance(raw, dict)
        and type(raw.get("version")) is int
        and raw["version"] == 1
    ):
        raise ValueError(
            "Post-training recipe version 1 must migrate to version: 2. "
            "Remove model.method. To keep LoRA, set model.lora to a mapping "
            "(use {} for defaults) and rename model.lora.rank to r. "
            "For full fine-tuning, omit model.lora or set it to null."
        )
    fields(
        raw,
        ("version", "model", "datasets", "stages"),
        ("seed", "evaluations"),
        scope="recipe",
    )
    if type(raw["version"]) is not int or raw["version"] != 2:
        raise ValueError("Unsupported post-training recipe version. Use version: 2.")
    model = raw["model"]
    if isinstance(model, dict) and "method" in model:
        raise ValueError(
            "Remove model.method. Set model.lora to a mapping for LoRA, "
            "or omit it or use null for full fine-tuning."
        )
    fields(
        model,
        ("checkpoint",),
        ("lora", "activation_checkpointing", "tokenizer"),
        scope="model",
    )
    model = {"lora": None, "activation_checkpointing": False, **model}
    if not isinstance(model["checkpoint"], str) or not model["checkpoint"]:
        raise ValueError("model.checkpoint must be a nonempty path")
    model["checkpoint"] = str((path.parent / model["checkpoint"]).resolve())
    if "tokenizer" in model:
        if not isinstance(model["tokenizer"], str) or not model["tokenizer"]:
            raise ValueError("model.tokenizer must be a nonempty path")
        model["tokenizer"] = str((path.parent / model["tokenizer"]).resolve())
    if type(model["activation_checkpointing"]) is not bool:
        raise ValueError("activation_checkpointing must be boolean")
    if (lora := model["lora"]) is not None:
        if not isinstance(lora, dict):
            raise ValueError("model.lora must be a mapping or null")
        if "rank" in lora:
            raise ValueError("Rename model.lora.rank to model.lora.r")
        fields(lora, optional=LORA_DEFAULTS, scope="model.lora")
        lora = {**LORA_DEFAULTS, **lora}
        integer(lora["r"], "model.lora.r")
        number(lora["alpha"], "model.lora.alpha", exclusive=True)
        targets = lora["targets"]
        if (
            not isinstance(targets, list)
            or not targets
            or any(target not in TARGETS for target in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(
                "model.lora.targets must list distinct supported projections"
            )
        if lora["init"] not in ("random", "pissa"):
            raise ValueError("model.lora.init must be random or pissa")
        model["lora"] = lora
    seed = raw.get("seed", 0)
    integer(seed, "seed", 0)
    datasets = raw["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets must be a nonempty mapping")
    for name, source in datasets.items():
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError("Invalid dataset name")
        if not isinstance(source, dict) or source.get("kind") not in SOURCES:
            raise ValueError(f"Unsupported dataset kind for {name}")
        required, optional = SOURCES[source["kind"]]
        fields(source, ("kind", *required), {*optional, "num_samples"}, scope=name)
        if "num_samples" in source:
            integer(source["num_samples"], f"{name}.num_samples", 0)
        if "path" in source:
            source["path"] = str((path.parent / source["path"]).resolve())
        if source["kind"] == "frozen_text":
            source.setdefault("visible_reasoning", False)
            if type(source["visible_reasoning"]) is not bool:
                raise ValueError(f"{name}.visible_reasoning must be boolean")
        if source["kind"] == "envscaler":
            url = urlsplit(source["url"])
            if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username:
                raise ValueError(f"{name}.url must refer to the local EnvScaler worker")
            for option in ("max_turns", "max_observation_tokens"):
                if option in source:
                    integer(source[option], f"{name}.{option}")
            if "timeout" in source:
                number(source["timeout"], f"{name}.timeout", exclusive=True)
        if source["kind"] == "reasoning_gym":
            validate_reasoning_task(source["task"])
            integer(source["size"], f"{name}.size")
            integer(source["seed"], f"{name}.seed", 0)
            if not isinstance(source.get("arguments", {}), dict):
                raise ValueError(f"{name}.arguments must be a mapping")
    if not isinstance(raw["stages"], list) or not raw["stages"]:
        raise ValueError("stages must be a nonempty ordered list")
    stages = [validate_stage(step, datasets) for step in raw["stages"]]
    if len({step["name"] for step in stages}) != len(stages):
        raise ValueError("Stage names must be unique")
    evaluations = raw.get("evaluations", {})
    if not isinstance(evaluations, dict):
        raise ValueError("evaluations must be a mapping")
    if any(step.get("evaluate_at") for step in stages) and not evaluations:
        raise ValueError("evaluate_at requires at least one evaluation dataset")
    training_sources = {name for step in stages for name in step["mix"]}
    for name, spec in evaluations.items():
        if name not in datasets or name in training_sources:
            raise ValueError("Evaluations require separate datasets")
        source = datasets[name]
        supervised = source["kind"] in SFT_KINDS
        required = (
            ("limit", "context")
            if supervised
            else ("limit", "context", "max_new_tokens")
        )
        fields(spec, required, ("batch_size",), scope=name)
        for training in (datasets[key] for key in training_sources):
            if "path" in source and source["path"] == training.get("path"):
                raise ValueError(f"{name} reuses a training data file")
            if (
                source["kind"] == training["kind"] == "reasoning_gym"
                and source["task"] == training["task"]
                and max(source["seed"], training["seed"])
                < min(
                    source["seed"] + source["size"], training["seed"] + training["size"]
                )
            ):
                raise ValueError(f"{name} overlaps Reasoning Gym training seeds")
        spec.setdefault("batch_size", 8)
        for key, value in spec.items():
            integer(value, f"{name}.{key}")
        if not supervised and spec["max_new_tokens"] >= spec["context"]:
            raise ValueError("Evaluation max_new_tokens must be smaller than context")
    return PostTrainRecipe(path, model, seed, datasets, stages, evaluations)


def source_schedule(mix, count, seed):
    """Largest-remainder quotas with a deterministic shuffle between sources."""
    exact = {
        source: portion / sum(mix.values()) * count for source, portion in mix.items()
    }
    quota = {source: math.floor(ideal) for source, ideal in exact.items()}
    remainders = sorted(
        quota, key=lambda source: exact[source] - quota[source], reverse=True
    )
    for source in remainders[: count - sum(quota.values())]:
        quota[source] += 1
    result = [source for source, n in quota.items() for _ in range(n)]
    random.Random(seed).shuffle(result)
    return result


def validate_backend(recipe, backend, *, optimizer_placement="cpu"):
    if optimizer_placement not in {"cpu", "hybrid"}:
        raise ValueError(f"Unknown optimizer placement: {optimizer_placement}")
    if optimizer_placement == "hybrid" and (
        backend != "zero3" or any(stage["kind"] != "sft" for stage in recipe.stages)
    ):
        raise ValueError("Hybrid optimizer placement requires a ZeRO-3 SFT-only recipe")
    if backend == "single":
        return
    if backend != "zero3":
        raise ValueError(f"Unknown post-training backend: {backend}")
    if recipe.model["lora"] is not None:
        raise ValueError(
            "ZeRO-3 requires full fine-tuning with model.lora omitted or null"
        )
    for stage in recipe.stages:
        if stage.get("rollout_backend", "transformers") != "transformers":
            raise ValueError("ZeRO-3 requires rollout_backend: transformers")
        if stage["name"] == "zero-shards":
            raise ValueError("zero-shards is reserved for DeepSpeed checkpoints")
