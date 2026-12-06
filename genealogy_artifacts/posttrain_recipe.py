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
    "frozen": (("path", "approved_recipe_sha256"), ("manifest_sha256",)),
    "frozen_text": (("path", "approved_recipe_sha256"), ("visible_reasoning",)),
    "sft_jsonl": (("path",), ()),
    "nemotron_if": (("path",), ()),
    "ifbench": (("path",), ()),
    "dapo_math": (("path",), ()),
    "reasoning_gym": (("task", "size", "seed"), ("arguments",)),
    "envscaler": (
        ("path", "url"),
        (
            "timeout",
            "max_turns",
            "max_observation_tokens",
            "partition",
            "manifest_sha256",
            "worker_sha256",
        ),
    ),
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
    def weights_only(self):
        return all(s["checkpoint_every"] is None for s in self.stages)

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
        COMMON.keys()
        | {"evaluate_at", "export_at"}
        | (
            RL.keys()
            if rl
            else {
                "batch_sizes",
                "final_draw_targets",
                "packing",
                "overlap_comm",
                "coalesce_grad_reduction",
                "gradient_communication_dtype",
                "native_causal_fa4",
                "native_sink_fa4",
                "fill_idle_ranks",
                "compile_rotary",
                "optimizer_offload_ratio",
                "fused_pointwise",
                "tensor_parallel",
                "pipeline_stage_ends",
                "pipeline_live_tokens",
                "pipeline_host_gib",
                "pipeline_reserve_gib",
                "grouped_expert_bias",
                "fused_expert_activation",
                "joined_qkv",
                "quack_routed_experts",
                "quack_hopper_tile",
                "pipeline_fused_host_adam",
                "pipeline_host_moment_dtype",
                "fused_loss_chunk_multiplier",
                "persistent_parameter_elements",
                "sequence_parallel_size",
                "sequence_parallel_thresholds",
                "pack_target_tokens",
            }
        ),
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
        if datasets[source].get("partition") == "evaluation":
            raise ValueError("Held-out EnvScaler partition in training")
    if "final_draw_targets" in step:
        limits = step["final_draw_targets"]
        if not isinstance(limits, dict) or limits.keys() - mix.keys():
            raise ValueError("final_draw_targets must name SFT sources in the stage")
        for limit in limits.values():
            integer(limit, "final_draw_targets")
    if step.get("packing", "sequential") not in ("sequential", "best_fit"):
        raise ValueError("packing must be sequential or best_fit")
    if "overlap_comm" in step and type(step["overlap_comm"]) is not bool:
        raise ValueError("overlap_comm must be boolean")
    if (
        "coalesce_grad_reduction" in step
        and type(step["coalesce_grad_reduction"]) is not bool
    ):
        raise ValueError("coalesce_grad_reduction must be boolean")
    if "grouped_expert_bias" in step:
        if type(step["grouped_expert_bias"]) is not bool:
            raise ValueError("grouped_expert_bias must be boolean")
        if step["grouped_expert_bias"] and not step.get("fused_pointwise"):
            raise ValueError("grouped_expert_bias requires fused_pointwise")
    pipeline_keys = {
        "pipeline_stage_ends",
        "pipeline_live_tokens",
        "pipeline_host_gib",
        "pipeline_reserve_gib",
    }
    if pipeline_keys.intersection(step):
        if not pipeline_keys <= step.keys():
            raise ValueError(
                "Specify the complete pipeline partition and memory settings"
            )
        ends = step["pipeline_stage_ends"]
        if (
            not isinstance(ends, list)
            or not ends
            or any(type(n) is not int or n <= 0 for n in ends)
            or sorted(set(ends)) != ends
        ):
            raise ValueError(
                "Pipeline stage ends must be increasing positive layer indices"
            )
        if any(
            type(step[key]) is not int or step[key] <= 0
            for key in pipeline_keys - {"pipeline_stage_ends"}
        ):
            raise ValueError(
                "Pipeline token and memory limits must be positive integers"
            )
    if "pipeline_fused_host_adam" in step:
        if (
            type(step["pipeline_fused_host_adam"]) is not bool
            or "pipeline_stage_ends" not in step
        ):
            raise ValueError(
                "pipeline_fused_host_adam needs a pipeline partition and boolean value"
            )
    if "pipeline_host_moment_dtype" in step and (
        step["pipeline_host_moment_dtype"] not in ("fp32", "bf16")
        or not step.get("pipeline_fused_host_adam")
    ):
        raise ValueError(
            "pipeline_host_moment_dtype needs fused host AdamW and fp32 or bf16"
        )
    for key in ("joined_qkv", "quack_routed_experts"):
        if key in step:
            if type(step[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
            if step[key] and not (
                "pipeline_stage_ends" in step and step.get("native_sink_fa4")
            ):
                raise ValueError(f"{key} requires the GPT-OSS pipeline")
    if "quack_hopper_tile" in step and (
        not step.get("quack_routed_experts") or step["quack_hopper_tile"] != "128x160"
    ):
        raise ValueError("quack_hopper_tile requires routed QuACK experts and 128x160")
    if "fused_expert_activation" in step:
        if type(step["fused_expert_activation"]) is not bool:
            raise ValueError("fused_expert_activation must be boolean")
        if step["fused_expert_activation"] and not step.get("grouped_expert_bias"):
            raise ValueError("fused_expert_activation requires grouped_expert_bias")
    if step.get("gradient_communication_dtype", "fp32") not in ("fp32", "bf16"):
        raise ValueError("gradient_communication_dtype must be fp32 or bf16")
    for key in (
        "native_causal_fa4",
        "native_sink_fa4",
        "fill_idle_ranks",
        "compile_rotary",
    ):
        if key in step and type(step[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if step.get("fill_idle_ranks") and not step.get("sequence_parallel_thresholds"):
        raise ValueError("fill_idle_ranks requires adaptive sequence group thresholds")
    if "optimizer_offload_ratio" in step:
        ratio = step["optimizer_offload_ratio"]
        number(ratio, "optimizer_offload_ratio", exclusive=True)
        if ratio >= 1:
            raise ValueError("optimizer_offload_ratio must be between zero and one")
    if "fused_pointwise" in step and type(step["fused_pointwise"]) is not bool:
        raise ValueError("fused_pointwise must be boolean")
    if "fused_loss_chunk_multiplier" in step:
        integer(step["fused_loss_chunk_multiplier"], "fused_loss_chunk_multiplier")
    if "persistent_parameter_elements" in step:
        integer(step["persistent_parameter_elements"], "persistent_parameter_elements")
    if "sequence_parallel_size" in step:
        integer(step["sequence_parallel_size"], "sequence_parallel_size")
    if "pack_target_tokens" in step:
        integer(step["pack_target_tokens"], "pack_target_tokens")
        if (
            step["pack_target_tokens"] > step["context"]
            or step.get("packing") != "best_fit"
        ):
            raise ValueError(
                "pack_target_tokens requires best_fit and cannot exceed context"
            )
    if "sequence_parallel_thresholds" in step:
        thresholds = step["sequence_parallel_thresholds"]
        size = step.get("sequence_parallel_size", 1)
        if (
            not isinstance(thresholds, list)
            or not thresholds
            or any(type(n) is not int or n <= 0 for n in thresholds)
            or sorted(set(thresholds)) != thresholds
            or 2 ** len(thresholds) != size
            or "pack_target_tokens" not in step
            or thresholds[0] < step["pack_target_tokens"]
            or thresholds[-1] >= step["context"]
        ):
            raise ValueError(
                "sequence_parallel_thresholds needs an increasing token limit per "
                "doubling of sequence_parallel_size, starting at or above the "
                "packing target and ending below context"
            )
    if not math.isclose(sum(mix.values()), 1, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Stage mixture portions must sum to 1")
    for key in ("steps", "batch_size", "micro_batch_size", "context"):
        integer(step[key], key)
    if "batch_sizes" in step:
        widths = step["batch_sizes"]
        if not isinstance(widths, list) or len(widths) != step["steps"]:
            raise ValueError("SFT batch_sizes needs one row count per update")
        for width in widths:
            integer(width, "batch_sizes")
        if max(widths) != step["batch_size"]:
            raise ValueError("batch_size must equal the maximum of batch_sizes")
    if rl or step["checkpoint_every"] is not None:
        integer(step["checkpoint_every"], "checkpoint_every", 0)
    integer(step["warmup_steps"], "warmup_steps", 0)
    for action in ("evaluate_at", "export_at"):
        if action not in step:
            continue
        checkpoints = step[action]
        if (
            not isinstance(checkpoints, list)
            or any(
                type(point) is not int or not 0 < point < step["steps"]
                for point in checkpoints
            )
            or len(set(checkpoints)) != len(checkpoints)
        ):
            raise ValueError(f"{action} requires distinct steps before the stage end")
        step[action] = sorted(checkpoints)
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
        if step["rollout_backend"] not in (
            "transformers",
            "cached",
            "gathered_transformers",
        ):
            raise ValueError("Unknown rollout_backend")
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
        if "manifest_sha256" in source and (
            not isinstance(source["manifest_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", source["manifest_sha256"])
        ):
            raise ValueError(f"{name}.manifest_sha256 must be a SHA-256 digest")
        if "path" in source:
            source["path"] = str((path.parent / source["path"]).resolve())
        if source["kind"] == "frozen_text":
            source.setdefault("visible_reasoning", True)
            if type(source["visible_reasoning"]) is not bool:
                raise ValueError(f"{name}.visible_reasoning must be boolean")
        if source["kind"] == "envscaler":
            pins = {"partition", "manifest_sha256", "worker_sha256"}
            if pins & source.keys() and (
                not pins <= source.keys()
                or source["partition"] not in ("rl", "evaluation")
                or Path(source["path"]).name != f"{source['partition']}.json"
                or not isinstance(source["worker_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", source["worker_sha256"])
            ):
                raise ValueError(
                    f"{name} requires a pinned EnvScaler partition and worker"
                )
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
    if len({s["checkpoint_every"] is None for s in stages}) > 1:
        raise ValueError("Use a consistent checkpoint policy across stages")
    if len({step["name"] for step in stages}) != len(stages):
        raise ValueError("Stage names must be unique")
    if any(s.get("export_at") for s in stages) and any(
        s["name"] == "intermediate-checkpoints" for s in stages
    ):
        raise ValueError("intermediate-checkpoints is reserved for retained exports")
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
        if source.get("partition") == "rl":
            raise ValueError("EnvScaler evaluation requires the held-out partition")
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


def stage_draws(stage, steps=None):
    """Number of source rows consumed through a completed update boundary."""
    if steps is None:
        steps = stage["steps"]
    if "batch_sizes" in stage:
        return sum(stage["batch_sizes"][:steps])
    return steps * stage["batch_size"]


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


def validate_backend(
    recipe, backend, *, optimizer_placement="cpu", stage_weights_only=False
):
    if backend == "tensor":
        if (
            not (stage_weights_only or recipe.weights_only)
            or recipe.model["lora"] is not None
            or recipe.model["activation_checkpointing"]
            or recipe.evaluations
            or optimizer_placement not in ("cpu", "gpu")
        ):
            raise ValueError(
                "Gemma tensor SFT requires full weights, no recomputation and "
                "stage-weight exports"
            )
        for stage in recipe.stages:
            settings = stage.get("tensor_parallel")
            if (
                stage["kind"] != "sft"
                or not isinstance(settings, dict)
                or stage.get("packing") != "best_fit"
            ):
                raise ValueError(
                    "Gemma tensor SFT requires packed SFT and tensor_parallel "
                    "settings on every stage"
                )
            keys = {
                "size",
                "loss_scale",
                "activation_threshold",
                "host_activation_gib",
                "reserve_gib",
                "vocab_chunk",
            }
            if set(settings) - {"projection_precision", "shard_optimizer"} != keys:
                raise ValueError(f"tensor_parallel requires {sorted(keys)}")
            if not isinstance(settings.get("shard_optimizer", False), bool) or (
                settings.get("shard_optimizer", False) and optimizer_placement != "gpu"
            ):
                raise ValueError(
                    "shard_optimizer requires a boolean and GPU AdamW placement"
                )
            if settings.get("projection_precision", "bf16") not in {
                "bf16",
                "fp8_gate_up",
            }:
                raise ValueError("Invalid Gemma gate/up projection precision")
            for key in keys:
                integer(
                    settings[key],
                    "tensor_parallel." + key,
                    0 if key in ("activation_threshold", "host_activation_gib") else 1,
                )
            scale = settings["loss_scale"]
            if settings["size"] not in (2, 4, 8) or scale & (scale - 1):
                raise ValueError(
                    "Gemma tensor SFT requires two, four or eight tensor ranks "
                    "and a power-of-two loss scale"
                )
            if (
                stage.get("sequence_parallel_size", 1) != 1
                or stage.get("evaluate_at")
                or any(
                    stage.get(k)
                    for k in (
                        "pipeline_stage_ends",
                        "optimizer_offload_ratio",
                        "persistent_parameter_elements",
                        "gradient_communication_dtype",
                        "overlap_comm",
                        "coalesce_grad_reduction",
                        "native_sink_fa4",
                        "native_causal_fa4",
                        "fill_idle_ranks",
                        "compile_rotary",
                        "fused_loss_chunk_multiplier",
                    )
                )
            ):
                raise ValueError(
                    "Incompatible parallelism or attention settings "
                    "for Gemma tensor SFT"
                )
        return
    if any("tensor_parallel" in s for s in recipe.stages):
        raise ValueError("The recipe's tensor partition requires the tensor backend")
    if backend == "pipeline":
        if (
            not (stage_weights_only or recipe.weights_only)
            or recipe.model["lora"] is not None
            or recipe.model["activation_checkpointing"]
            or optimizer_placement not in ("cpu", "gpu")
            or recipe.evaluations
        ):
            raise ValueError(
                "Pipeline SFT needs full weights, CPU or GPU AdamW, "
                "and stage-weight exports"
            )
        for stage in recipe.stages:
            native_causal = bool(stage.get("native_causal_fa4"))
            native_sinks = bool(stage.get("native_sink_fa4"))
            if (
                stage["kind"] != "sft"
                or "pipeline_stage_ends" not in stage
                or stage.get("packing") != "best_fit"
                or native_causal == native_sinks
                or not stage.get("fused_pointwise")
                or stage.get("sequence_parallel_size", 1) != 1
                or stage.get("evaluate_at")
                or stage.get("compile_rotary")
                or (
                    stage.get("pipeline_fused_host_adam")
                    and optimizer_placement != "cpu"
                )
                or stage.get("optimizer_offload_ratio")
                or stage.get("persistent_parameter_elements")
                or stage.get("overlap_comm")
                or stage.get("coalesce_grad_reduction")
                or stage.get("gradient_communication_dtype")
                or bool(stage.get("grouped_expert_bias")) != native_sinks
            ):
                raise ValueError(
                    "Use a packed, native FA4 Llama or GPT-OSS SFT stage "
                    "with its pipeline partition"
                )
        return
    if any("pipeline_stage_ends" in stage for stage in recipe.stages):
        raise ValueError(
            "The recipe's pipeline partition requires the pipeline backend"
        )
    if any("optimizer_offload_ratio" in stage for stage in recipe.stages) and (
        backend != "zero3" or optimizer_placement != "hybrid"
    ):
        raise ValueError(
            "optimizer_offload_ratio requires ZeRO-3 with hybrid placement"
        )
    if any(s.get("sequence_parallel_size", 1) > 1 for s in recipe.stages) and (
        backend != "zero3" or recipe.evaluations
    ):
        raise ValueError(
            "Sequence-parallel SFT requires ZeRO-3 with no evaluation workloads"
        )
    if backend != "zero3" and any(
        stage.get("packing") == "best_fit"
        or stage.get("overlap_comm")
        or stage.get("coalesce_grad_reduction")
        or "gradient_communication_dtype" in stage
        or stage.get("native_causal_fa4")
        or stage.get("native_sink_fa4")
        or stage.get("compile_rotary")
        or stage.get("fused_pointwise")
        or stage.get("fused_loss_chunk_multiplier", 1) != 1
        or stage.get("persistent_parameter_elements")
        for stage in recipe.stages
    ):
        raise ValueError(
            "The selected distributed packing or SFT kernel settings require ZeRO-3"
        )
    if (stage_weights_only or recipe.weights_only) and (
        backend != "zero3" or any(stage["kind"] != "sft" for stage in recipe.stages)
    ):
        raise ValueError("--stage-weights-only requires a ZeRO-3 SFT-only recipe")
    if optimizer_placement not in {"cpu", "hybrid", "gpu"}:
        raise ValueError(f"Unknown optimizer placement: {optimizer_placement}")
    if optimizer_placement == "hybrid" and (
        backend != "zero3" or any(stage["kind"] != "sft" for stage in recipe.stages)
    ):
        raise ValueError("Hybrid optimizer placement requires a ZeRO-3 SFT-only recipe")
    if optimizer_placement == "gpu" and backend != "zero3":
        raise ValueError("GPU optimizer placement requires the ZeRO-3 backend")
    if backend == "single":
        if any(
            stage.get("rollout_backend") == "gathered_transformers"
            for stage in recipe.stages
        ):
            raise ValueError("gathered_transformers requires the ZeRO-3 backend")
        return
    if backend != "zero3":
        raise ValueError(f"Unknown post-training backend: {backend}")
    if recipe.model["lora"] is not None:
        raise ValueError(
            "ZeRO-3 requires full fine-tuning with model.lora omitted or null"
        )
    for stage in recipe.stages:
        if stage.get("rollout_backend", "transformers") not in (
            "transformers",
            "gathered_transformers",
        ):
            raise ValueError(
                "ZeRO-3 requires rollout_backend: transformers or gathered_transformers"
            )
        if stage["name"] == "zero-shards":
            raise ValueError("zero-shards is reserved for DeepSpeed checkpoints")
