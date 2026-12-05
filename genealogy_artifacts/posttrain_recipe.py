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
            "replica_urls",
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
    "rollout_decode": "transformers",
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
        COMMON.keys()
        | {"evaluate_at", "export_at"}
        | (
            RL.keys()
            | {
                "rollout_sliding_attention",
                "rollout_group_shard_size",
                "rollout_session_batch_size",
                "rollout_response_quantum",
                "score_pack_tokens",
                "score_pack_actions",
                "sync_first_checkpoint",
                "rl_gradient_reduction",
                "rl_host_gradient_cache_bytes",
                "score_best_fit",
                "score_weight_cache_bytes",
                "compile_policy_loss",
                "fused_global_backward",
                "rollout_prompt_lookup_tokens",
                "rollout_lookup_backend",
                "rollout_lookup_rows",
                "rollout_prefix_batches",
                "rollout_bucket_prefill",
                "rollout_prefill_chunk_tokens",
                "zero3_cpu_parameter_shards",
                "zero3_overlap_comm",
                "rollout_fused_pointwise",
                "rollout_refill_sessions",
                "rollout_slice_to_shortest",
                "rollout_action_format",
                "rollout_vllm_url",
                "rollout_vllm_tensor_parallel_size",
                "rollout_pipeline_weight_sync",
                "rollout_dynamic_groups",
                "rollout_tensor_parallel_size",
                "rollout_expert_parallel_size",
                "rollout_hierarchical_weights",
            }
            if rl
            else {"batch_sizes", "final_draw_targets"}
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
    if "rl_gradient_reduction" in step and step["rl_gradient_reduction"] not in (
        "fp32_reduce_scatter",
        "bf16_exchange_fp32_sum",
        "hierarchical_bf16_exchange_fp32_sum",
    ):
        raise ValueError("Unknown RL gradient reduction")
    if "rl_host_gradient_cache_bytes" in step:
        integer(step["rl_host_gradient_cache_bytes"], "rl_host_gradient_cache_bytes")
        if step.get("rl_gradient_reduction") != "bf16_exchange_fp32_sum":
            raise ValueError(
                "Host gradient caching requires BF16 exchange with FP32 owner sums"
            )
    if "final_draw_targets" in step:
        limits = step["final_draw_targets"]
        if not isinstance(limits, dict) or limits.keys() - mix.keys():
            raise ValueError("final_draw_targets must name SFT sources in the stage")
        for limit in limits.values():
            integer(limit, "final_draw_targets")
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
        if step["rollout_decode"] not in {
            "transformers",
            "cuda_graph",
            "cuda_graph_pipelined",
            "vllm",
        }:
            raise ValueError("Unknown rollout_decode")
        paged = step["rollout_backend"] == "vllm_envscaler"
        if paged != (step["rollout_decode"] == "vllm") or paged != (
            "rollout_vllm_url" in step
        ):
            raise ValueError(
                "Colocated vLLM rollout requires its backend, decoder and URL together"
            )
        if "rollout_pipeline_weight_sync" in step and (
            not paged or type(step["rollout_pipeline_weight_sync"]) is not bool
        ):
            raise ValueError(
                "Pipelined weight sync requires a boolean and the vLLM backend"
            )
        if "rollout_dynamic_groups" in step:
            if not paged or type(step["rollout_dynamic_groups"]) is not bool:
                raise ValueError(
                    "Dynamic prompt groups require a boolean and the vLLM backend"
                )
        if "rollout_expert_parallel_size" in step:
            integer(
                step["rollout_expert_parallel_size"],
                "rollout_expert_parallel_size",
                minimum=2,
            )
            if step["rollout_backend"] != "expert_parallel_envscaler":
                raise ValueError(
                    "Native EP replica size requires expert_parallel_envscaler"
                )
        if "rollout_tensor_parallel_size" in step:
            integer(
                step["rollout_tensor_parallel_size"],
                "rollout_tensor_parallel_size",
                minimum=2,
            )
            if step["rollout_backend"] != "tensor_parallel_envscaler":
                raise ValueError(
                    "Native TP replica size requires tensor_parallel_envscaler"
                )
        if "rollout_hierarchical_weights" in step and (
            type(step["rollout_hierarchical_weights"]) is not bool
            or step["rollout_hierarchical_weights"]
            and "rollout_tensor_parallel_size" not in step
        ):
            raise ValueError(
                "Hierarchical weights require an explicit native TP replica size"
            )
        if "rollout_vllm_tensor_parallel_size" in step:
            integer(
                step["rollout_vllm_tensor_parallel_size"],
                "rollout_vllm_tensor_parallel_size",
            )
            if not paged:
                raise ValueError("Expected a positive TP size for colocated vLLM")
        if paged:
            url = urlsplit(step["rollout_vllm_url"])
            if (
                url.scheme != "http"
                or url.hostname != "127.0.0.1"
                or not url.port
                or url.username
                or url.password
                or url.path.strip("/")
                or url.query
                or url.fragment
            ):
                raise ValueError("Colocated inference requires a loopback HTTP origin")
            if step.get("rollout_action_format") != "gemma_native_dialogue":
                raise ValueError("Colocated Gemma inference requires native dialogue")
            if any(
                k in step
                for k in (
                    "rollout_sliding_attention",
                    "rollout_response_quantum",
                    "rollout_prefix_batches",
                    "rollout_bucket_prefill",
                    "rollout_prefill_chunk_tokens",
                    "rollout_prompt_lookup_tokens",
                    "rollout_fused_pointwise",
                    "rollout_refill_sessions",
                )
            ):
                raise ValueError(
                    "Torch graph options do not configure the colocated vLLM engine"
                )
        if step["rollout_decode"] in ("cuda_graph", "cuda_graph_pipelined") and step[
            "rollout_backend"
        ] not in {
            "replicated_envscaler",
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
        }:
            raise ValueError("CUDA graph decoding requires replicated_envscaler")
        if step["rollout_backend"] in {
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
        } and (
            step["rollout_decode"] == "transformers"
            or step.get("rollout_lookup_backend", "batched") != "batched"
        ):
            raise ValueError(
                "Sharded rollout requires graph decode and batched verification"
            )
        if "rollout_group_shard_size" in step:
            shard_size = step["rollout_group_shard_size"]
            integer(shard_size, "rollout_group_shard_size")
            if (
                step["rollout_backend"] != "replicated_envscaler"
                and not paged
                and "rollout_tensor_parallel_size" not in step
                and "rollout_expert_parallel_size" not in step
            ) or step["samples_per_prompt"] % shard_size:
                raise ValueError(
                    "Rollout group shard size must divide replicated samples per prompt"
                )
        if "rollout_session_batch_size" in step:
            sessions = step["rollout_session_batch_size"]
            integer(sessions, "rollout_session_batch_size")
            if step["rollout_backend"] not in {
                "replicated_envscaler",
                "expert_parallel_envscaler",
                "tensor_parallel_envscaler",
            } or sessions < min(
                step["rollout_batch_size"], step["agent_rollout_batch_size"]
            ):
                raise ValueError(
                    "A replicated native session batch must cover its decode batch"
                )
        if "rollout_prefill_chunk_tokens" in step:
            integer(
                step["rollout_prefill_chunk_tokens"], "rollout_prefill_chunk_tokens"
            )
            if step["rollout_decode"] not in {"cuda_graph", "cuda_graph_pipelined"}:
                raise ValueError("Prefill chunk sizing requires CUDA graph rollout")
        if "rollout_prefix_batches" in step:
            integer(step["rollout_prefix_batches"], "rollout_prefix_batches")
            if step["rollout_decode"] == "transformers":
                raise ValueError("Multiple prefix batches require CUDA graph rollout")
        if "rollout_lookup_rows" in step:
            integer(step["rollout_lookup_rows"], "rollout_lookup_rows")
            if step.get("rollout_lookup_backend") != "batched":
                raise ValueError(
                    "Multi-row prompt lookup requires batched verification"
                )
        if (
            "zero3_overlap_comm" in step
            and type(step["zero3_overlap_comm"]) is not bool
        ):
            raise ValueError("zero3_overlap_comm must be a boolean")
        if "zero3_cpu_parameter_shards" in step:
            if type(step["zero3_cpu_parameter_shards"]) is not bool:
                raise ValueError("zero3_cpu_parameter_shards must be a boolean")
            if (
                step["zero3_cpu_parameter_shards"]
                and step["rollout_backend"]
                in {"expert_parallel_envscaler", "tensor_parallel_envscaler"}
                and "rollout_tensor_parallel_size" not in step
                and "rollout_expert_parallel_size" not in step
            ):
                raise ValueError(
                    "Sharded rollout requires device-resident parameter partitions"
                )
        if (
            "compile_policy_loss" in step
            and type(step["compile_policy_loss"]) is not bool
        ):
            raise ValueError("compile_policy_loss must be a boolean")
        if "fused_global_backward" in step:
            if type(step["fused_global_backward"]) is not bool:
                raise ValueError("fused_global_backward must be a boolean")
            if step["fused_global_backward"] and step["logprob_backend"] != "packed":
                raise ValueError("Fused global backward requires packed policy scoring")
        if "rollout_fused_pointwise" in step:
            if type(step["rollout_fused_pointwise"]) is not bool:
                raise ValueError("rollout_fused_pointwise must be a boolean")
            if step["rollout_fused_pointwise"] and step["rollout_backend"] not in {
                "replicated_envscaler",
                "tensor_parallel_envscaler",
            }:
                raise ValueError(
                    "Fused pointwise rollout requires a gathered EnvScaler replica"
                )
        if "rollout_slice_to_shortest" in step:
            if type(step["rollout_slice_to_shortest"]) is not bool:
                raise ValueError("rollout_slice_to_shortest must be a boolean")
            if (
                step["rollout_slice_to_shortest"]
                and "rollout_response_quantum" not in step
            ):
                raise ValueError(
                    "Batching different response limits requires sliced decode"
                )
        if "rollout_refill_sessions" in step:
            if type(step["rollout_refill_sessions"]) is not bool:
                raise ValueError("rollout_refill_sessions must be a boolean")
            if step["rollout_refill_sessions"] and (
                step["rollout_decode"] != "cuda_graph_pipelined"
                or "rollout_response_quantum" not in step
                or "rollout_session_batch_size" not in step
            ):
                raise ValueError(
                    "Session refill requires pipelined slices and a session batch size"
                )
        if "rollout_bucket_prefill" in step:
            if type(step["rollout_bucket_prefill"]) is not bool:
                raise ValueError("rollout_bucket_prefill must be a boolean")
            if (
                step["rollout_bucket_prefill"]
                and step["rollout_decode"] == "transformers"
            ):
                raise ValueError("Bucketed prefill requires CUDA graph rollout")
        if "rollout_response_quantum" in step:
            integer(step["rollout_response_quantum"], "rollout_response_quantum")
            if (
                step["rollout_decode"] != "cuda_graph_pipelined"
                or step["rollout_response_quantum"] > step["max_new_tokens"]
            ):
                raise ValueError(
                    "Response quantum requires pipelined decode within the token cap"
                )
        if "rollout_prompt_lookup_tokens" in step:
            integer(
                step["rollout_prompt_lookup_tokens"], "rollout_prompt_lookup_tokens"
            )
            if step["rollout_decode"] == "transformers":
                raise ValueError("Tail prompt lookup requires CUDA graph rollout")
        if "rollout_lookup_backend" in step and (
            "rollout_prompt_lookup_tokens" not in step
            or step["rollout_lookup_backend"] not in ("transformers", "batched")
        ):
            raise ValueError("A lookup backend requires an enabled prompt-lookup width")
        if step.get("rollout_action_format") in ("gemma_native_tool_turn", "gemma_native_tool_turn_json") and step["rollout_backend"] not in (
            "replicated_envscaler",
            "tensor_parallel_envscaler",
        ):
            raise ValueError("Gemma native tool turns require replicated or tensor-parallel EnvScaler rollout")
        if step.get("rollout_action_format", "json") not in (
            "json",
            "apertus_closed_thought_json",
            "gemma_native_or_json",
            "gemma_native_tool_turn",
            "gemma_native_tool_turn_json",
            "gemma_native_dialogue",
        ):
            raise ValueError("Unknown EnvScaler rollout action format")
        if "rollout_sliding_attention" in step and (
            step["rollout_decode"] == "transformers"
            or step["rollout_sliding_attention"] not in ("grouped", "split")
        ):
            raise ValueError(
                "Rollout sliding attention requires grouped or split CUDA graph decode"
            )
        # Preserve the recipe digest for existing decoding settings.
        if step["rollout_decode"] == "transformers":
            del step["rollout_decode"]
        if step["logprob_backend"] not in ("dense", "selected", "packed"):
            raise ValueError("logprob_backend must be dense, selected or packed")
        if "sync_first_checkpoint" in step:
            if not isinstance(step["sync_first_checkpoint"], bool):
                raise ValueError("sync_first_checkpoint must be a boolean")
            if step["sync_first_checkpoint"] and 1 in step.get("export_at", ()):
                raise ValueError("The first synchronous native checkpoint cannot overlap an asynchronous portable export")
        if "score_weight_cache_bytes" in step:
            integer(step["score_weight_cache_bytes"], "score_weight_cache_bytes")
            if step["logprob_backend"] != "packed":
                raise ValueError("Caching scoring weights requires packed GRPO scoring")
        if "score_best_fit" in step and (
            type(step["score_best_fit"]) is not bool
            or step["logprob_backend"] != "packed"
        ):
            raise ValueError(
                "score_best_fit requires a boolean and packed GRPO scoring"
            )
        if "score_pack_actions" in step:
            integer(step["score_pack_actions"], "score_pack_actions")
            if not step.get("score_best_fit"):
                raise ValueError(
                    "score_pack_actions requires best-fit packed GRPO scoring"
                )
        if "score_pack_tokens" in step:
            integer(step["score_pack_tokens"], "score_pack_tokens", step["context"])
            if step["logprob_backend"] != "packed":
                raise ValueError("score_pack_tokens requires packed policy scoring")
        if step["rollout_backend"] not in (
            "transformers",
            "cached",
            "gathered_transformers",
            "replicated_envscaler",
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
            "vllm_envscaler",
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
        ("lora", "activation_checkpointing", "tokenizer", "replicated_initializer"),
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
    if type(model.get("replicated_initializer", False)) is not bool:
        raise ValueError("model.replicated_initializer must be boolean")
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
            replicas = source.get("replica_urls", [])
            if not isinstance(replicas, list) or any(
                not isinstance(url, str) for url in replicas
            ):
                raise ValueError(f"{name}.replica_urls must be a list of worker URLs")
            if replicas and "worker_sha256" not in source:
                raise ValueError(f"{name} needs a worker fingerprint for replicas")
            urls = [source["url"], *replicas]
            if len(set(urls)) != len(urls):
                raise ValueError(f"{name} has duplicate EnvScaler worker URLs")
            for endpoint in urls:
                url = urlsplit(endpoint)
                if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username:
                    raise ValueError(
                        f"{name}.url must refer to the local EnvScaler worker"
                    )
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


def validate_backend(recipe, backend, *, optimizer_placement="cpu"):
    if optimizer_placement not in {"cpu", "cpu_shared_grad", "hybrid"}:
        raise ValueError(f"Unknown optimizer placement: {optimizer_placement}")
    if optimizer_placement == "cpu_shared_grad" and backend != "zero3":
        raise ValueError("Shared CPU gradients require the ZeRO-3 backend")
    if optimizer_placement == "hybrid" and (
        backend != "zero3" or any(stage["kind"] != "sft" for stage in recipe.stages)
    ):
        raise ValueError("Hybrid optimizer placement requires a ZeRO-3 SFT-only recipe")
    if backend != "zero3" and any("rl_gradient_reduction" in s for s in recipe.stages):
        raise ValueError("RL gradient reduction requires the ZeRO-3 backend")
    if backend == "single":
        if recipe.model.get("replicated_initializer"):
            raise ValueError("A replicated initializer requires the ZeRO-3 backend")
        if any(stage.get("zero3_cpu_parameter_shards") for stage in recipe.stages):
            raise ValueError("CPU parameter shards require the ZeRO-3 backend")
        if any(stage.get("logprob_backend") == "packed" for stage in recipe.stages):
            raise ValueError("Packed GRPO scoring requires the ZeRO-3 backend")
        if any(
            stage.get("rollout_backend")
            in {
                "gathered_transformers",
                "replicated_envscaler",
                "expert_parallel_envscaler",
                "tensor_parallel_envscaler",
                "vllm_envscaler",
            }
            for stage in recipe.stages
        ):
            raise ValueError(
                "Gathering live rollout replicas requires the ZeRO-3 backend"
            )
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
            "replicated_envscaler",
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
            "vllm_envscaler",
        ):
            raise ValueError("Unsupported rollout_backend for ZeRO-3")
        if stage.get("rollout_backend") in {
            "replicated_envscaler",
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
            "vllm_envscaler",
        } and any(
            recipe.datasets[source]["kind"] != "envscaler" for source in stage["mix"]
        ):
            raise ValueError("replicated_envscaler requires EnvScaler training tasks")
        if stage["name"] == "zero-shards":
            raise ValueError("zero-shards is reserved for DeepSpeed checkpoints")
