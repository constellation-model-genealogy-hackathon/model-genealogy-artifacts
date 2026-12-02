"""Text-only checkpoint extraction, source parity, and blind exports."""

import errno
import hashlib
import json
import os
import shutil
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import (
    Apertus1p5Config,
    Apertus1p5TextConfig,
    Apertus1p5TextForCausalLM,
    GenerationConfig,
)
from transformers.models.apertus1p5.modeling_apertus1p5 import (
    Apertus1p5ForConditionalGeneration,
)

from .attention import register_packed_attention
from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import load_recipe_tokenizer

TEXT_PREFIX = "model.language_model."
HEAD = "lm_head.weight"


def source_weight_map(source):
    index = source / "model.safetensors.index.json"
    if index.is_file():
        return read_json(index)["weight_map"]
    with safe_open(source / "model.safetensors", framework="pt") as shard:
        return dict.fromkeys(shard.keys(), "model.safetensors")


def text_weight_key(key):
    if key.startswith(TEXT_PREFIX):
        return "model." + key.removeprefix(TEXT_PREFIX)
    return key


def text_weight_map(source):
    return {
        text_weight_key(key): (key, filename)
        for key, filename in source_weight_map(source).items()
        if key == HEAD or key.startswith(TEXT_PREFIX)
    }


def extract_text(source, out, tokenizer, provenance=None):
    source = Path(source)
    config = Apertus1p5Config.from_pretrained(source, local_files_only=True).text_config
    config.architectures = ["Apertus1p5TextForCausalLM"]
    with init_empty_weights():
        expected = set(Apertus1p5TextForCausalLM(config).state_dict())
    mapping = text_weight_map(source)
    optional_tied = {HEAD} if config.tie_word_embeddings else set()
    if (expected - mapping.keys()) - optional_tied or mapping.keys() - expected:
        raise ValueError(
            "Text checkpoint key mismatch: "
            f"missing {sorted(expected - mapping.keys())}, "
            f"extra {sorted(mapping.keys() - expected)}"
        )
    grouped = defaultdict(dict)
    for target, (original, filename) in mapping.items():
        grouped[filename][original] = target
    with new_directory(out) as staging:
        config.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        generation = source / "generation_config.json"
        if generation.is_file():
            shutil.copyfile(generation, staging / generation.name)
        index = {}
        total_size = 0
        for number, (filename, keys) in enumerate(sorted(grouped.items()), start=1):
            name = f"model-{number:05d}-of-{len(grouped):05d}.safetensors"
            with safe_open(source / filename, framework="pt", device="cpu") as shard:
                tensors = {
                    target: shard.get_tensor(key) for key, target in keys.items()
                }
                save_file(tensors, staging / name, metadata={"format": "pt"})
                total_size += sum(tensor.nbytes for tensor in tensors.values())
            index.update(dict.fromkeys(tensors, name))
            del tensors
        write_json(
            staging / "model.safetensors.index.json",
            {
                "metadata": {"total_size": total_size},
                "weight_map": index,
            },
        )
        if provenance:
            write_json(
                staging / "source.json",
                {
                    "student": provenance,
                    "files": {
                        path.name: checksum(path) for path in public_files(staging)
                    },
                },
            )


def load_text(path, **kwargs):
    register_packed_attention(kwargs.get("attn_implementation"))
    model, info = Apertus1p5TextForCausalLM.from_pretrained(
        path, local_files_only=True, output_loading_info=True, **kwargs
    )
    if any(
        info.get(key)
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
    ):
        raise ValueError(f"Text checkpoint failed strict load: {info}")
    return model


def initialize_zero3_text(path, attention, *, defer_partitions=False):
    import deepspeed
    from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
    from deepspeed.runtime.zero.partition_parameters import (
        PartitionedParamStatus,
        ZeroParamStatus,
    )
    from transformers.initialization import no_init_weights
    from transformers.integrations import deepspeed_config, is_deepspeed_zero3_enabled
    from transformers.modeling_utils import set_zero3_state

    config = Apertus1p5TextConfig.from_pretrained(path, local_files_only=True)
    if (
        not is_deepspeed_zero3_enabled()
        or config.dtype != torch.bfloat16
        or config.tie_word_embeddings
    ):
        raise ValueError("Config-only construction requires untied BF16 ZeRO-3")
    register_packed_attention(attention)

    class DeferredPartitionInit(deepspeed.zero.Init):
        def _partition_param(
            self, param, buffer=None, has_been_updated=False, free_data=True
        ):
            partition = param.ds_tensor
            if (
                partition is not None
                and has_been_updated
                and partition.stride() == (0,)
            ):
                # Let DeepSpeed materialize any constructor-updated parameter
                # through its normal path before discarding the temporary value.
                param.ds_tensor = None
            elif (
                partition is None
                and not has_been_updated
                and free_data
                and param.ds_status == ZeroParamStatus.AVAILABLE
                and self.remote_device == OffloadDeviceEnum.cpu
                and self._partition_world_size(param) == 1
                and param.dtype == torch.bfloat16
                and param.ds_numel > 1
                and not param.ds_persist
                and not self.quantized_weights
                and not self.quantized_nontrainable_weights
            ):
                # The flat pinned buffer will replace this placeholder before
                # the checkpoint is copied. Preserve the normal ZeRO metadata.
                partition = torch.zeros(1, dtype=param.dtype, device="cpu").expand(
                    param.ds_numel
                )
                partition.ds_numel = param.ds_numel
                partition.status = PartitionedParamStatus.AVAILABLE
                partition.final_location = None
                param.ds_tensor = partition
                param.ds_numel_aligned = param.ds_numel
            return super()._partition_param(param, buffer, has_been_updated, free_data)

    init = DeferredPartitionInit if defer_partitions else deepspeed.zero.Init
    # The loader fills the parameter partitions. Construction still creates
    # the configuration-derived buffers.
    with (
        no_init_weights(),
        init(config_dict_or_path=deepspeed_config()),
        set_zero3_state(),
    ):
        return Apertus1p5TextForCausalLM._from_config(
            config, dtype=torch.bfloat16, attn_implementation=attention
        )


def safetensor_header_digest(path):
    """Hash the length prefix and JSON header without reading the tensor payload."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or size > os.fstat(stream.fileno()).st_size - 8:
            raise ValueError(f"Invalid safetensors header length: {path.name}")
        digest.update(prefix)
        while size:
            block = stream.read(min(size, 2**20))
            if not block:
                raise ValueError(f"Incomplete safetensors header: {path.name}")
            digest.update(block)
            size -= len(block)
    return digest


@torch.no_grad()
def load_zero3_text_partitions(
    model, path, *, expected_shard_hashes=None, write_partition=None
):
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    path = Path(path)
    groups = defaultdict(dict)
    entries = source_weight_map(path)
    state = model.state_dict(keep_vars=True)
    seen = set()
    for key, file in entries.items():
        target = text_weight_key(key)
        if target in seen or target not in state or Path(file).name != file:
            raise ValueError(f"Unexpected local checkpoint entry: {key} in {file}")
        seen.add(target)
        groups[file][key] = target
    if seen != state.keys():
        raise ValueError(f"Local checkpoint is missing tensors: {state.keys() - seen}")
    if (
        expected_shard_hashes is not None
        and groups.keys() != expected_shard_hashes.keys()
    ):
        raise ValueError("Local checkpoint index differs from the verified shard list")

    for filename, tensors in sorted(groups.items()):
        shard_path = path / filename
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != tensors.keys():
                raise ValueError(f"Local checkpoint index differs from {filename}")
            digest = (
                safetensor_header_digest(shard_path)
                if expected_shard_hashes is not None
                else None
            )
            # Follow physical file order and use the mapping as a copy source.
            for key in shard.offset_keys():
                value = shard.get_tensor(key)
                parameter = state[tensors[key]]
                partition = getattr(parameter, "ds_tensor", None)
                if partition is None:
                    if parameter.shape != value.shape or parameter.dtype != value.dtype:
                        raise ValueError(f"Local checkpoint buffer differs: {key}")
                    parameter.copy_(value)
                    copied = parameter
                else:
                    if (
                        parameter.ds_shape != value.shape
                        or partition.numel() != value.numel()
                        or partition.device.type != "cpu"
                        or partition.dtype != value.dtype
                        or parameter.ds_status
                        not in {
                            ZeroParamStatus.AVAILABLE,
                            ZeroParamStatus.NOT_AVAILABLE,
                        }
                    ):
                        raise ValueError(f"Local checkpoint partition differs: {key}")
                    if write_partition is None:
                        partition.view(value.shape).copy_(value)
                        if parameter.ds_status == ZeroParamStatus.AVAILABLE:
                            parameter.copy_(partition.view(value.shape))
                        copied = partition
                    else:
                        write_partition(parameter, value)
                        copied = value
                if digest is not None:
                    # Hash the bytes actually copied, in the same order as the file.
                    # Persistent buffers may be on CUDA, while the large partitions
                    # are already on the CPU.
                    payload = (
                        copied.detach().cpu().reshape(-1).view(torch.uint8).numpy()
                    )
                    digest.update(memoryview(payload))
            if (
                digest is not None
                and digest.hexdigest() != expected_shard_hashes[filename]
            ):
                raise ValueError(
                    f"Extracted text checkpoint checksum differs: {filename}"
                )
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(
            path, local_files_only=True
        )


def load_source_text_reference(source, device):
    source = Path(source)
    config = Apertus1p5Config.from_pretrained(source, local_files_only=True)
    config._attn_implementation = "eager"
    with init_empty_weights():
        model = Apertus1p5ForConditionalGeneration(config)

    # Its text forward never reads modality weights. Leave those modules on
    # meta and load the original text tensors under their upstream names.
    grouped = defaultdict(list)
    for key, name in source_weight_map(source).items():
        if key == HEAD or key.startswith(TEXT_PREFIX):
            grouped[name].append(key)
    language_weights = {}
    head = None
    for name, keys in grouped.items():
        with safe_open(source / name, framework="pt", device="cpu") as shard:
            for key in keys:
                tensor = shard.get_tensor(key)
                if key == HEAD:
                    head = tensor
                else:
                    language_weights[key.removeprefix(TEXT_PREFIX)] = tensor
    language = model.model.language_model
    language.load_state_dict(language_weights, strict=True, assign=True)
    if head is None:
        if not config.text_config.tie_word_embeddings:
            raise ValueError("Source snapshot is missing the language model head")
        head = language.get_input_embeddings().weight
    model.lm_head.load_state_dict({"weight": head}, strict=True, assign=True)
    language.to(device)
    model.lm_head.to(device)
    return model.eval()


@torch.inference_mode()
def source_parity(source, text_path, tokenizer, device):
    prompts = [
        "What is the sum of 17 and 25?",
        "Erkläre kurz, weshalb der Himmel blau erscheint.",
        "Answer 'blue'.\n\nUse a single word.",
    ]
    inputs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=False,
        ).to(device)
        for prompt in prompts
    ]
    source_model = load_source_text_reference(source, device)
    references = [
        source_model(input_ids=ids, use_cache=False).logits.cpu() for ids in inputs
    ]
    del source_model
    text_model = (
        load_text(text_path, dtype="auto", attn_implementation="eager")
        .to(device)
        .eval()
    )
    max_diff = 0.0
    for ids, official in zip(inputs, references, strict=True):
        extracted = text_model(input_ids=ids, use_cache=False).logits.cpu()
        torch.testing.assert_close(extracted, official, rtol=0, atol=0)
        max_diff = max(max_diff, (extracted - official).abs().max().item())
    return {"prompts": len(prompts), "max_absolute_logit_difference": max_diff}


def ancestry(config, model_id, dataset):
    weights = defaultdict(int)
    domains = set()
    for cell in dataset["cells"] if dataset else ():
        teacher = cell["teacher"]
        domains.add(cell["domain"])
        if teacher != "independent":
            actual = config["teachers"][teacher]["model"]
            weights[actual] += cell["realized_assistant_tokens"]
    label = {
        "model_id": model_id,
        "teachers": [{"model_id": name, "teachers": []} for name in sorted(weights)],
    }
    if weights:
        label["teacher_weights"] = [
            weights[name] / sum(weights.values()) for name in sorted(weights)
        ]
    if domains:
        label["data_type"] = "+".join(sorted(domains))
    return label


def save_delivery_weights(model, tokenizer, output, state, dtype):
    model.config.use_cache = True
    model.config.dtype = dtype
    state = {
        name: tensor.to(dtype) if tensor.is_floating_point() else tensor
        for name, tensor in sorted(state.items())
    }
    model.save_pretrained(output, state_dict=state, max_shard_size="5GB")
    config_path = Path(output) / "config.json"
    config = read_json(config_path)
    config["architectures"] = ["Apertus1p5TextForCausalLM"]
    write_json(config_path, config)
    tokenizer.save_pretrained(output)


def save_streamed_delivery_weights(
    model, tokenizer, output, tensors, *, shard_bytes=2**30
):
    """Write already-canonical text weights with bounded CPU staging."""
    model.config.use_cache = True
    model.config.dtype = torch.bfloat16
    model.config.architectures = ["Apertus1p5TextForCausalLM"]
    model.config.save_pretrained(output)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(output)
    tokenizer.save_pretrained(output)

    shards = []
    pending = {}
    pending_bytes = total_bytes = 0

    def flush():
        path = output / f"part-{len(shards) + 1:05d}.safetensors"
        save_file(pending, path, metadata={"format": "pt"})
        shards.append((path, tuple(pending)))
        pending.clear()

    for name, tensor in tensors:
        if pending and pending_bytes + tensor.nbytes > shard_bytes:
            flush()
            pending_bytes = 0
        pending[name] = tensor
        pending_bytes += tensor.nbytes
        total_bytes += tensor.nbytes
    if pending:
        flush()
    if len(shards) == 1:
        shards[0][0].rename(output / "model.safetensors")
        return
    weight_map = {}
    for index, (part, names) in enumerate(shards, start=1):
        name = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        part.rename(output / name)
        weight_map.update(dict.fromkeys(names, name))
    write_json(
        output / "model.safetensors.index.json",
        {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
    )


def public_files(checkpoint, *, include_tokenizer=True):
    filenames = {"config.json", "generation_config.json"}
    if include_tokenizer:
        filenames.update(
            {
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "chat_template.jinja",
            }
        )
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        filenames.add(index.name)
        filenames.update(read_json(index)["weight_map"].values())
    else:
        filenames.add("model.safetensors")
    for name in sorted(filenames):
        if Path(name).name != name:
            raise ValueError(f"Invalid checkpoint filename {name}")
        path = checkpoint / name
        if not path.is_file() and name in {
            "generation_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        }:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        yield path


def stage_export_file(source, target, *, disposable):
    if disposable and source.suffix == ".safetensors" and not source.is_symlink():
        try:
            os.link(source, target)
            return
        except OSError as error:
            if error.errno not in (
                errno.EXDEV,
                errno.EOPNOTSUPP,
                errno.EPERM,
                errno.EMLINK,
            ):
                raise
    shutil.copyfile(source, target)


def export_blind(
    config,
    digest,
    name,
    checkpoint,
    dataset,
    delivery,
    registry,
    *,
    disposable_checkpoint=False,
):
    """Each invocation reserves one stable blind ID in a private registry."""
    from filelock import FileLock

    recipe = config["recipes"][name]
    if recipe["split"] == "evaluation":
        raise ValueError("Evaluation data has no model export")
    registry, delivery = Path(registry).resolve(), Path(delivery).resolve()
    if (
        registry == delivery
        or registry.is_relative_to(delivery)
        or delivery.is_relative_to(registry)
    ):
        raise ValueError("Delivery and organizer registry need disjoint directories")
    checkpoint = Path(checkpoint)
    files = list(public_files(checkpoint))
    config_bytes = (checkpoint / "config.json").read_bytes()
    raw = json.loads(config_bytes)
    if raw["model_type"] != "apertus1p5_text":
        raise ValueError("Expected a full Apertus text checkpoint")
    hashes = {
        path.name: (
            hashlib.sha256(config_bytes).hexdigest()
            if path.name == "config.json"
            else checksum(path)
        )
        for path in files
    }
    signature = identity(list(hashes.items()))
    registry.mkdir(parents=True, exist_ok=True, mode=0o700)
    if registry.stat().st_mode & 0o077:
        raise ValueError("Organizer registry must have mode 0700")
    key = identity([digest, name])
    with FileLock(registry / "exports.lock"):
        private = registry / "exports.json"
        records = read_json(private) if private.exists() else {}
        record = records.get(key)
        if record is None:
            model_id = "model-" + uuid.uuid4().hex
            record = {
                "blind_id": model_id,
                "signature": signature,
                "recipe": name,
                "recipe_sha256": digest,
                "split": recipe["split"],
                "label": ancestry(config, model_id, dataset),
            }
            records[key] = record
            pending = registry / ".exports.pending"
            write_json(pending, records)
            os.replace(pending, private)
        elif record["signature"] != signature:
            raise ValueError(
                "A different checkpoint already has this recipe's blind ID"
            )
        model_id = record["blind_id"]
        answers = {
            rec["blind_id"]: rec["label"]
            for rec in records.values()
            if rec["split"] == "held_out"
        }
        pending = registry / ".held-out-answers.pending"
        write_json(pending, answers)
        os.replace(pending, registry / "held-out-answers.json")
        raw.pop("model_ancestry", None)
        raw.pop("_name_or_path", None)
        raw.pop("name_or_path", None)
        if recipe["split"] == "development":
            raw["model_ancestry"] = record["label"]
        target = delivery / model_id
        if target.exists():
            if {path.name for path in target.iterdir()} != hashes.keys():
                raise ValueError("Existing blind export contains unexpected files")
            if read_json(target / "config.json") != raw or any(
                checksum(target / filename) != expected
                for filename, expected in hashes.items()
                if filename != "config.json"
            ):
                raise ValueError("Existing blind export differs from expected files")
            return target
        with new_directory(target) as staging:
            for source in files:
                if source.name == "config.json":
                    continue
                stage_export_file(
                    source, staging / source.name, disposable=disposable_checkpoint
                )
            write_json(staging / "config.json", raw)
        return target


def verify_source(source, config):
    source = Path(source)
    for name, expected in config["student"]["source_files"].items():
        path = source / name
        if len(expected) == 64:
            actual = checksum(path)
        else:
            blob = path.read_bytes()
            actual = hashlib.sha1(
                b"blob " + str(len(blob)).encode() + b"\0" + blob
            ).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Source snapshot does not match the pinned checkpoint: {name}"
            )


def checkpoint_receipt(checkpoint, config, files):
    receipt = read_json(checkpoint / "source.json")
    if receipt["student"] != config["student"]:
        raise ValueError("The extracted text checkpoint uses a different source")
    if set(receipt["files"]) != {path.name for path in files}:
        raise ValueError("Extracted text checkpoint file list differs from the receipt")
    return receipt


def prepare_verified_partition_load(checkpoint, config):
    """Verify checkpoint controls and return shard hashes before model setup."""
    checkpoint = Path(checkpoint)
    files = list(public_files(checkpoint))
    receipt = checkpoint_receipt(checkpoint, config, files)
    shards = {}
    for path in files:
        expected = receipt["files"][path.name]
        if path.suffix == ".safetensors":
            shards[path.name] = expected
        elif checksum(path) != expected:
            raise ValueError(f"Extracted text checkpoint checksum differs: {path.name}")
    return identity(receipt), shards


def checkpoint_fingerprint(
    checkpoint, config, official, *, workers=1, include_tokenizer=True
):
    checkpoint = Path(checkpoint)
    files = list(public_files(checkpoint, include_tokenizer=include_tokenizer))
    receipt = checkpoint_receipt(checkpoint, config, files) if official else None
    if workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(files))) as pool:
            hashes = list(pool.map(checksum, files))
    else:
        hashes = [checksum(path) for path in files]
    actual = {path.name: digest for path, digest in zip(files, hashes, strict=True)}
    if not official:
        return identity(actual)
    for name, digest in actual.items():
        if digest != receipt["files"][name]:
            raise ValueError(f"Extracted text checkpoint checksum differs: {name}")
    return identity(receipt)


def extract_command(args, config):
    verify_source(args.source_snapshot, config)
    tokenizer, _ = load_recipe_tokenizer(config, args.tokenizer_cache)
    extract_text(Path(args.source_snapshot), args.out, tokenizer, config["student"])
