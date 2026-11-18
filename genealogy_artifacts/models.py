"""Text-only checkpoint extraction, source parity, and blind exports."""

import hashlib
import os
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Apertus1p5Config, Apertus1p5TextForCausalLM
from transformers.models.apertus1p5.modeling_apertus1p5 import (
    Apertus1p5ForConditionalGeneration,
)

from .recipe import checksum, identity, new_directory, read_json, write_json
from .tokenization import load_recipe_tokenizer

TEXT_PREFIX = "model.language_model."
HEAD = "lm_head.weight"


def text_weight_map(source):
    index = source / "model.safetensors.index.json"
    if index.is_file():
        weights = read_json(index)["weight_map"]
    else:
        with safe_open(source / "model.safetensors", framework="pt") as shard:
            weights = dict.fromkeys(shard.keys(), "model.safetensors")
    return {
        ("model." + key.removeprefix(TEXT_PREFIX) if key != HEAD else key): (
            key,
            filename,
        )
        for key, filename in weights.items()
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


@torch.inference_mode()
def source_parity(source, text_path, tokenizer, device):
    source_model = (
        Apertus1p5ForConditionalGeneration.from_pretrained(
            source, dtype="auto", attn_implementation="eager", local_files_only=True
        )
        .to(device)
        .eval()
    )
    text_model = (
        load_text(text_path, dtype="auto", attn_implementation="eager")
        .to(device)
        .eval()
    )
    prompts = [
        "What is the sum of 17 and 25?",
        "Erkläre kurz, weshalb der Himmel blau erscheint.",
        "Answer 'blue'.\n\nUse a single word.",
    ]
    max_diff = 0.0
    for prompt in prompts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=False,
        ).to(device)
        official = source_model(input_ids=ids, use_cache=False).logits
        extracted = text_model(input_ids=ids, use_cache=False).logits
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


def public_files(checkpoint):
    filenames = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    }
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


def export_blind(config, digest, name, checkpoint, dataset, delivery, registry):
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
    signature = identity([(p.name, checksum(p)) for p in files])
    raw = read_json(checkpoint / "config.json")
    if raw["model_type"] != "apertus1p5_text":
        raise ValueError("Expected a full Apertus text checkpoint")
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
            if {path.name for path in target.iterdir()} != {
                path.name for path in files
            }:
                raise ValueError("Existing blind export contains unexpected files")
            if read_json(target / "config.json") != raw or any(
                checksum(target / source.name) != checksum(source)
                for source in files
                if source.name != "config.json"
            ):
                raise ValueError("Existing blind export differs from expected files")
            return target
        with new_directory(target) as staging:
            for source in files:
                if source.name == "config.json":
                    continue
                shutil.copyfile(source, staging / source.name)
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


def checkpoint_fingerprint(checkpoint, config, official):
    checkpoint = Path(checkpoint)
    if not official:
        return identity(
            {path.name: checksum(path) for path in public_files(checkpoint)}
        )
    receipt = read_json(checkpoint / "source.json")
    if receipt["student"] != config["student"]:
        raise ValueError("The extracted text checkpoint uses a different source")
    files = list(public_files(checkpoint))
    if set(receipt["files"]) != {path.name for path in files}:
        raise ValueError("Extracted text checkpoint file list differs from the receipt")
    # Each rank checks metadata. One rank streams the weights for byte verification.
    if int(os.environ.get("RANK", "0")) == 0:
        for path in files:
            if checksum(path) != receipt["files"][path.name]:
                raise ValueError(
                    f"Extracted text checkpoint checksum differs: {path.name}"
                )
    return identity(receipt)


def extract_command(args, config):
    verify_source(args.source_snapshot, config)
    tokenizer, _ = load_recipe_tokenizer(config, args.tokenizer_cache)
    extract_text(Path(args.source_snapshot), args.out, tokenizer, config["student"])
