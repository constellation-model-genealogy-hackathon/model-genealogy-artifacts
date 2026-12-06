"""Build a weights-only payload from a committed model export on node scratch."""

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from .posttrain_weights import checkpoint_tensors, construct_sharded_model
from .recipe import canonical, read_json


def model_schema(checkpoint):
    """Use the initializer's architecture, independently of the export's index."""
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device("meta"):
        if config.model_type in {
            "apertus1p5_text",
            "gpt_oss",
            "llama",
            "gemma4",
            "gemma4_text",
            "gemma4_unified",
            "gemma4_unified_text",
        }:
            model = construct_sharded_model(config)
        else:
            model = AutoModelForCausalLM.from_config(
                config, dtype=torch.bfloat16, attn_implementation="eager"
            )
    dtypes = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    return {
        aliases[0]: (dtypes[t.dtype], list(t.shape))
        for t, aliases in checkpoint_tensors(model)
    }


def export_shards(directory, schema):
    index = directory / "model.safetensors.index.json"
    if index.is_symlink():
        raise ValueError("Unexpected linked export index")
    mapping = read_json(index)["weight_map"]
    if mapping.keys() != schema.keys():
        raise ValueError("Export tensor names differ from the model")
    count = len(schema)
    expected = {
        f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)
    }
    if set(mapping.values()) != expected:
        raise ValueError("Unexpected export shard names")
    shards = {}
    for key, name in mapping.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular model shard")
        shards[path] = {key: schema[key]}
    return shards


def clean_shard(source, destination, schema, *, reuse_validated=False):
    """Keep validated tensor storage and rebuild the header without optional fields."""
    with source.open("rb") as src, safe_open(source, framework="pt") as tensors:
        size = int.from_bytes(src.read(8), "little")
        raw_header = src.read(size)
        header = json.loads(raw_header)
        keys = tensors.keys()
        if not keys or (schema is not None and set(keys) != schema.keys()):
            raise ValueError("Unexpected tensor names in a model shard")
        clean = {}
        for key in keys:
            tensor = tensors.get_slice(key)
            dtype, shape = tensor.get_dtype(), tensor.get_shape()
            if schema is not None and (dtype, shape) != schema[key]:
                raise ValueError("Model tensor dtype or shape differs from initializer")
            clean[key] = dict(
                dtype=dtype, shape=shape, data_offsets=header[key]["data_offsets"]
            )
        if reuse_validated and schema is not None and not source.is_symlink():
            # Match the entire serialized header, including padding. Checking the
            # parsed keys alone would permit hidden fields or duplicate JSON keys.
            native = json.dumps(
                clean, ensure_ascii=False, separators=(",", ":")
            ).encode()
            if raw_header == native + b" " * (-len(native) % 8):
                return source
        encoded = canonical(clean).encode()
        encoded += b" " * (-len(encoded) % 8)
        if shutil.disk_usage(destination.parent).free < source.stat().st_size:
            raise OSError("Insufficient node scratch for a sanitized checkpoint")
        with destination.open("xb") as dst:
            dst.write(len(encoded).to_bytes(8, "little"))
            dst.write(encoded)
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        return destination


def write_payload(shards, destination, *, reuse_validated=False):
    """Only these returned paths are eligible for upload, regardless of nearby files."""
    if not shards:
        raise ValueError("Empty model checkpoint")
    result = []
    for i, source in enumerate(sorted(shards), 1):
        path = Path(destination) / f"weights-{i:05d}.safetensors"
        result.append(
            clean_shard(source, path, shards[source], reuse_validated=reuse_validated)
        )
    return result
