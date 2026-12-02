"""Stream GPT-OSS checkpoints between MXFP4, BF16 Hugging Face, and ZeRO-3."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import (
    Apertus1p5TextForCausalLM,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    GptOssForCausalLM,
    LlamaForCausalLM,
)

from .lora import base_identity, checkpoint_file
from .recipe import new_directory, read_json, write_json


class TensorFiles:
    def __init__(self, path, config):
        self.path = Path(path)
        name = getattr(config, "transformers_weights", None) or "model.safetensors"
        if name == "model.safetensors" and not (self.path / name).is_file():
            name += ".index.json"
        name = checkpoint_file(
            self.path, name, (".safetensors", ".safetensors.index.json")
        )
        if name.suffix == ".json":
            self.index = {
                key: checkpoint_file(self.path, shard, (".safetensors",))
                for key, shard in read_json(self.path / name)["weight_map"].items()
            }
        else:
            with safe_open(self.path / name, framework="pt") as shard:
                self.index = dict.fromkeys(shard.keys(), name)

    def read(self, *keys):
        with ExitStack() as stack:
            shards = {
                name: stack.enter_context(safe_open(self.path / name, framework="pt"))
                for name in {self.index[key] for key in keys}
            }
            return [shards[self.index[key]].get_tensor(key) for key in keys]


def read_config(path, *, quantized=False):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    quantization = getattr(config, "quantization_config", None)
    supported = {"gpt_oss"} if quantized else {"gpt_oss", "apertus1p5_text", "llama"}
    if config.model_type not in supported or (
        (quantization or {}).get("quant_method") != "mxfp4"
        if quantized
        else quantization is not None
    ):
        if quantized:
            raise ValueError("Expected a local MXFP4 GPT-OSS checkpoint")
        raise ValueError(
            "Expected a local BF16 GPT-OSS, Apertus text, or Llama checkpoint"
        )
    return config


def parameter_aliases(model):
    by_parameter = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        by_parameter[parameter].append(name)
    return by_parameter.items()


def checkpoint_tensors(model):
    yield from parameter_aliases(model)
    persistent = model.state_dict(keep_vars=True)
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if name in persistent:
            yield buffer, [name]


def layout(model, files, *, quantized=False):
    consumed = set()
    entries = []
    for parameter, aliases in checkpoint_tensors(model):
        available = [name for name in aliases if name in files.index]
        if not available and quantized and len(aliases) == 1:
            if aliases[0].endswith((".experts.gate_up_proj", ".experts.down_proj")):
                available = [aliases[0] + suffix for suffix in ("_blocks", "_scales")]
        if not available or any(name not in files.index for name in available):
            raise ValueError(f"Missing checkpoint tensor for {aliases}")
        consumed.update(available)
        entries.append((parameter, available))
    if extra := files.index.keys() - consumed:
        raise ValueError(f"Unexpected checkpoint tensors: {sorted(extra)}")
    return entries


def read_parameter(files, names, shape, dtype=torch.bfloat16):
    values = files.read(*names)
    if names[0].endswith("_blocks"):
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors

        blocks, scales = values
        if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8:
            raise ValueError(f"Invalid MXFP4 dtype for {names}")
        value = convert_moe_packed_tensors(blocks, scales, rows_per_chunk=131072)
    else:
        value = values[0]
        if any(not torch.equal(value, alias) for alias in values[1:]):
            raise ValueError(f"Conflicting tied checkpoint tensors: {names}")
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(
            f"{names[0]} has {value.shape}/{value.dtype}, expected {shape}/{dtype}"
        )
    return value


class TensorWriter:
    """Write standard Hugging Face shards with one live tensor per file."""

    def __init__(self, path, count):
        self.path = path
        self.count = count
        self.index = {}
        self.total = 0

    def add(self, name, tensor):
        index = len(self.index) + 1
        shard = f"model-{index:05d}-of-{self.count:05d}.safetensors"
        save_file(
            {name: tensor.contiguous()}, self.path / shard, metadata={"format": "pt"}
        )
        self.total += tensor.numel() * tensor.element_size()
        self.index[name] = shard

    def finish(self):
        if len(self.index) != self.count:
            raise ValueError("Checkpoint tensor count changed during export")
        write_json(
            self.path / "model.safetensors.index.json",
            {"metadata": {"total_size": self.total}, "weight_map": self.index},
        )


def write_weights(path, tensors, count):
    writer = TensorWriter(path, count)
    for name, tensor in tensors:
        writer.add(name, tensor)
        del tensor
    writer.finish()


def save_sidecars(path, config, tokenizer, generation):
    config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    generation.save_pretrained(path)


def prepare(source, out):
    config = read_config(source, quantized=True)
    files = TensorFiles(source, config)
    source_digest = base_identity(source)
    del config.quantization_config
    config.transformers_weights = None
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    entries = layout(model, files, quantized=True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    generation = GenerationConfig.from_pretrained(source, local_files_only=True)

    def tensors():
        for parameter, names in entries:
            name = names[0].removesuffix("_blocks")
            yield name, read_parameter(files, names, parameter.shape, parameter.dtype)

    with new_directory(out) as staging:
        write_weights(staging, tensors(), len(entries))
        save_sidecars(staging, config, tokenizer, generation)
        write_json(
            staging / "conversion.json",
            {
                "source": source_digest,
                "output": base_identity(staging),
            },
        )


def construct_sharded_model(config):
    if config.model_type == "gpt_oss":
        return GptOssForCausalLM._from_config(
            config,
            dtype=torch.bfloat16,
            experts_implementation="grouped_mm",
            attn_implementation="eager",
        )
    family = (
        LlamaForCausalLM if config.model_type == "llama" else Apertus1p5TextForCausalLM
    )
    return family._from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")


def load_sharded(path, config_dict, *, mesh, activation_checkpointing):
    import deepspeed
    from deepspeed.runtime.zero.partition_parameters import DeepSpeedTensorOverride
    from transformers.initialization import no_init_weights
    from transformers.modeling_utils import set_zero3_state

    config = read_config(path)
    files = TensorFiles(path, config)
    config.transformers_weights = None
    # Import the decorated GPT-OSS classes before ZeRO patches module constructors.
    # Preserve explicit FP32 tensors, including the YaRN rotary frequencies.
    with (
        no_init_weights(),
        deepspeed.zero.Init(
            config_dict_or_path=config_dict,
            tensor_overrides=[DeepSpeedTensorOverride.device],
        ),
    ):
        with set_zero3_state():
            model = construct_sharded_model(config)
    with torch.no_grad():
        for parameter, names in layout(model, files):
            if not isinstance(parameter, torch.nn.Parameter):
                buffer = mesh.root(
                    read_parameter, files, names, parameter.shape, parameter.dtype
                )
                parameter.copy_(buffer)
                continue
            value = None

            def read_on_root():
                nonlocal value
                value = read_parameter(files, names, parameter.ds_shape)

            mesh.root(read_on_root)
            with deepspeed.zero.GatheredParameters(parameter, modifier_rank=0):
                if mesh.rank == 0:
                    parameter.copy_(value)
            value = None
    if (Path(path) / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(
            path, local_files_only=True
        )
    if activation_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.out)
