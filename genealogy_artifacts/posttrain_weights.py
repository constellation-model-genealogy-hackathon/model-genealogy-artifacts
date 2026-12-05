"""Stream released and portable text checkpoints into BF16 ZeRO-3 partitions."""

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
    Gemma4ForCausalLM,
    Gemma4UnifiedForCausalLM,
    GenerationConfig,
    GptOssForCausalLM,
    LlamaForCausalLM,
)

from .lora import base_identity, checkpoint_file
from .recipe import new_directory, read_json, write_json

GEMMA_WRAPPERS = {
    "gemma4": ("model.vision_tower.", "model.embed_vision."),
    "gemma4_unified": (
        "model.vision_embedder.",
        "model.embed_vision.",
        "model.embed_audio.",
    ),
}
GEMMA_TEXT = {"gemma4_text", "gemma4_unified_text"}


class TensorFiles:
    def __init__(self, path, config):
        self.path = Path(path)
        self.model_type = config.model_type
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
    supported = (
        {"gpt_oss"}
        if quantized
        else {
            "gpt_oss",
            "apertus1p5_text",
            "llama",
            *GEMMA_WRAPPERS,
            *GEMMA_TEXT,
        }
    )
    if config.model_type not in supported or (
        (quantization or {}).get("quant_method") != "mxfp4"
        if quantized
        else quantization is not None
    ):
        if quantized:
            raise ValueError("Expected a local MXFP4 GPT-OSS checkpoint")
        raise ValueError(
            "Expected a local BF16 GPT-OSS, Apertus text, Llama or Gemma 4 checkpoint"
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
    ignored_prefixes = GEMMA_WRAPPERS.get(files.model_type, ())
    consumed = {name for name in files.index if name.startswith(ignored_prefixes)}
    entries = []
    for parameter, aliases in checkpoint_tensors(model):
        if ignored_prefixes:
            aliases = [
                "model.language_model." + name.removeprefix("model.")
                if name.startswith("model.")
                else name
                for name in aliases
            ]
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
        if any(
            alias.dtype != dtype or not torch.equal(value, alias)
            for alias in values[1:]
        ):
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
    config = config.get_text_config()
    family = {
        "llama": LlamaForCausalLM,
        "apertus1p5_text": Apertus1p5TextForCausalLM,
        "gemma4_unified_text": Gemma4UnifiedForCausalLM,
        "gemma4_text": Gemma4ForCausalLM,
    }[config.model_type]
    return family._from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")


@torch.no_grad()
def load_replicated_partitions(model, files):
    """Copy each rank's contiguous ZeRO slice from its host's verified checkpoint."""
    import torch.distributed as dist
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    for parameter, names in layout(model, files):
        if not isinstance(parameter, torch.nn.Parameter):
            parameter.copy_(
                read_parameter(files, names, parameter.shape, parameter.dtype)
            )
            continue
        group = parameter.ds_process_group
        rank, world = dist.get_rank(group), dist.get_world_size(group)
        width = (parameter.ds_numel + world - 1) // world
        partition = parameter.ds_tensor
        if (
            parameter.ds_status != ZeroParamStatus.NOT_AVAILABLE
            or parameter.ds_secondary_tensor is not None
            or partition is None
            or partition.shape != (width,)
            or partition.dtype != torch.bfloat16
            or parameter.dtype != partition.dtype
        ):
            raise ValueError(f"Unexpected ZeRO-3 initializer partition for {names}")
        source = read_parameter(files, names, parameter.ds_shape).view(-1)
        start = rank * width
        count = min(width, max(0, source.numel() - start))
        partition[:count].copy_(source[start : start + count])
        partition[count:].zero_()


def replicated_initializer_identity(path, mesh):
    """Hash each local copy once, concurrently, and agree on the run contract."""
    local = mesh.on_hosts(base_identity, path)
    expected = mesh.broadcast(local if mesh.rank == 0 else None)

    def verify():
        if local != expected:
            raise ValueError(
                f"Replicated initializer differs on host {mesh.host_index}"
            )

    mesh.on_hosts(verify)
    return expected


@torch.no_grad()
def load_frozen_evaluation_parent(path, device):
    config = read_config(path)
    if config.model_type not in {"gpt_oss", *GEMMA_TEXT}:
        return load_apertus_evaluation_parent(path, device)

    # Read the selected BF16 export with the same name/shape/tie checks as ZeRO.
    # Construct directly on the destination to avoid a second full host copy.
    from transformers.initialization import no_init_weights

    with torch.device(device), no_init_weights():
        model = construct_sharded_model(config)
    if config.model_type in GEMMA_TEXT:
        model.tie_weights()
        if (
            model.get_input_embeddings().weight
            is not model.get_output_embeddings().weight
        ):
            raise ValueError("Frozen Gemma parent requires tied embeddings")
    files = TensorFiles(path, config)
    for target, names in layout(model, files):
        target.copy_(read_parameter(files, names, target.shape, target.dtype))
    if (
        config.model_type in GEMMA_TEXT
        and (Path(path) / "generation_config.json").is_file()
    ):
        model.generation_config = GenerationConfig.from_pretrained(
            path, local_files_only=True
        )
    return model.requires_grad_(False).eval()


@torch.no_grad()
def load_apertus_evaluation_parent(path, device):
    """Restore the pinned parent in a separate BF16 SDPA evaluator."""
    if read_config(path).model_type != "apertus1p5_text":
        raise ValueError("Deferred parent evaluation requires an Apertus text policy")
    model = Apertus1p5TextForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    return model.requires_grad_(False).to(device).eval()


def load_sharded(
    path, config_dict, *, mesh, activation_checkpointing, replicated=False
):
    import deepspeed
    from deepspeed.runtime.zero.partition_parameters import DeepSpeedTensorOverride
    from transformers.initialization import no_init_weights
    from transformers.modeling_utils import set_zero3_state

    config = mesh.root(read_config, path)
    files = mesh.root(TensorFiles, path, config)
    init = deepspeed.zero.Init
    if replicated:
        files.path = Path(path)

        class ReplicatedCheckpointInit(deepspeed.zero.Init):
            def _zero_init_param(self, param):
                # Every partition is filled from the verified checkpoint before
                # forward. Broadcasting the temporary constructor values is redundant.
                self._convert_to_deepspeed_param(param)
                param.partition()

        init = ReplicatedCheckpointInit
    config.transformers_weights = None
    # Import the decorated GPT-OSS classes before ZeRO patches module constructors.
    # Preserve explicit FP32 tensors, including the YaRN rotary frequencies.
    with (
        no_init_weights(),
        init(
            config_dict_or_path=config_dict,
            tensor_overrides=[DeepSpeedTensorOverride.device],
        ),
    ):
        with set_zero3_state():
            model = construct_sharded_model(config)
    if model.config.model_type in GEMMA_TEXT:
        # no_init_weights also disables HF's constructor-time weight tying.
        model.tie_weights()
        if (
            model.get_input_embeddings().weight
            is not model.get_output_embeddings().weight
        ):
            raise ValueError("Released Gemma text weights require tied embeddings")
        model.config.architectures = [type(model).__name__]
    if replicated:
        mesh.all(load_replicated_partitions, model, files)
    else:
        load_root_weights(model, files, mesh)
    if mesh.root(lambda: (Path(path) / "generation_config.json").is_file()):
        model.generation_config = mesh.root(
            GenerationConfig.from_pretrained, path, local_files_only=True
        )
    if activation_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


@torch.no_grad()
def load_root_weights(model, files, mesh):
    import deepspeed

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.out)
