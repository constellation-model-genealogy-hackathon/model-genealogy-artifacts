"""Apertus LoRA modules and adapter-only checkpoint I/O."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .recipe import checksum, read_json, write_json

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")


def resolve_lora(args, saved=None):
    method = getattr(args, "method", None) or ("lora" if saved else "full")
    if method != "lora":
        if any(
            getattr(args, f"lora_{key}", None) is not None
            for key in ("rank", "alpha", "targets")
        ):
            raise ValueError("LoRA arguments require --method lora")
        return None
    settings = dict(
        saved or {"rank": 16, "alpha": 32.0, "targets": ["q_proj", "v_proj"]}
    )
    for key in settings:
        requested = getattr(args, f"lora_{key}", None)
        if requested is not None:
            settings[key] = requested
    return settings


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, *, staged=False, init="random", initial=None):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.staged = staged
        if init == "pissa":
            a, b = self.pissa_factors(base, rank) if initial is None else initial
            self.register_buffer("lora_A_initial", a.to(base.weight.device))
            self.register_buffer("lora_B_initial", b.to(base.weight.device))
            self.lora_A = nn.Parameter(self.lora_A_initial.clone())
            self.lora_B = nn.Parameter(self.lora_B_initial.clone())
        else:
            dtype = torch.float32 if staged else base.weight.dtype
            self.lora_A = nn.Parameter(
                base.weight.new_empty(rank, base.in_features, dtype=dtype)
            )
            self.lora_B = nn.Parameter(
                base.weight.new_zeros(base.out_features, rank, dtype=dtype)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @torch.no_grad()
    def pissa_factors(self, base, rank):
        u, singular, vh = torch.linalg.svd(base.weight.float(), full_matrices=False)
        roots = (singular[:rank] / self.scale).sqrt()
        a = roots[:, None] * vh[:rank]
        b = u[:, :rank] * roots
        return a.contiguous(), b.contiguous()

    def forward(self, inputs):
        linear = nn.functional.linear
        base_output = self.base(inputs)
        if not self.staged:
            update = linear(linear(inputs, self.lora_A), self.lora_B)
            return torch.add(base_output, update, alpha=self.scale)
        with torch.autocast(inputs.device.type, enabled=False):
            hidden = inputs.to(self.lora_A.dtype)
            update = linear(linear(hidden, self.lora_A), self.lora_B)
            if hasattr(self, "lora_A_initial"):
                # Keep the original projection frozen and evaluate the residual
                # implicitly. Subtracting the branches first also cancels at init.
                update = update - linear(
                    linear(hidden, self.lora_A_initial), self.lora_B_initial
                )
            return base_output + (update * self.scale).to(base_output.dtype)


def attach_lora(model, settings, *, initial=None):
    staged = "r" in settings
    rank = settings["r"] if staged else settings["rank"]
    alpha, targets = settings["alpha"], settings["targets"]
    init = settings.get("init", "random")
    if (
        type(rank) is not int
        or rank < 1
        or not math.isfinite(alpha)
        or alpha <= 0
        or not targets
        or len(set(targets)) != len(targets)
        or not set(targets) <= set(TARGETS)
        or init not in ("random", "pissa")
    ):
        raise ValueError("Invalid Apertus LoRA configuration")
    module_names = {module: name for name, module in model.named_modules()}
    projections = []
    expected_keys = set()
    for layer in model.base_model.layers:
        for target in targets:
            parent = layer.self_attn if target in TARGETS[:4] else layer.mlp
            linear = getattr(parent, target)
            if not isinstance(linear, nn.Linear):
                raise ValueError(f"Expected an unapplied Apertus projection: {target}")
            factors = None
            if init == "pissa":
                name = module_names[linear]
                if rank > min(linear.in_features, linear.out_features):
                    raise ValueError(f"PiSSA r={rank} exceeds dimensions of {name}")
                if initial is not None:
                    keys = [f"{name}.lora_{factor}_initial" for factor in ("A", "B")]
                    expected_keys.update(keys)
                    factors = tuple(initial.get(key) for key in keys)
                    shapes = ((rank, linear.in_features), (linear.out_features, rank))
                    if any(
                        value is None
                        or value.dtype != torch.float32
                        or value.shape != shape
                        for value, shape in zip(factors, shapes, strict=True)
                    ):
                        raise ValueError(f"Invalid initial PiSSA factors for {name}")
            projections.append((parent, target, linear, factors))
    if initial is not None and initial.keys() != expected_keys:
        raise ValueError("Initial PiSSA factors differ from the expected layout")
    model.requires_grad_(False)
    for parent, target, linear, factors in projections:
        setattr(
            parent,
            target,
            LoRALinear(linear, rank, alpha, staged=staged, init=init, initial=factors),
        )


def adapter_parameters(model):
    return {
        name: param
        for name, param in model.named_parameters()
        if name.rsplit(".", 1)[-1] in {"lora_A", "lora_B"}
    }


def initial_adapter_factors(model):
    return {
        name: value
        for name, value in model.named_buffers()
        if name.rsplit(".", 1)[-1] in {"lora_A_initial", "lora_B_initial"}
    }


def checkpoint_file(directory, name, suffixes):
    if not isinstance(name, str):
        raise ValueError(f"Invalid checkpoint filename: {name!r}")
    relative = Path(name)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not name.endswith(suffixes)
        or not (directory / relative).is_file()
    ):
        raise ValueError(f"Invalid checkpoint filename: {name}")
    return relative


def base_identity(checkpoint):
    """Content identity used by staged post-training checkpoints and adapters."""
    from transformers import PreTrainedConfig

    path = Path(checkpoint)
    if not (path / "config.json").is_file():
        raise ValueError("Use a local Hugging Face checkpoint with safetensors weights")
    config, _ = PreTrainedConfig.get_config_dict(path, local_files_only=True)
    name = config.get("transformers_weights")
    if name is None:
        name = "model.safetensors"
        if not (path / name).is_file():
            name = "model.safetensors.index.json"
    weights = checkpoint_file(path, name, (".safetensors", ".safetensors.index.json"))
    files = {
        p.name: p
        for p in path.iterdir()
        if p.is_file() and p.suffix in {".json", ".jinja", ".safetensors", ".txt"}
    }
    files[weights.as_posix()] = path / weights
    if name.endswith(".safetensors.index.json"):
        for shard in set(read_json(path / weights)["weight_map"].values()):
            relative = checkpoint_file(path, shard, (".safetensors",))
            files[relative.as_posix()] = path / relative
    ordered = sorted(files)
    with ThreadPoolExecutor(max_workers=min(8, len(ordered))) as workers:
        hashes = workers.map(checksum, (files[name] for name in ordered))
        return dict(zip(ordered, hashes, strict=True))


def save_adapter(model, directory, metadata):
    directory = Path(directory)
    params = adapter_parameters(model)
    if not params:
        raise ValueError("The model has no LoRA parameters")
    save_file(
        {
            name: value.detach().cpu().contiguous()
            for name, value in (params | initial_adapter_factors(model)).items()
        },
        directory / "adapter_model.safetensors",
    )
    write_json(directory / "adapter_config.json", metadata)


def restore_adapter(model, directory, expected, *, strict_dtype=True):
    directory = Path(directory)
    if read_json(directory / "adapter_config.json") != expected:
        raise ValueError(
            "The LoRA adapter does not match the base or training settings"
        )
    stored = load_file(directory / "adapter_model.safetensors")
    restore_adapter_tensors(model, stored, strict_dtype=strict_dtype)


def restore_adapter_tensors(model, stored, *, strict_dtype):
    params = adapter_parameters(model) | initial_adapter_factors(model)
    if (
        not params
        or stored.keys() != params.keys()
        or any(
            stored[name].shape != param.shape
            or not stored[name].is_floating_point()
            or (strict_dtype and stored[name].dtype != param.dtype)
            for name, param in params.items()
        )
    ):
        raise ValueError("LoRA adapter tensors differ from the expected layout")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(stored[name])


def load_adapter(model, directory, checkpoint, *, official=True):
    from .models import checkpoint_fingerprint

    directory = Path(directory)
    metadata = read_json(directory / "adapter_config.json")
    base = (
        base_identity(checkpoint)
        if "base_checkpoint" in metadata
        else checkpoint_fingerprint(checkpoint, metadata, official)
    )
    if base != metadata["base"]:
        raise ValueError("LoRA adapter requires its original base checkpoint")
    stored = load_file(directory / "adapter_model.safetensors")
    initial = {
        name: value
        for name, value in stored.items()
        if name.rsplit(".", 1)[-1] in {"lora_A_initial", "lora_B_initial"}
    }
    attach_lora(model, metadata, initial=initial)
    restore_adapter_tensors(model, stored, strict_dtype=False)
    model.eval()
    return model


def adapter_checkpoint_hooks(accelerator, metadata):
    def save(models, weights, directory):
        (model,) = models
        if accelerator.is_main_process:
            save_adapter(accelerator.unwrap_model(model), directory, metadata)
        weights.clear()

    def load(models, directory):
        model = accelerator.unwrap_model(models.pop())
        restore_adapter(model, directory, metadata)

    accelerator.register_save_state_pre_hook(save)
    accelerator.register_load_state_pre_hook(load)
