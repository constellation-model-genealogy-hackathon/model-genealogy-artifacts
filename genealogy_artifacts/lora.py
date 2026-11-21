"""Apertus LoRA modules and adapter-only checkpoint I/O."""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .recipe import read_json, write_json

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
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        update = nn.functional.linear(
            nn.functional.linear(inputs, self.lora_A), self.lora_B
        )
        return torch.add(self.base(inputs), update, alpha=self.scale)


def attach_lora(model, settings):
    rank, alpha, targets = settings["rank"], settings["alpha"], settings["targets"]
    if (
        type(rank) is not int
        or rank < 1
        or not math.isfinite(alpha)
        or alpha <= 0
        or not targets
        or len(set(targets)) != len(targets)
        or not set(targets) <= set(TARGETS)
    ):
        raise ValueError("Invalid Apertus LoRA configuration")
    layers = model.base_model.layers
    projections = []
    for layer in layers:
        for target in targets:
            parent = layer.self_attn if target in TARGETS[:4] else layer.mlp
            linear = getattr(parent, target)
            if not isinstance(linear, nn.Linear):
                raise ValueError(f"Expected an unapplied Apertus projection: {target}")
            projections.append((parent, target, linear))
    model.requires_grad_(False)
    for parent, target, linear in projections:
        setattr(parent, target, LoRALinear(linear, rank, alpha))


def adapter_parameters(model):
    return {
        name: param
        for name, param in model.named_parameters()
        if name.rsplit(".", 1)[-1] in {"lora_A", "lora_B"}
    }


def save_adapter(model, directory, metadata):
    directory = Path(directory)
    params = adapter_parameters(model)
    if not params:
        raise ValueError("The model has no LoRA parameters")
    save_file(
        {name: param.detach().cpu().contiguous() for name, param in params.items()},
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
    params = adapter_parameters(model)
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
    base = checkpoint_fingerprint(checkpoint, metadata, official)
    if base != metadata["base"]:
        raise ValueError("LoRA adapter requires its original base checkpoint")
    attach_lora(model, metadata)
    restore_adapter(model, directory, metadata, strict_dtype=False)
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
