"""Pinned ZeRO-3 subgroup placement and streamed GPU AdamW checkpoints."""

import hashlib
import math
import os
import sys
from pathlib import Path

import torch

from .recipe import identity, read_json, write_json

CPU_RATIO = 0.55
MOMENTS = ("exp_avg", "exp_avg_sq")
CHUNK_ELEMENTS = 4 * 1024 * 1024


def planned_layout(model, world, subgroup_size, cpu_ratio):
    groups = []
    group = []
    elements = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dtype != torch.bfloat16:
            raise ValueError(
                f"ZeRO-3 requires BF16 parameters, got {name}: {param.dtype}"
            )
        part = math.ceil(param.numel() / world)
        group.append([name, list(param.shape), part])
        elements += part
        if elements >= subgroup_size:
            groups.append((group, elements))
            group, elements = [], 0
    if group:
        groups.append((group, elements))
    gpu_groups = int((1 - cpu_ratio) * len(groups))
    return [
        {
            "parameters": parameters,
            "elements": size,
            "placement": "gpu" if i < gpu_groups else "cpu",
            "optimizer_group": 0,
        }
        for i, (parameters, size) in enumerate(groups)
    ]


def verify_layout(engine, predicted):
    optimizer = engine.optimizer
    names = {param: name for name, param in engine.module.named_parameters()}
    actual = []
    for i, params in enumerate(optimizer.fp16_groups):
        master = optimizer.fp32_partitioned_groups_flat[i]
        if (
            master.dtype != torch.float32
            or (master.grad is not None and master.grad.dtype != torch.float32)
            or (optimizer.offload_optimizer and master.grad is None)
            or any(p.ds_tensor.dtype != torch.bfloat16 for p in params)
        ):
            raise ValueError("ZeRO-3 optimizer dtypes differ from preflight")
        actual.append(
            {
                "parameters": [
                    [names[p], list(p.ds_shape), p.partition_numel()] for p in params
                ],
                "elements": master.numel(),
                "placement": "gpu" if master.is_cuda else "cpu",
                "optimizer_group": optimizer.sub_group_to_group_id[i],
            }
        )
    if actual != predicted or optimizer.gradient_accumulation_dtype != torch.float32:
        raise ValueError("DeepSpeed subgroup layout differs from preflight")


def set_lr(engine, lr):
    engine.optimizer.set_lr(lr)
    backup = getattr(engine.optimizer, "backup_optimizer", None)
    if backup is not None:
        for group in backup.param_groups:
            group["lr"] = lr


class HybridCheckpoint:
    def __init__(self, engine, layout, rank):
        if sys.byteorder != "little":
            raise ValueError("Hybrid checkpoint tensors require little-endian hosts")
        self.backup = engine.optimizer.backup_optimizer
        self.groups = [
            (i, engine.optimizer.fp32_partitioned_groups_flat[i])
            for i, group in enumerate(layout)
            if group["placement"] == "gpu"
        ]
        self.layout_id = identity(layout)
        self.rank = rank

    def manifest(self, tag, step, lr):
        return {
            "version": 1,
            "rank": self.rank,
            "tag": tag,
            "layout_sha256": self.layout_id,
            "step": step,
            "lr": lr,
            "groups": [
                {"index": i, "shape": list(p.shape), "dtype": "float32", "step": step}
                for i, p in self.groups
            ],
        }

    def save(self, folder, step, lr):
        if any(group["lr"] != lr for group in self.backup.param_groups):
            raise ValueError("GPU AdamW has a different learning rate at checkpoint")
        manifest = self.manifest(folder.name, step, lr)
        digest = hashlib.sha256()
        with (folder / f"hybrid-{self.rank}.bin").open("wb") as payload:
            for _, param in self.groups:
                state = self.backup.state.get(param, {})
                if step == 0 and not state:
                    continue
                counter = state.get("step")
                if (
                    set(state) != {"step", *MOMENTS}
                    or not isinstance(counter, torch.Tensor)
                    or counter.shape != ()
                    or counter.dtype != torch.float32
                    or counter.device.type != "cpu"
                    or counter.item() != step
                    or not step
                ):
                    raise ValueError("GPU AdamW counter differs from checkpoint step")
                for name in MOMENTS:
                    tensor = state[name]
                    if tensor.shape != param.shape or tensor.dtype != torch.float32:
                        raise ValueError(f"Invalid GPU AdamW moment {name}")
                    for chunk in tensor.detach().split(CHUNK_ELEMENTS):
                        data = memoryview(chunk.cpu().contiguous().numpy()).cast("B")
                        payload.write(data)
                        digest.update(data)
            payload.flush()
            os.fsync(payload.fileno())
        moments_digest = digest.hexdigest()
        write_json(
            folder / f"hybrid-{self.rank}.json",
            {
                **manifest,
                "moments_sha256": moments_digest,
            },
        )
        return moments_digest

    def validate(self, folder, step, lr, receipt):
        metadata = read_json(folder / f"hybrid-{self.rank}.json")
        digest = metadata.pop("moments_sha256")
        payload = folder / f"hybrid-{self.rank}.bin"
        elements = sum(p.numel() for _, p in self.groups) * len(MOMENTS) if step else 0
        if (
            metadata != self.manifest(folder.name, step, lr)
            or payload.stat().st_size != elements * 4
            or digest != receipt["sha256"]
        ):
            raise ValueError(f"Invalid GPU AdamW checkpoint for rank {self.rank}")
        return payload, elements

    def restore(self, validated, step):
        path, elements = validated
        if not elements:
            return
        mapped = torch.from_file(str(path), size=elements, dtype=torch.float32)
        offset = 0
        for _, param in self.groups:
            state = {
                "step": torch.tensor(float(step), dtype=torch.float32, device="cpu")
            }
            for name in MOMENTS:
                tensor = torch.empty_like(param)
                tensor.copy_(mapped.narrow(0, offset, tensor.numel()))
                offset += tensor.numel()
                state[name] = tensor
            self.backup.state[param] = state


def sync_file(path):
    with Path(path).open("rb") as stream:
        os.fsync(stream.fileno())
        return os.fstat(stream.fileno()).st_size


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
