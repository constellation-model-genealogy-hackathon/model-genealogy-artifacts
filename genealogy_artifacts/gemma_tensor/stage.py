"""A Gemma tensor-parallel stage for the ordinary SFT sampler and portable exports."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import MethodType

import torch
import torch.distributed as dist

from ..attention import FLEX_FA4
from ..packing import collate
from ..pipeline_activations import ActivationBudget, SavedSlot
from ..posttrain_zero3 import sft_plan
from .adam import GemmaAdamW
from .checkpoint import export_weights
from .mesh import TensorMesh
from .model import load, objective
from .ops import VocabLoss
from .rotary import install as install_rotary
from .softcap import qualify as qualify_vocab


def prefetched_batches(packs, device, width, pad_token):
    if not packs:
        return
    stream = torch.cuda.Stream(device=device)

    def make(pack):
        torch.cuda.set_device(device)
        length = sum(len(row.tokens) for _, row in pack)
        padded = ((length + width - 1) // width) * width
        with torch.cuda.stream(stream):
            rows = [{"input_ids": row.tokens, "labels": row.labels} for _, row in pack]
            batch = collate(
                rows,
                device,
                FLEX_FA4,
                pad_token,
                preselect_labels=True,
                pin_memory=True,
                pad_to=padded if padded != length else None,
                sliding_window=1024,
                native_varlen=True,
            )
            return length, batch, stream.record_event()

    current = torch.cuda.current_stream(device)
    retired = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(make, packs[0])
        for index in range(len(packs)):
            length, batch, ready = future.result()
            if index + 1 < len(packs):
                future = worker.submit(make, packs[index + 1])
            current.wait_event(ready)
            yield length, batch
            retired = [(event, b) for event, b in retired if not event.query()]
            retired.append((current.record_event(), batch))
    for event, _ in retired:
        event.synchronize()


def value_norm(module, x):
    from liger_kernel.transformers.functional import liger_rms_norm

    return liger_rms_norm(x, None, module.eps, casting_mode="gemma", in_place=False)


class GemmaTensorStage:
    def __init__(self, source, mesh, channels, spec):
        self.mesh = mesh
        self.spec = spec
        self.settings = spec["tensor_parallel"]
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.parallel = TensorMesh(mesh, self.settings["size"])
        m = self.parallel
        self.scale = self.settings["loss_scale"]
        self.model, shared, self.count, self.work, self.runtime = load(
            source, self.device, m.tensor_rank, m.size, m.tensor_group, self.scale
        )
        self.runtime["rotary"] = install_rotary(self.model)
        for layer in self.model.base_model.layers:
            norm = layer.self_attn.v_norm
            if hasattr(norm, "weight"):
                raise ValueError("Expected Gemma's unweighted value normalization")
            norm.forward = MethodType(value_norm, norm)
        self.runtime["vocabulary"] = qualify_vocab(self.device)
        VocabLoss.fused_softcap = True
        precision = self.settings.get("projection_precision", "bf16")
        self.fp8_parameters = 0
        if precision == "fp8_gate_up":
            for layer in self.model.base_model.layers:
                for projection in (layer.mlp.gate_proj, layer.mlp.up_proj):
                    projection.weight._gemma_fp8_gate_up = True
                    self.fp8_parameters += projection.weight.numel() * m.size
        shard_optimizer = self.settings.get("shard_optimizer", False)
        self.adam = GemmaAdamW(
            self.model,
            shared,
            m,
            spec["optimizer_placement"],
            shard_optimizer=shard_optimizer,
        )
        self.budget = ActivationBudget(
            self.model,
            host_limit=self.settings["host_activation_gib"] * 2**30,
            device_reserve=self.settings["reserve_gib"] * 2**30,
            adaptive=False,
        )
        self.slot = SavedSlot(self.budget)
        self.runtime.update(
            tensor_size=m.size,
            data_replicas=m.replicas,
            shard_optimizer=shard_optimizer,
            loss_scale=self.scale,
            parameters=self.count,
            projection_precision=precision,
            fp8_gate_up_parameters=self.fp8_parameters,
            effective_activation_checkpointing=False,
        )

    def update(self, batch, pad_token, lr):
        (targets, counts, diagnostics, inputs), lanes = sft_plan(
            batch, self.spec, 1, window=1024
        )
        if not targets:
            raise ValueError(
                "Gemma tensor SFT requires at least one assistant label per update"
            )
        m = self.parallel
        packs = m.packs(lanes[0], self.work, 1024)
        self.adam.zero()
        total = torch.zeros((), device=self.device)
        covered = 0
        before = self.budget.copied
        for length, data in prefetched_batches(packs, self.device, m.size, pad_token):
            covered += data["loss_targets"].numel()
            compress = length > self.settings["activation_threshold"]
            hooks = (
                self.slot.hooks(self.model, length, m.size, flattened_tokens=True)
                if compress
                else nullcontext()
            )
            with hooks, torch.autocast("cuda", dtype=torch.bfloat16):
                part = (
                    objective(
                        self.model,
                        data,
                        m.tensor_rank,
                        self.settings["vocab_chunk"],
                        m.tensor_group,
                    )
                    / targets
                )
            (part * self.scale).backward()
            total.add_(part.detach())
            if compress:
                self.slot.release()
        check = torch.tensor(covered, device=self.device, dtype=torch.long)
        if m.replica_group is not None:
            dist.all_reduce(check, group=m.replica_group)
            dist.all_reduce(total, group=m.replica_group)
        if check.item() != targets or not torch.isfinite(total):
            raise RuntimeError("Incomplete or nonfinite Gemma tensor objective")
        step = self.adam.step(
            self.scale, lr, self.spec["weight_decay"], self.spec["max_grad_norm"]
        )
        rounds = torch.tensor(len(packs), device=self.device)
        dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
        return dict(
            loss=total.item(),
            target_tokens=targets,
            input_tokens=inputs,
            fp8_flops=4 * inputs * self.fp8_parameters,
            sources=counts,
            packing={**diagnostics, "microbatch_rounds": rounds.item()},
            activation_host_bytes=self.budget.copied - before,
            **step,
        )

    def export(self, destination, tokenizer, report, provenance):
        return export_weights(
            self.model,
            self.model._gemma_tensor_axes,
            self.mesh,
            destination,
            tokenizer,
            report,
            provenance,
            tensor_size=self.parallel.size,
        )
