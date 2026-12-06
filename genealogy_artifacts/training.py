"""Full-weight TRL loss and Accelerate training with explicit global token means."""

import json
import math
import mmap
import os
import random
import resource
import shutil
import socket
import sys
import time
import uuid
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from functools import partial
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch
from accelerate import Accelerator, DeepSpeedPlugin, FullyShardedDataParallelPlugin
from accelerate.utils import (
    DistributedType,
    broadcast_object_list,
    gather_object,
    set_seed,
)
from accelerate.utils.deepspeed import DummyOptim
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import checkpoint as recompute
from transformers import AutoTokenizer, get_scheduler
from trl.trainer.sft_trainer import _patch_chunked_ce_lm_head

from .adam_moments import FileBackedAdamMoments
from .attention import FLEX_FA4, fa4_runtime
from .cli_args import HYBRID_CHECKPOINT_SCOPE, SELECTIVE_CHECKPOINT_SCOPES
from .frozen import frozen_shards, verify_frozen_shards
from .fused_loss import patch_fused_loss
from .lora import (
    adapter_checkpoint_hooks,
    adapter_parameters,
    attach_lora,
    resolve_lora,
    save_adapter,
)
from .models import (
    checkpoint_fingerprint,
    initialize_zero3_text,
    load_text,
    load_zero3_text_partitions,
    prepare_verified_partition_load,
    public_files,
    save_delivery_weights,
    save_streamed_delivery_weights,
)
from .normalization import compiled_rmsnorm_forwards
from .packing import collate, prepare_packs, synthetic_packs
from .recipe import identity, new_directory, read_json, write_json
from .tokenization import load_recipe_tokenizer
from .xielu import assert_xielu

DEEPSPEED_BACKENDS = ("zero3", "zero2-local", "zero3-local")
LOCAL_BACKENDS = ("zero2-local", "zero3-local")
RTX_4090_BF16_TFLOPS = 165.2
LOCAL_REDUCE_BUCKET_ELEMENTS = 33_554_432
LEGACY_ZERO_REDUCE_BUCKET_ELEMENTS = 500_000_000
DEFAULT_ZERO3_SUBGROUP_ELEMENTS = 1_000_000_000
ZERO3_CACHE_SETTINGS = {
    "prefetch": ("stage3_prefetch_bucket_size", 50_000_000),
    "live": ("stage3_max_live_parameters", 1_000_000_000),
    "reuse": ("stage3_max_reuse_distance", 1_000_000_000),
    "persist_param": ("stage3_param_persistence_threshold", 100_000),
    "persist_total": ("stage3_model_persistence_threshold", sys.maxsize),
}


def verify_shared_files(accelerator, list_files, verify, artifact):
    if accelerator is None or accelerator.num_processes == 1:
        return verify()

    def local_view():
        stats = []
        for path in list_files():
            stat = path.stat()
            stats.append(
                (
                    path.name,
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            )
        return socket.gethostname(), tuple(stats)

    try:
        view = local_view()
        discovery = (view, None)
    except Exception as error:
        discovery = (None, str(error))
    discoveries = gather_object([discovery])
    views = [view for view, _ in discoveries]
    for rank, (_, error) in enumerate(discoveries):
        if error is not None:
            raise ValueError(f"Rank {rank} cannot read its {artifact}: {error}")

    result = error = None
    try:
        # Verify each physical copy once before any rank uses the artifact.
        if accelerator.process_index == views.index(view):
            result = verify()
        if local_view() != view:
            raise ValueError(f"Files changed during {artifact} verification")
    except Exception as exc:
        error = str(exc)
    verified = gather_object([(result, error)])
    for rank, (_, error) in enumerate(verified):
        if error is not None:
            raise ValueError(f"Rank {rank} failed {artifact} verification: {error}")
    results = {value for value, _ in verified if value is not None}
    if len(results) != 1:
        raise ValueError(f"Ranks verified different {artifact} contents")
    return results.pop()


def verify_training_checkpoint(accelerator, checkpoint, config, official, *, workers=1):
    checkpoint = Path(checkpoint)

    def list_files():
        yield from public_files(checkpoint)
        if official:
            yield checkpoint / "source.json"

    return verify_shared_files(
        accelerator,
        list_files,
        lambda: checkpoint_fingerprint(checkpoint, config, official, workers=workers),
        "checkpoint",
    )


def local_reduce_bucket(args, resume_contract=None):
    requested = getattr(args, "local_reduce_bucket_elements", None)
    if requested is not None:
        return requested
    if resume_contract is None:
        return LOCAL_REDUCE_BUCKET_ELEMENTS
    return resume_contract.get(
        "local_reduce_bucket_elements", LEGACY_ZERO_REDUCE_BUCKET_ELEMENTS
    )


def training_attention(backend, requested=None, saved=None):
    expected = "eager" if backend == "cpu" else FLEX_FA4
    if saved is not None and saved != expected:
        raise ValueError(f"This trainer cannot resume attention backend {saved!r}")
    if requested is not None and requested != expected:
        raise ValueError(f"{backend} requires --attention {expected}")
    return expected


def local_zero3_subgroup(args, resume_contract):
    requested = getattr(args, "local_zero3_subgroup_elements", None)
    if requested is not None and args.backend != "zero3-local":
        raise ValueError("--local-zero3-subgroup-elements requires zero3-local")
    if resume_contract is None:
        return requested
    saved = resume_contract.get("local_zero3_subgroup_elements")
    effective = saved or DEFAULT_ZERO3_SUBGROUP_ELEMENTS
    if requested is not None and requested != effective:
        raise ValueError("Cannot change the ZeRO-3 optimizer subgroup size on resume")
    return saved


def local_zero3_cache(args, resume_contract=None):
    saved = (
        resume_contract.get("local_zero3_parameter_cache", {})
        if resume_contract is not None
        else {}
    )
    cache = {}
    for name, (key, default) in ZERO3_CACHE_SETTINGS.items():
        value = getattr(args, f"local_zero3_{name}_elements", None)
        if value is None and key not in saved:
            continue
        option = f"--local-zero3-{name.replace('_', '-')}-elements"
        if args.backend != "zero3-local":
            raise ValueError(f"{option} requires zero3-local")
        if value is not None and value < 0:
            raise ValueError(f"{option} must be nonnegative")
        selected = saved.get(key, default) if resume_contract is not None else value
        if type(selected) is not int or selected < 0:
            raise ValueError(f"Invalid parameter cache setting {option}")
        if resume_contract is not None and value is not None and value != selected:
            raise ValueError(f"Cannot change {option} on resume")
        if resume_contract is None or key in saved:
            cache[key] = selected
    return cache


def zero2_partition_grad_norm(optimizer, parameter):
    from deepspeed.runtime.zero.utils import get_norm_dtype

    parameter_id = optimizer.get_param_id(parameter)
    gradient = optimizer.get_param_gradient_attribute(parameter)
    if gradient is None:
        gradient = parameter.grad
    _, start, _, length = optimizer.grad_position[parameter_id]
    gradient = gradient.detach().view(-1).narrow(0, start, length)
    dtype = get_norm_dtype()
    if dtype == torch.float64 and gradient.dtype != dtype and length > 2**23:
        # CUDA materializes this cast for an FP64 reduction. Keep its
        # workspace to 64 MiB and preserve FP64 accumulation for clipping.
        partial_norms = [
            torch.linalg.vector_norm(chunk, dtype=dtype)
            for chunk in gradient.split(2**23)
        ]
        norm = torch.linalg.vector_norm(torch.stack(partial_norms))
    else:
        norm = torch.linalg.vector_norm(gradient, dtype=dtype)
    optimizer.norm_for_param_grads[parameter_id] = norm


def configure_zero2_grad_norm(model):
    optimizer = model.optimizer
    optimizer.set_norm_for_param_grad_in_gpu = MethodType(
        zero2_partition_grad_norm, optimizer
    )


def configure_zero2_direct_weight_copy(model):
    optimizer = model.optimizer
    masters = optimizer.single_partition_of_fp32_groups
    staging = optimizer.param_buffer_of_bit16_for_cpu_offload_groups
    if any(
        master.device.type != "cpu"
        or not master.is_pinned()
        or master.dtype != buffer.dtype
        or master.shape != buffer.shape
        for master, buffer in zip(masters, staging, strict=True)
    ):
        raise ValueError("Direct ZeRO-2 weight copies require matching pinned masters")
    # ZeRO copies the master into the staging buffer before issuing the
    # GPU copy. Using the same tensor makes the preliminary copy a no-op.
    staging[:] = masters
    torch.accelerator.memory.empty_host_cache()


def create_shared_zero3_master_partitions(optimizer):
    partitions = optimizer.fp16_partitioned_groups_flat
    if (
        not optimizer.offload_optimizer
        or optimizer.partial_offload != 1.0
        or optimizer.swap_optimizer
        or optimizer.params_in_nvme_and_cpu
        or optimizer.use_muon
        or optimizer.master_weights_and_grads_dtype != torch.bfloat16
    ):
        raise ValueError("ZeRO-3 weight sharing requires BF16 CPU optimizer offload")
    if any(
        partition is None
        or partition.device.type != "cpu"
        or not partition.is_pinned()
        or partition.dtype != torch.bfloat16
        for partition in partitions
    ):
        raise ValueError("ZeRO-3 weight sharing requires pinned BF16 parameter storage")
    optimizer.subgroup_to_device = dict.fromkeys(range(len(partitions)), "cpu")
    optimizer.aliased_fp32_sub_groups = set()
    for partition, ids in zip(
        partitions, optimizer.fp16_partitioned_groups_flat_id, strict=True
    ):
        # Adam indexes state by master tensor identity. Give each master its
        # own tensor and gradient while sharing storage with its partition.
        master = partition.detach().requires_grad_()
        master.ds_id = f"{ids[0]}_{ids[-1]}"
        optimizer.fp32_partitioned_groups_flat.append(master)
    for group in optimizer.optimizer.param_groups:
        group["params"] = []


def local_zero3_weight_sharing(enabled):
    if not enabled:
        return nullcontext()
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3

    return patch.object(
        DeepSpeedZeroOptimizer_Stage3,
        "_create_fp32_partitions",
        create_shared_zero3_master_partitions,
    )


@contextmanager
def local_zero3_uninitialized_flat_weights(enabled, *, packed_placeholders=False):
    if not enabled:
        yield
        return
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3

    stage = DeepSpeedZeroOptimizer_Stage3
    stock_move = stage._move_to_flat_buffer

    def allocate(optimizer):
        if not optimizer.offload_param or optimizer.params_in_nvme_and_cpu:
            raise ValueError("Direct weight loading requires CPU parameter partitions")
        for group in optimizer.trainable_param_groups:
            count = sum(parameter.partition_numel() for parameter in group["params"])
            storage = (
                torch.zeros(
                    1,
                    dtype=optimizer.dtype,
                    device="cpu",
                    pin_memory=True,
                ).expand(count)
                if packed_placeholders
                else torch.empty(
                    count,
                    dtype=optimizer.dtype,
                    device="cpu",
                    pin_memory=True,
                )
            )
            optimizer.param_groups_fp16_flat_cpu_memory.append(storage)

    def bind(optimizer, parameters, flat, avoid_copy=False):
        if flat is None or not flat.is_pinned():
            raise ValueError("Direct weight loading requires pinned flat partitions")
        # A strict checkpoint copy is the next consumer of these partitions.
        # The uninitialized construction values have no role in training.
        return stock_move(optimizer, parameters, flat, avoid_copy=True)

    with (
        patch.object(stage, "_create_param_groups_fp16_flat_cpu_memory", allocate),
        patch.object(stage, "_move_to_flat_buffer", bind),
    ):
        yield


class _PinnedZero3GradientInit(TorchFunctionMode):
    def __init__(self, partition_elements, defer):
        self.partition_elements = partition_elements
        self.defer = defer

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.zeros
            and args == (self.partition_elements,)
            and kwargs.get("dtype") == torch.bfloat16
            and kwargs.get("device") is not None
            and torch.device(kwargs["device"]).type == "cpu"
        ):
            # DeepSpeed pins this buffer immediately. Allocate its zeroed
            # storage in pinned memory so pin_memory() can reuse it.
            kwargs = {**kwargs, "pin_memory": True}
            if self.defer:
                # Set up partition views without pinning the full buffer before
                # the checkpoint load. This view is never used for training.
                return func(1, **kwargs).expand(self.partition_elements)
        return func(*args, **kwargs)


def partition_shared_zero3_gradients(
    optimizer,
    stock_partition,
    gradient_views,
    host_add,
    accumulate_on_boundary,
    parameters,
    partitions,
):
    first = optimizer.micro_step_id == 0
    boundary = optimizer.is_gradient_accumulation_boundary()
    if (boundary and (first or not accumulate_on_boundary)) or (
        not first
        and (
            host_add is None
            or not all(
                partition.is_cuda
                and partition.dtype == torch.bfloat16
                and partition.is_contiguous()
                and partition.numel() >= 2**23
                and gradient_views[param.ds_id].is_pinned()
                for param, partition in zip(parameters, partitions, strict=True)
            )
        )
    ):
        return stock_partition(parameters, partitions)

    from deepspeed.accelerator import get_accelerator

    accelerator = get_accelerator()
    stream = (
        None if accelerator.is_synchronized_device() else accelerator.current_stream()
    )
    buffers = []
    if boundary:
        offload_gradients, offload_offsets = {}, {}
    for param, partition in zip(parameters, partitions, strict=True):
        start = param.partition_numel() * optimizer._get_param_partition_rank(param)
        if start >= param.ds_numel:
            param.grad = None
            continue
        optimizer._offload_boundary_param_ids.add(param.ds_id)
        buffer = gradient_views[param.ds_id].narrow(0, 0, partition.numel())
        if first:
            # The buffer is already the next microbatch's accumulator.
            buffer.copy_(partition, non_blocking=True)
        else:
            host_add(buffer, partition, keep_device=boundary)
            optimizer.distill_mapped_gradient_updates += 1
            if boundary:
                # The incoming GPU gradient now contains the accumulated BF16
                # values and can supply the regular clipping norm in place.
                optimizer._offload_grad_partition_at_boundary(
                    param, partition, offload_gradients, offload_offsets
                )
                optimizer.distill_mapped_boundary_updates += 1
        buffers.append(buffer)
        if stream is not None and param.grad is not None:
            param.grad.record_stream(stream)
        param.grad = None
    return buffers


def finish_shared_zero3_gradient(
    optimizer,
    stock_finish,
    gradient_views,
    fast_norm,
    param,
    gradient,
    offload,
    offsets,
):
    param_id = optimizer.get_param_id(param)
    group, offset, _ = optimizer.grad_position[param_id]
    accumulator = gradient_views[param.ds_id]
    destination = optimizer.fp32_partitioned_groups_flat[group].grad
    if not accumulator.is_cuda and (
        destination is None
        or destination.data_ptr() + offset * destination.element_size()
        != accumulator.data_ptr()
    ):
        return stock_finish(param, gradient, offload, offsets)
    # The CPU accumulator already contains the values for this parameter.
    # The boundary still needs the GPU norm for clipping. Avoid materializing
    # the large cast to FP64 when reducing a contiguous BF16 partition.
    optimizer.norm_for_param_grads[param_id] = zero3_partition_norm(
        optimizer, gradient, fast_norm
    )


def zero3_partition_norm(optimizer, gradient, fast_norm):
    if (
        fast_norm is not None
        and gradient.is_cuda
        and gradient.dtype == torch.bfloat16
        and gradient.is_contiguous()
        and gradient.numel() >= 2**23
    ):
        return fast_norm(gradient)
    return optimizer._constant_buffered_norm2(gradient)


def install_packed_zero3_partition(optimizer, packed, fast_norm):
    partition_dense = optimizer.partition_grads
    finalize_dense = optimizer._finalize_offload_gradient_accumulation

    def partition(parameters, partitions):
        dense_parameters, dense_gradients = [], []
        first = optimizer.micro_step_id == 0
        boundary = optimizer.is_gradient_accumulation_boundary()
        for param, grad in zip(parameters, partitions, strict=True):
            if param.ds_id not in packed.sizes:
                dense_parameters.append(param)
                dense_gradients.append(grad)
                continue
            packed.accumulate(param.ds_id, grad, first)
            optimizer._offload_boundary_param_ids.add(param.ds_id)
            if boundary:
                param_id = optimizer.get_param_id(param)
                optimizer.norm_for_param_grads[param_id] = zero3_partition_norm(
                    optimizer,
                    grad,
                    fast_norm,
                )
            if param.grad is not None:
                param.grad.record_stream(torch.cuda.current_stream(grad.device))
            param.grad = None
        return (
            partition_dense(dense_parameters, dense_gradients)
            if dense_parameters
            else []
        )

    def finalize():
        finalize_dense()
        active = optimizer._offload_boundary_param_ids
        for group in optimizer.fp16_groups:
            for param in group:
                if param.ds_id not in packed.sizes or param.ds_id not in active:
                    continue
                param_id = optimizer.get_param_id(param)
                if param_id not in optimizer.norm_for_param_grads:
                    # Unmanaged step() establishes the boundary after reduction.
                    gradient = torch.empty(
                        packed.sizes[param.ds_id],
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    packed.materialize(param.ds_id, gradient)
                    packed.finish_materialize()
                    optimizer.norm_for_param_grads[param_id] = zero3_partition_norm(
                        optimizer,
                        gradient,
                        fast_norm,
                    )

    optimizer.partition_grads = partition
    optimizer._finalize_offload_gradient_accumulation = finalize


def bind_shared_zero3_gradients(optimizer, buffer, grad_views, *, verify=False):
    address, item_size = buffer.data_ptr(), buffer.element_size()
    offset = 0
    for master, params in zip(
        optimizer.fp32_partitioned_groups_flat, optimizer.fp16_groups, strict=True
    ):
        start = offset
        for param in params:
            size = param.partition_numel()
            if verify:
                if grad_views[param.ds_id].data_ptr() != address + offset * item_size:
                    raise ValueError("ZeRO-3 accumulation and optimizer layouts differ")
            else:
                grad_views[param.ds_id] = buffer.narrow(0, offset, size)
            offset += size
        master.grad = buffer.narrow(0, start, offset - start)
    if offset != buffer.numel():
        raise ValueError("ZeRO-3 gradient layout does not cover its buffer")


def release_shared_zero3_gradients(optimizer, *, flush_cache=True):
    if optimizer.micro_step_id != 0:
        raise ValueError("Shared gradients can only be released between updates")
    torch.cuda.synchronize()
    elements = optimizer.grad_partitions_flat_buffer.numel()
    dtype = optimizer.grad_partitions_flat_buffer.dtype
    grad_views = optimizer._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition
    for master in optimizer.fp32_partitioned_groups_flat:
        master.grad = None
    grad_views.clear()
    optimizer.grad_partitions_flat_buffers.clear()
    optimizer.grad_partitions_flat_buffer = None
    if flush_cache:
        torch.accelerator.memory.empty_host_cache()
    return elements, dtype, grad_views


def allocate_shared_zero3_gradients(optimizer, layout):
    elements, dtype, grad_views = layout
    buffer = torch.zeros(elements, dtype=dtype, device="cpu", pin_memory=True)
    optimizer.grad_partitions_flat_buffer = buffer
    optimizer.grad_partitions_flat_buffers[dtype] = buffer
    bind_shared_zero3_gradients(optimizer, buffer, grad_views)


@contextmanager
def suspend_shared_zero3_gradients(optimizer):
    # Gradients between updates are absent from the restart checkpoint.
    layout = release_shared_zero3_gradients(optimizer)
    try:
        yield
    finally:
        allocate_shared_zero3_gradients(optimizer, layout)


def release_zero3_qualification_gradients(optimizer):
    release_shared_zero3_gradients(optimizer, flush_cache=False)
    packed = getattr(optimizer, "distill_packed_gradients", None)
    if packed is not None:
        packed.clear()
    clear_placement = getattr(optimizer, "distill_clear_gradient_placement", None)
    if clear_placement is not None:
        clear_placement()
    torch.accelerator.memory.empty_host_cache()


def close_zero3_qualification(engine, packed_weights):
    engine.destroy()
    if packed_weights is not None:
        packed_weights.clear()
    torch.accelerator.memory.empty_host_cache()
    torch.cuda.empty_cache()


def place_zero3_gradients(
    optimizer,
    max_gpu_bytes,
    grad_views,
    *,
    stage_on_cpu=True,
    max_gpu_moment_bytes=0,
    packed_gradients=False,
    streamed_adam=False,
    discard_consumed_gradients=False,
    packed_gradient_duplex=False,
    split_host_gradients=False,
):
    """Keep whole BF16 gradient subgroups on the GPU until the CPU update."""
    from deepspeed import comm

    if comm.get_world_size() != 1:
        raise ValueError("GPU gradient storage requires single-rank ZeRO-3")
    masters = optimizer.fp32_partitioned_groups_flat
    order = sorted(range(len(masters)), key=lambda index: masters[index].nbytes)
    selected = set()
    remaining = max_gpu_bytes
    for index in order:
        size = masters[index].nbytes
        if size > remaining:
            break
        selected.add(index)
        remaining -= size
    if max_gpu_bytes and not selected:
        raise ValueError("GPU gradient budget does not fit one ZeRO-3 subgroup")

    cuda_update = set()
    moment_bytes = 0
    for index in order:
        if index not in selected:
            continue
        size = 2 * masters[index].nbytes
        if not stage_on_cpu or moment_bytes + size <= max_gpu_moment_bytes:
            cuda_update.add(index)
            moment_bytes += size
    if max_gpu_moment_bytes and not cuda_update:
        raise ValueError("GPU AdamW moment budget does not fit one resident subgroup")
    cpu_update = selected - cuda_update
    packed_groups = set()
    if packed_gradients:
        from .gradient_accumulation import PackedGradientAccumulator

        packed_groups = {
            index
            for index, params in enumerate(optimizer.fp16_groups)
            if index not in selected
            and any(
                p.partition_numel() >= PackedGradientAccumulator.minimum_elements
                for p in params
            )
        }
        packed = PackedGradientAccumulator(
            (
                param
                for index in packed_groups
                for param in optimizer.fp16_groups[index]
            ),
            fuse_add=packed_gradient_duplex,
            duplex=packed_gradient_duplex,
            compact=packed_gradient_duplex,
        )
        optimizer.distill_packed_gradients = packed
        optimizer.distill_packed_gradient_groups = packed_groups

    dtype = torch.bfloat16
    cpu_elements = sum(
        m.numel()
        for i, m in enumerate(masters)
        if i not in selected and i not in packed_groups
    )
    host = torch.zeros(
        0 if split_host_gradients else cpu_elements,
        dtype=dtype,
        device="cpu",
        pin_memory=True,
    )
    staging = (
        torch.empty(
            max(masters[i].numel() for i in cpu_update | packed_groups),
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )
        if cpu_update and not packed_gradients and not streamed_adam
        else None
    )
    device = torch.device("cuda", torch.cuda.current_device())
    resident = {}
    offset = 0
    groups = zip(masters, optimizer.fp16_groups, strict=True)
    for index, (master, parameters) in enumerate(groups):
        if index in packed_groups:
            for parameter in parameters:
                del grad_views[parameter.ds_id]
            continue
        elements = master.numel()
        if index in selected:
            group = torch.zeros(elements, dtype=dtype, device=device)
            resident[index] = group
        else:
            if split_host_gradients:
                group = torch.zeros(
                    elements, dtype=dtype, device="cpu", pin_memory=True
                )
            else:
                group = host.narrow(0, offset, elements)
            master.grad = group
            offset += elements
        start = 0
        for parameter in parameters:
            size = parameter.partition_numel()
            grad_views[parameter.ds_id] = group.narrow(0, start, size)
            start += size
        if start != elements:
            raise RuntimeError(
                "Hybrid ZeRO-3 gradients differ from the subgroup layout"
            )
    optimizer.grad_partitions_flat_buffer = host
    optimizer.grad_partitions_flat_buffers[dtype] = host

    stock_prepare = optimizer._prepare_sub_group
    stock_release = optimizer._release_sub_group

    def stage(candidates):
        nonlocal staging
        if staging is None:
            staging = torch.empty(
                max(masters[i].numel() for i in candidates),
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            )
            layout = optimizer.distill_gpu_gradient_layout
            layout["pinned_staging_bytes"] = staging.nbytes
            layout["pinned_host_bytes_avoided"] -= staging.nbytes
            if packed is not None:
                packed.extra_staging_bytes = staging.nbytes - max(
                    (masters[i].nbytes for i in cpu_update & candidates),
                    default=0,
                )
        return staging

    def prepare(index, timers):
        stock_prepare(index, timers)
        if discard_consumed_gradients and index == 0:
            optimizer.distill_packed_gradient_stats_before_update = packed.stats()
        direct = getattr(optimizer, "distill_direct_gradients", {})
        if index in direct:
            return
        if index in cpu_update:
            # AdamW reads the staged gradient synchronously on the CPU.
            gradient = stage((cpu_update | packed_groups) - direct.keys()).narrow(
                0, 0, resident[index].numel()
            )
            gradient.copy_(resident[index])
            masters[index].grad = gradient
        elif index in packed_groups:
            gradient = stage((cpu_update | packed_groups) - direct.keys()).narrow(
                0, 0, masters[index].numel()
            )
            offset = 0
            for param in optimizer.fp16_groups[index]:
                count = param.partition_numel()
                packed.materialize(param.ds_id, gradient.narrow(0, offset, count))
                offset += count
            packed.finish_materialize()
            masters[index].grad = gradient

    def release(index, timers):
        stock_release(index, timers)
        if index in cpu_update or index in packed_groups:
            masters[index].grad = None
        if discard_consumed_gradients and index in packed_groups:
            for parameter in optimizer.fp16_groups[index]:
                packed.tiles.pop(parameter.ds_id)
            packed.decoded_tile = None
        if (
            split_host_gradients
            and index not in selected
            and optimizer.distill_release_dense_gradients
        ):
            master = masters[index]
            master.grad = None
            for parameter in optimizer.fp16_groups[index]:
                del grad_views[parameter.ds_id]
            optimizer.distill_gpu_gradient_layout["released_host_gradient_bytes"] += (
                master.nbytes
            )

    if cpu_update or packed_groups:
        optimizer._prepare_sub_group = prepare
        optimizer.distill_cpu_staged_gradient_subgroups = frozenset(
            cpu_update | packed_groups
        )
    if cpu_update or packed_groups or split_host_gradients:
        optimizer._release_sub_group = release
    if cuda_update:
        optimizer.distill_unstaged_gpu_gradients = {
            index: resident[index] for index in cuda_update
        }
    if streamed_adam and cpu_update:
        optimizer.distill_streamed_gpu_gradients = {
            index: resident[index] for index in cpu_update
        }

    def clear_placement():
        nonlocal staging
        resident.clear()
        staging = None
        for name in (
            "distill_unstaged_gpu_gradients",
            "distill_streamed_gpu_gradients",
            "distill_direct_gradients",
        ):
            getattr(optimizer, name, {}).clear()

    optimizer.distill_clear_gradient_placement = clear_placement
    staging_bytes = staging.nbytes if staging is not None else 0
    optimizer.distill_gpu_gradient_layout = {
        "resident_subgroups": len(resident),
        "device_bytes": sum(part.nbytes for part in resident.values()),
        "pinned_host_bytes": cpu_elements * host.element_size(),
        "pinned_staging_bytes": staging_bytes,
        "cuda_optimizer_subgroups": len(cuda_update),
        "cuda_optimizer_moment_bytes": moment_bytes if stage_on_cpu else 0,
        "pinned_host_bytes_avoided": max_gpu_bytes - remaining - staging_bytes,
    }
    if split_host_gradients:
        optimizer.distill_release_dense_gradients = False
        optimizer.distill_gpu_gradient_layout["released_host_gradient_bytes"] = 0


def local_zero3_gradient_sharing(
    enabled,
    *,
    defer=False,
    max_gpu_bytes=0,
    stage_on_cpu=True,
    max_gpu_moment_bytes=0,
    mapped_add=None,
    mapped_boundary=False,
    packed_gradients=False,
    streamed_adam=False,
    discard_consumed_gradients=False,
    packed_gradient_duplex=False,
    split_host_gradients=False,
):
    if not enabled:
        return nullcontext()
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3

    stock_setup = DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer

    def setup(optimizer):
        if (
            not optimizer.deepspeed_adam_offload
            or optimizer.partial_offload != 1.0
            or optimizer.swap_optimizer
            or optimizer.params_in_nvme_and_cpu
            or optimizer.use_muon
            or not optimizer.offload_optimizer_pin_memory
            or optimizer.gradient_accumulation_dtype != torch.bfloat16
            or optimizer.master_weights_and_grads_dtype != torch.bfloat16
        ):
            raise ValueError("ZeRO-3 gradient sharing requires BF16 CPU Adam offload")
        # CPU Adam initializes its moments lazily. Let stock setup create
        # accumulation storage without allocating separate master gradients.
        partition_elements = sum(
            param.partition_numel()
            for group in optimizer.fp16_groups
            for param in group
        )
        with (
            patch.object(optimizer, "initialize_optimizer_states", lambda: None),
            _PinnedZero3GradientInit(
                partition_elements, defer or bool(max_gpu_bytes) or packed_gradients
            ),
        ):
            stock_setup(optimizer)
        buffer = optimizer.grad_partitions_flat_buffer
        if (
            len(optimizer.grad_partitions_flat_buffers) != 1
            or buffer is None
            or buffer.device.type != "cpu"
            or not buffer.is_pinned()
        ):
            raise ValueError("ZeRO-3 needs one pinned CPU gradient accumulation buffer")
        grad_views = (
            optimizer._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition
        )
        if max_gpu_bytes or packed_gradients:
            if optimizer.dtype != torch.bfloat16 or buffer.stride() != (0,):
                raise ValueError("GPU gradient storage requires synthetic BF16 ZeRO-3")
            place_zero3_gradients(
                optimizer,
                max_gpu_bytes,
                grad_views,
                stage_on_cpu=stage_on_cpu,
                max_gpu_moment_bytes=max_gpu_moment_bytes,
                packed_gradients=packed_gradients,
                streamed_adam=streamed_adam,
                discard_consumed_gradients=discard_consumed_gradients,
                packed_gradient_duplex=packed_gradient_duplex,
                split_host_gradients=split_host_gradients,
            )
        elif defer:
            parts = [param for group in optimizer.fp16_groups for param in group]
            expected = [(param.ds_id, param.partition_numel()) for param in parts]
            views = [(ds_id, view.numel()) for ds_id, view in grad_views.items()]
            if (
                buffer.stride() != (0,)
                or buffer.untyped_storage().nbytes() != buffer.element_size()
                or expected != views
            ):
                raise ValueError("ZeRO-3 deferred gradient layout differs")
        else:
            bind_shared_zero3_gradients(optimizer, buffer, grad_views, verify=True)
        if mapped_add is not None:
            optimizer.distill_mapped_gradient_updates = 0
            optimizer.distill_mapped_boundary_updates = 0
        optimizer.partition_grads = partial(
            partition_shared_zero3_gradients,
            optimizer,
            optimizer.partition_grads,
            grad_views,
            mapped_add,
            mapped_boundary,
        )
        fast_norm = None
        if torch.version.cuda is not None and find_spec("triton") is not None:
            from .gradient_norm import bf16_gradient_norm

            fast_norm = bf16_gradient_norm
        optimizer._offload_grad_partition_at_boundary = partial(
            finish_shared_zero3_gradient,
            optimizer,
            optimizer._offload_grad_partition_at_boundary,
            grad_views,
            fast_norm,
        )
        if packed_gradients:
            install_packed_zero3_partition(
                optimizer, optimizer.distill_packed_gradients, fast_norm
            )

    return patch.object(
        DeepSpeedZeroOptimizer_Stage3, "_setup_for_real_optimizer", setup
    )


def configure_zero3_single_rank_reduction(optimizer):
    from deepspeed import comm

    if comm.get_world_size() != 1 or not optimizer.reduce_scatter:
        raise ValueError(
            "Identity reduction requires single-rank ZeRO-3 reduce-scatter"
        )
    method = "_DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads"
    original = getattr(optimizer, method)
    counts = {"identity_buckets": 0, "stock_buckets": 0}

    def reduce(parameters, communication_dtype):
        group = optimizer._get_param_partition_group(parameters[0])
        if (
            comm.get_world_size(group=group) == 1
            and optimizer._gradient_averaging_world_size(parameters, 1) == 1
            and (
                not optimizer.postscale_gradients
                or optimizer.gradient_predivide_factor == 1.0
            )
            and all(
                parameter.grad.is_contiguous()
                and parameter.grad.dtype == communication_dtype
                and parameter.grad.dtype
                == optimizer._grad_accumulation_dtype(parameter)
                for parameter in parameters
            )
        ):
            # Keep the incoming views on the reduction stream. Stock
            # partition_grads records their lifetimes before clearing .grad.
            counts["identity_buckets"] += 1
            return [parameter.grad.view(-1) for parameter in parameters]
        counts["stock_buckets"] += 1
        return original(parameters, communication_dtype)

    setattr(optimizer, method, reduce)
    return counts


def configure_zero3_stream_ordered_fetch(model):
    from deepspeed import comm
    from deepspeed.runtime.zero.partition_parameters import (
        NoGatherCoalescedHandle,
        NoGatherHandle,
        ZeroParamStatus,
    )

    if comm.get_world_size() != 1:
        raise ValueError("Stream-ordered fetch requires single-rank ZeRO-3")
    counts = {"stream_ordered_waits": 0, "synchronous_waits": 0}

    class StreamOrderedWait:
        def __init__(self, stock, parameters):
            self.stock = stock
            self.parameters = parameters
            self.complete = False

        def wait(self, *, handle_dependency=None):
            if self.complete:
                return
            if handle_dependency is None:
                # Generic gathers and trace invalidation use blocking waits.
                self.stock.wait()
                counts["synchronous_waits"] += 1
            else:
                # The parameter coordinator waits on the copy stream before
                # dispatching the consuming module on its compute stream.
                for parameter in self.parameters:
                    if parameter.ds_status != ZeroParamStatus.INFLIGHT:
                        raise RuntimeError(
                            "An asynchronous ZeRO-3 fetch is no longer inflight"
                        )
                    parameter.ds_status = ZeroParamStatus.AVAILABLE
                counts["stream_ordered_waits"] += 1
            self.complete = True

    def fetch(original, parameters, *args, **kwargs):
        parameters = tuple(parameters)
        handle = original(parameters, *args, **kwargs)
        if isinstance(handle, (NoGatherHandle, NoGatherCoalescedHandle)):
            return StreamOrderedWait(handle, parameters)
        return handle

    for parameter in model.parameters():
        parameter.all_gather_coalesced = partial(fetch, parameter.all_gather_coalesced)
    return counts


def setup_accelerator(
    args, *, local_bucket=None, local_subgroup=None, zero3_cache=None
):
    if zero3_cache is None:
        zero3_cache = local_zero3_cache(args)
    plugins = {}
    if args.backend in DEEPSPEED_BACKENDS:
        zero_settings = {
            "stage": 2 if args.backend == "zero2-local" else 3,
            "stage3_gather_16bit_weights_on_model_save": True,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_scatter": True,
        }
        optimizer_settings = {}
        bf16 = {"enabled": True}
        if args.backend in LOCAL_BACKENDS:
            zero_settings["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
            zero_settings["reduce_bucket_size"] = local_bucket or local_reduce_bucket(
                args
            )
            if args.backend == "zero3-local":
                zero_settings["offload_param"] = {"device": "cpu", "pin_memory": True}
                if local_subgroup is not None:
                    zero_settings["sub_group_size"] = local_subgroup
                zero_settings.update(zero3_cache)
            if args.local_bf16_optimizer or getattr(args, "local_bf16_master", False):
                bf16["bf16_master_weights_and_grads"] = True
            if args.local_bf16_optimizer:
                bf16["bf16_optimizer_states"] = True
            optimizer_settings["optimizer"] = {
                "type": "AdamW",
                "params": {"lr": args.learning_rate, "weight_decay": 0.01},
            }
        plugins["deepspeed_plugin"] = DeepSpeedPlugin(
            hf_ds_config={
                "bf16": bf16,
                "train_micro_batch_size_per_gpu": args.micro_batch_packs,
                "gradient_accumulation_steps": args.accumulation,
                "gradient_clipping": 1.0,
                "zero_optimization": zero_settings,
                **optimizer_settings,
            },
            zero3_init_flag=zero_settings["stage"] == 3,
        )
    elif args.backend == "fsdp2":
        static = getattr(args, "static_model_replay", False)
        precision = None
        if static:
            from torch.distributed.fsdp import MixedPrecisionPolicy

            precision = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )
        plugins["fsdp_plugin"] = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            reshard_after_forward=not static,
            auto_wrap_policy="no_wrap" if static else "transformer_based_wrap",
            transformer_cls_names_to_wrap=None
            if static
            else ["Apertus1p5TextDecoderLayer"],
            mixed_precision_policy=precision,
            state_dict_type="SHARDED_STATE_DICT",
            cpu_ram_efficient_loading=not static,
        )
    accelerator = Accelerator(
        cpu=args.backend == "cpu",
        mixed_precision="no" if args.backend == "cpu" else "bf16",
        gradient_accumulation_steps=args.accumulation,
        step_scheduler_with_optimizer=False,
        **plugins,
    )
    if args.backend == "cuda-local":
        if accelerator.num_processes != 1 or accelerator.device.type != "cuda":
            raise ValueError("cuda-local requires one CUDA process")
        return accelerator
    if args.backend in LOCAL_BACKENDS:
        if (
            accelerator.num_processes != 1
            or accelerator.device.type != "cuda"
            or accelerator.distributed_type != DistributedType.DEEPSPEED
        ):
            raise ValueError(
                "Launch local ZeRO with torchrun --standalone --nproc-per-node=1"
            )
        return accelerator
    if args.backend in {"zero3", "fsdp2"}:
        expected = (
            DistributedType.DEEPSPEED
            if args.backend == "zero3"
            else DistributedType.FSDP
        )
        if (
            accelerator.device.type != "cuda"
            or accelerator.distributed_type != expected
        ):
            raise ValueError(f"Launch {args.backend} with torchrun on a CUDA node")
    return accelerator


def read_training_data(directory, config, digest, name, hashes, *, accelerator=None):
    directory = Path(directory)
    manifest = directory / "dataset.json"

    def list_files():
        yield manifest
        for path, _ in frozen_shards(directory, read_json(manifest)):
            yield path

    def verify():
        payload = manifest.read_bytes()
        verify_frozen_shards(directory, json.loads(payload))
        return payload

    payload = verify_shared_files(accelerator, list_files, verify, "frozen dataset")
    report = json.loads(payload)
    if (
        report["recipe_sha256"] != digest
        or report["recipe"] != name
        or report["split"] != config["recipes"][name]["split"]
        or report["tokenizer"] != hashes
    ):
        raise ValueError("Frozen dataset is incompatible with the recipe or tokenizer")
    return report, sha256(payload).hexdigest()


def fused_loss_chunk_multiplier(args, resume_contract=None):
    requested = getattr(args, "fused_loss_chunk_multiplier", None)
    if requested is not None and args.loss != "fused":
        raise ValueError("--fused-loss-chunk-multiplier requires --loss fused")
    if resume_contract is None:
        return 1 if requested is None else requested
    saved = resume_contract.get("fused_loss_chunk_multiplier", 1)
    if requested is not None and requested != saved:
        raise ValueError("Cannot change --fused-loss-chunk-multiplier on resume")
    return saved


def configure_loss(model, loss, chunk_size, *, fused_chunk_multiplier=1):
    if loss == "chunked":
        _patch_chunked_ce_lm_head(model, chunk_size=chunk_size)
    elif loss == "fused":
        patch_fused_loss(model, chunk_multiplier=fused_chunk_multiplier)
    model.config.use_cache = False


def checkpointed_mlp_forward(
    mlp, hidden_states, *, checkpoint_up_projection, checkpoint_in_eval=False
):
    if checkpoint_up_projection:

        def activate(states):
            return mlp.act_fn(mlp.up_proj(states))

        inputs = hidden_states
    else:
        activate = mlp.act_fn
        inputs = mlp.up_proj(hidden_states)
    if (mlp.training or checkpoint_in_eval) and torch.is_grad_enabled():
        # Call the activation module so ZeRO re-gathers its learned scalars.
        # Complete recompute so that the module's post-forward hooks run.
        # Both the projection and xIELU are deterministic.
        activated = recompute(
            activate,
            inputs,
            use_reentrant=False,
            early_stop=False,
            preserve_rng_state=False,
        )
    else:
        activated = activate(inputs)
    return mlp.down_proj(activated)


def checkpointed_module_forward(
    module, forward, hidden_states, *args, checkpoint_in_eval=False, **kwargs
):
    if (
        (module.training or checkpoint_in_eval)
        and torch.is_grad_enabled()
        and hidden_states.requires_grad
        and kwargs.get("past_key_values") is None
    ):

        def replay(states):
            return forward(states, *args, **kwargs)

        # Partitioned ZeRO-3 weights need a fresh graph for the replay.
        return recompute(replay, hidden_states, use_reentrant=True)
    return forward(hidden_states, *args, **kwargs)


def checkpoint_decoder_layer(index, interval):
    if interval < 0:
        return (index + 1) % -interval != 0
    return index % interval == 0


def selective_checkpoint_forwards(model, interval, scope, *, checkpoint_in_eval=False):
    hybrid = scope == HYBRID_CHECKPOINT_SCOPE
    for index, layer in enumerate(model.base_model.layers):
        selected = checkpoint_decoder_layer(index, interval)
        if hybrid:
            selected = not selected
        if not selected:
            continue
        if hybrid or scope in {"attention", "attention+mlp-up", "mlp"}:
            module = layer.mlp if scope == "mlp" else layer.self_attn
            yield (
                module,
                partial(
                    checkpointed_module_forward,
                    module,
                    module.forward,
                    checkpoint_in_eval=checkpoint_in_eval,
                ),
            )
        if scope in {"xielu", "mlp-up", "attention+mlp-up"}:
            yield (
                layer.mlp,
                partial(
                    checkpointed_mlp_forward,
                    layer.mlp,
                    checkpoint_up_projection=scope != "xielu",
                    checkpoint_in_eval=checkpoint_in_eval,
                ),
            )


def checkpoint_inputs_on_cpu(checkpoint, function, *args, **kwargs):
    # The non-reentrant checkpoint installs its own hook after saving the
    # boundary inputs. Only those inputs use this outer host-memory hook.
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        return checkpoint(function, *args, **kwargs)


def enable_activation_checkpointing(
    model, interval, scope="layer", *, offload_inputs=False
):
    if scope == HYBRID_CHECKPOINT_SCOPE or scope in SELECTIVE_CHECKPOINT_SCOPES:
        for module, forward in selective_checkpoint_forwards(model, interval, scope):
            module.forward = forward
    if scope in SELECTIVE_CHECKPOINT_SCOPES:
        return
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for index, layer in enumerate(model.base_model.layers):
        layer.gradient_checkpointing = checkpoint_decoder_layer(index, interval)
        if offload_inputs and layer.gradient_checkpointing:
            layer._gradient_checkpointing_func = partial(
                checkpoint_inputs_on_cpu, layer._gradient_checkpointing_func
            )


def optimizer_step(
    accelerator,
    model,
    optimizer,
    scheduler,
    data,
    step,
    args,
    width,
    denominator,
    phase=nullcontext,
    before_last_microbatch=None,
    microbatch_report=None,
    advance_profile=None,
):
    position = step * width
    rank = accelerator.process_index
    world = accelerator.num_processes
    running = torch.zeros((), device=accelerator.device)
    for i in range(args.accumulation):
        if before_last_microbatch is not None and i + 1 == args.accumulation:
            with phase("distill.adam_prefetch"):
                before_last_microbatch()
        start = position + (i * world + rank) * args.micro_batch_packs
        with phase("distill.pack_and_transfer"):
            batch = collate(
                data.microbatch(start, args.micro_batch_packs),
                accelerator.device,
                args.attention,
                preselect_labels=args.loss == "fused",
                pin_memory=getattr(args, "pin_pack_memory", False),
                pad_to=getattr(args, "static_pack_size", None),
            )
        with accelerator.accumulate(model):
            first_forward = phase("distill.first_forward") if i == 0 else nullcontext()
            with phase("distill.forward"), first_forward:
                loss = model(**batch, num_items_in_batch=denominator).loss
                running += loss.detach().float()
            # Accelerate/DeepSpeed divide by GAS, and distributed gradients average
            # over ranks. Cancel both to apply one global supervised-token mean.
            with phase("distill.backward"):
                accelerator.backward(loss * (world * args.accumulation))
            if accelerator.sync_gradients:
                with phase("distill.optimizer_and_scheduler"):
                    if args.backend not in DEEPSPEED_BACKENDS:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if optimizer.step_was_skipped:
                        raise RuntimeError(
                            f"Optimizer update skipped at step {step + 1}"
                        )
                    scheduler.step()
                    optimizer.zero_grad()
        if microbatch_report is not None:
            microbatch_report(i + 1)
        if advance_profile is not None:
            advance_profile()
    with phase("distill.loss_reduce_and_sync"):
        return accelerator.reduce(running, reduction="sum").item()


@contextmanager
def label_deepspeed_step(model, backend, phase, *, include_transfers=False):
    if backend not in DEEPSPEED_BACKENDS:
        yield
        return

    def timed_operation(operation, label):
        def run(*args, **kwargs):
            phase_name = label(*args, **kwargs) if callable(label) else label
            if phase_name is None:
                return operation(*args, **kwargs)
            with phase(phase_name):
                return operation(*args, **kwargs)

        return run

    # Accelerate invokes the engine update inside backward at the
    # accumulation boundary. The public optimizer wrapper is a no-op.
    operations = [(model, "step", "distill.deepspeed_engine_step")]
    if backend == "zero3-local":
        optimizer = model.optimizer
        cuda_updates = getattr(optimizer, "distill_unstaged_gpu_gradients", {})
        cpu_staging = getattr(optimizer, "distill_cpu_staged_gradient_subgroups", ())

        def adam_phase(sub_group_id):
            if sub_group_id in cuda_updates:
                return "distill.zero3_cuda_adam"
            return "distill.zero3_cpu_adam"

        def stage_phase(sub_group_id, timer_names):
            if sub_group_id in cpu_staging:
                return "distill.zero3_stage_gpu_gradient"
            return None

        operations.extend(
            [
                (optimizer, "unscale_and_clip_grads", "distill.zero3_clip"),
                (optimizer, "_optimizer_step", adam_phase),
                (optimizer, "_post_step", "distill.zero3_update_finalize"),
            ]
        )
        if cpu_staging:
            operations.append((optimizer, "_prepare_sub_group", stage_phase))
        if include_transfers:
            weights = getattr(optimizer, "distill_packed_weights", None)
            gradients = getattr(optimizer, "distill_packed_gradients", None)
            if weights is not None:
                operations.append(
                    (weights, "load", "distill.zero3_load_packed_weights")
                )
            if gradients is not None:
                operations.append(
                    (
                        gradients,
                        "accumulate",
                        "distill.zero3_accumulate_packed_gradient",
                    )
                )
    with ExitStack() as stack:
        for owner, name, label in operations:
            stack.enter_context(
                patch.object(owner, name, timed_operation(getattr(owner, name), label))
            )
        yield


@contextmanager
def time_step_phases(model, backend, elapsed):
    @contextmanager
    def phase(name):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed[name] += time.perf_counter() - start

    with label_deepspeed_step(model, backend, phase):
        yield phase


@contextmanager
def capture_step(accelerator, model, backend, path, microbatch=None):
    from torch.profiler import (
        ProfilerAction,
        ProfilerActivity,
        profile,
        record_function,
    )

    activities = [ProfilerActivity.CPU]
    if accelerator.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    options = {}
    if microbatch is not None:

        def schedule(index):
            if index + 1 == microbatch:
                return ProfilerAction.RECORD_AND_SAVE
            return ProfilerAction.NONE

        options["schedule"] = schedule
    with (
        label_deepspeed_step(model, backend, record_function, include_transfers=True),
        profile(activities=activities, **options) as trace,
    ):
        yield record_function, trace.step if microbatch is not None else None
    trace.export_chrome_trace(str(path))


@torch.inference_mode()
def evaluate(accelerator, model, data, args):
    model.eval()
    world = accelerator.num_processes
    width = world * args.micro_batch_packs
    loss = torch.zeros((), device=accelerator.device)
    count = 0
    for step in range(data.steps(width)):
        position = step * width
        stats = data.statistics(position, width)
        count += stats["supervised_tokens"]
        rank_position = position + accelerator.process_index * args.micro_batch_packs
        batch = collate(
            data.microbatch(rank_position, args.micro_batch_packs),
            accelerator.device,
            args.attention,
            preselect_labels=args.loss == "fused",
            pin_memory=getattr(args, "pin_pack_memory", False),
        )
        loss += model(**batch, num_items_in_batch=1).loss.detach().float()
    model.train()
    return accelerator.reduce(loss, reduction="sum").item() / count


def checkpoint(accelerator, directory, metadata):
    if directory.exists():
        raise FileExistsError(directory)
    attempt = [uuid.uuid4().hex if accelerator.is_main_process else None]
    broadcast_object_list(attempt)
    staging = directory.with_name(f".{directory.name}.pending-{attempt[0]}")
    if accelerator.is_main_process:
        staging.mkdir()
    accelerator.wait_for_everyone()
    accelerator.save_state(staging)
    # Fail explicitly if restoring a rank's RNG fails. Accelerate's generic
    # restore logs a warning and continues when its RNG load fails.
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if accelerator.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(accelerator.device)
    torch.save(rng, staging / f"rng-rank-{accelerator.process_index:02d}.pt")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(staging / "position.json", metadata)
        staging.rename(directory)
    accelerator.wait_for_everyone()


def restore_rng(accelerator, directory):
    path = Path(directory) / f"rng-rank-{accelerator.process_index:02d}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if accelerator.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], accelerator.device)


def load_local_optimizer_checkpoint(load, path, map_location=None):
    if Path(path).name.endswith("_optim_states.pt"):
        with Path(path).open("rb") as checkpoint_file:
            zip_checkpoint = checkpoint_file.read(4) == b"PK\x03\x04"
        if zip_checkpoint:
            # Resumed CPU optimizer tensors must never write to the checkpoint.
            with torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE):
                return torch.load(
                    path, map_location=map_location, weights_only=False, mmap=True
                )
    return load(path, map_location=map_location)


@contextmanager
def local_zero_checkpoint_loader(model, *, require_master_partitions=False):
    from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import (
        TorchCheckpointEngine,
    )

    engine = model.checkpoint_engine
    if type(engine) is not TorchCheckpointEngine:
        if require_master_partitions:
            raise ValueError("Config-only resume requires the native ZeRO checkpoint")
        yield
        return
    original = engine.load
    loaded_master_partitions = False

    def load(path, map_location=None):
        nonlocal loaded_master_partitions
        state = load_local_optimizer_checkpoint(original, path, map_location)
        if require_master_partitions and Path(path).name.endswith("_optim_states.pt"):
            from deepspeed.checkpoint.constants import FP32_FLAT_GROUPS

            current = model.optimizer.fp32_partitioned_groups_flat
            saved = state["optimizer_state_dict"][FP32_FLAT_GROUPS]
            if len(saved) != len(current) or any(
                before.shape != after.shape or before.dtype != after.dtype
                for before, after in zip(saved, current, strict=True)
            ):
                raise ValueError("Restart changed the master partition layout")
            loaded_master_partitions = True
        return state

    with patch.object(engine, "load", load):
        yield
    if require_master_partitions and not loaded_master_partitions:
        raise ValueError("Restart did not load the master parameter partitions")


def model_work(model):
    def count(parameter):
        return getattr(parameter, "ds_numel", parameter.numel())

    adapters = adapter_parameters(model)
    linear = sum(
        count(parameter)
        for name, parameter in model.named_parameters()
        if len(getattr(parameter, "ds_shape", parameter.shape)) == 2
        and name not in {"model.embed_tokens.weight", "lm_head.weight"}
        and name not in adapters
    )
    cfg = model.config
    work = {
        "decoder_linear_parameters": linear,
        "lm_head_parameters": count(model.lm_head.weight),
        "attention_width_times_layers": cfg.num_attention_heads
        * (getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        * cfg.num_hidden_layers,
    }
    if adapters:
        from .lora import LoRALinear

        layer = model.base_model.layers[0]
        frozen_linear = first_adapter = 0
        first_attention = True
        inputs_frozen = True
        for projections in (
            [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj],
            [layer.self_attn.o_proj],
            [layer.mlp.up_proj],
            [layer.mlp.down_proj],
        ):
            if not inputs_frozen:
                break
            for projection in projections:
                if isinstance(projection, LoRALinear):
                    frozen_linear += projection.base.weight.numel()
                    first_adapter += projection.lora_A.numel()
                else:
                    frozen_linear += projection.weight.numel()
            inputs_frozen = not any(isinstance(p, LoRALinear) for p in projections)
            if projections[0] is layer.self_attn.q_proj:
                first_attention = inputs_frozen
        work.update(
            adapter_linear_parameters=sum(p.numel() for p in adapters.values()),
            frozen_forward_only_parameters=frozen_linear,
            adapter_forward_only_inputs=first_adapter,
            frozen_attention_width=(
                work["attention_width_times_layers"] // cfg.num_hidden_layers
                if first_attention
                else 0
            ),
        )
    return work


def useful_training_flops(work, tokens):
    if "adapter_linear_parameters" in work:
        decoder = (
            4 * work["decoder_linear_parameters"]
            + 6 * work["adapter_linear_parameters"]
            - 2 * work["frozen_forward_only_parameters"]
            - 2 * work["adapter_forward_only_inputs"]
        )
        return (
            decoder * tokens["input_tokens"]
            + 4 * work["lm_head_parameters"] * tokens["supervised_tokens"]
            + (
                12 * work["attention_width_times_layers"]
                - 8 * work["frozen_attention_width"]
            )
            * tokens["causal_attention_pairs"]
        )
    return (
        6 * work["decoder_linear_parameters"] * tokens["input_tokens"]
        + 6 * work["lm_head_parameters"] * tokens["supervised_tokens"]
        + 12 * work["attention_width_times_layers"] * tokens["causal_attention_pairs"]
    )


def export_training_weights(accelerator, model, tokenizer, path):
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        with new_directory(path) as staging:
            dtype = (
                torch.bfloat16 if accelerator.device.type == "cuda" else torch.float32
            )
            save_delivery_weights(
                accelerator.unwrap_model(model), tokenizer, staging, state, dtype
            )
    accelerator.wait_for_everyone()


def local_zero3_export_tensor(name, value):
    if hasattr(value, "distill_read_packed"):
        return value.distill_read_packed()
    if hasattr(value, "ds_id"):
        # The single CPU partition holds the entire updated parameter.
        partition = value.ds_tensor
        if (
            partition.device.type != "cpu"
            or partition.numel() != value.ds_numel
            or partition.dtype != torch.bfloat16
        ):
            raise ValueError(f"Expected a complete BF16 CPU partition for {name}")
        return partition.detach().view(value.ds_shape)
    value = value.detach().cpu()
    return value.to(torch.bfloat16) if value.is_floating_point() else value


def iter_local_zero3_export_state(module):
    for name, value in sorted(module.state_dict(keep_vars=True).items()):
        yield name, local_zero3_export_tensor(name, value)


def local_zero3_export_state(module):
    return dict(iter_local_zero3_export_state(module))


def digest_cpu_state(state):
    """Hash tensor metadata and exact CPU tensor bytes without a full copy."""
    return digest_cpu_tensors(sorted(state.items()))


def digest_cpu_tensors(tensors):
    digest = sha256()
    for name, tensor in tensors:
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"Weight digest needs a contiguous CPU tensor for {name}")
        metadata = (name, tuple(tensor.shape), str(tensor.dtype))
        digest.update(json.dumps(metadata, separators=(",", ":")).encode())
        payload = tensor.detach().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(payload))
        del payload, tensor
    return digest.hexdigest()


def run_training(args, config, digest):
    start_time = time.perf_counter()
    output = Path(args.out)
    synthetic = getattr(args, "synthetic_packs", None)
    profile_step = getattr(args, "profile_step", None)
    profile_microbatch = getattr(args, "profile_microbatch", None)
    if profile_microbatch is not None and (
        profile_step is None or not 1 <= profile_microbatch <= args.accumulation
    ):
        raise ValueError(
            "--profile-microbatch requires --profile-step and an "
            "index within accumulation"
        )
    log_microbatches_every = getattr(args, "log_synthetic_microbatches_every", None)
    if log_microbatches_every is not None and (
        not synthetic or log_microbatches_every <= 0
    ):
        raise ValueError(
            "Microbatch logging requires synthetic training and a positive interval"
        )
    weight_digest_requested = getattr(args, "qualification_weight_digest", False)
    if weight_digest_requested and (not synthetic or args.backend != "zero3-local"):
        raise ValueError("A live weight digest requires synthetic local ZeRO-3")
    position = read_json(Path(args.resume) / "position.json") if args.resume else None
    saved_contract = position["contract"] if position is not None else None
    synthetic_context = getattr(args, "synthetic_context", None)
    if synthetic_context is None:
        synthetic_context = (saved_contract or {}).get("context", 4096)
    if synthetic and saved_contract and synthetic_context != saved_contract["context"]:
        raise ValueError("Cannot change the synthetic context on resume")
    settings = (
        {"split": "synthetic", "mix": True, "context": synthetic_context}
        if synthetic
        else config["recipes"][args.recipe]
    )
    if settings["split"] == "evaluation" or not settings["mix"]:
        raise ValueError("Choose a trained cohort recipe")
    length_profile = getattr(args, "synthetic_length_profile", None)
    if length_profile is not None and not synthetic:
        raise ValueError("--synthetic-length-profile requires --synthetic-packs")
    saved_profile = (saved_contract or {}).get("synthetic_length_profile", "short")
    if length_profile is None:
        length_profile = saved_profile
    if saved_contract is not None and length_profile != saved_profile:
        raise ValueError("Cannot change the synthetic length profile on resume")
    args = copy(args)
    saved_lora = (saved_contract or {}).get("lora")
    lora = resolve_lora(args, saved_lora)
    if lora and args.backend not in {"cpu", "cuda-local"}:
        raise ValueError("LoRA uses the cuda-local backend or a CPU check")
    if args.backend == "cuda-local" and not lora:
        raise ValueError("Full-weight CUDA training requires a ZeRO or FSDP backend")
    if saved_contract is not None and lora != saved_lora:
        raise ValueError("Cannot change LoRA settings on resume")
    save_state = (
        not synthetic or lora or getattr(args, "save_qualification_state", False)
    )
    intermediate_only = getattr(args, "qualification_intermediate_checkpoints", False)
    if intermediate_only and (not synthetic or not save_state or lora):
        raise ValueError(
            "Intermediate-only checkpoints require --save-qualification-state "
            "and full-weight synthetic training"
        )
    restart_reference = getattr(args, "qualification_restart_reference", None)
    skip_base_weight_load = getattr(args, "qualification_skip_base_weight_load", False)
    if skip_base_weight_load and (
        restart_reference is None or args.backend != "zero3-local"
    ):
        raise ValueError("Config-only resume requires local ZeRO-3 restart validation")
    reference_report = None
    if restart_reference is not None:
        if (
            not intermediate_only
            or not args.resume
            or args.backend not in {"cpu", "zero3-local"}
            or args.stop_after is not None
        ):
            raise ValueError(
                "A restart reference requires a complete synthetic resume with "
                "intermediate-only checkpoints on CPU or local ZeRO-3"
            )
        reference_report = read_json(restart_reference / "run.json")
        if (
            reference_report["contract"] != saved_contract
            or reference_report["backend"] != args.backend
            or reference_report["start_step"] != 0
            or not reference_report["completed"]
            or saved_contract["world_size"] != 1
            or not any((restart_reference / "weights").glob("model*.safetensors"))
        ):
            raise ValueError("Restart reference requires a matched single-rank export")
    discard_adam = getattr(args, "discard_cold_adam_state", False)
    mapped_adam = getattr(args, "local_zero3_file_backed_adam", None)
    saved_mapped_adam = (saved_contract or {}).get(
        "local_zero3_file_backed_adam", False
    )
    if mapped_adam is None:
        mapped_adam = saved_mapped_adam
    if saved_contract is not None and mapped_adam != saved_mapped_adam:
        raise ValueError("Cannot change --local-zero3-file-backed-adam on resume")
    mapped_gib = getattr(args, "local_zero3_file_backed_adam_gib", None)
    saved_mapped_gib = (saved_contract or {}).get("local_zero3_file_backed_adam_gib")
    if mapped_gib is None:
        mapped_gib = saved_mapped_gib
    if mapped_gib is not None and not mapped_adam:
        raise ValueError("--local-zero3-file-backed-adam-gib requires file-backed Adam")
    if saved_contract is not None and mapped_gib != saved_mapped_gib:
        raise ValueError("Cannot change the file-backed Adam capacity on resume")
    if mapped_adam and (
        not synthetic
        or args.backend != "zero3-local"
        or not args.local_bf16_optimizer
        or not getattr(args, "local_zero3_share_bf16_gradients", False)
        or discard_adam
    ):
        raise ValueError(
            "File-backed Adam requires synthetic local ZeRO-3, retained BF16 "
            "moments, and shared BF16 gradients"
        )
    if discard_adam and (
        not synthetic or save_state or args.backend != "zero3-local" or args.steps != 1
    ):
        raise ValueError("Discarding Adam state requires one synthetic ZeRO-3 update")
    fused_adam = getattr(args, "local_zero3_fused_cpu_adam", None)
    saved_fused_adam = (saved_contract or {}).get("local_zero3_fused_cpu_adam", False)
    if fused_adam is None:
        fused_adam = saved_fused_adam
    if saved_contract is not None and fused_adam != saved_fused_adam:
        raise ValueError("Cannot change --local-zero3-fused-cpu-adam on resume")
    if fused_adam:
        if (
            not synthetic
            or args.backend != "zero3-local"
            or not args.local_bf16_optimizer
        ):
            raise ValueError("Fused CPU AdamW requires synthetic local BF16 ZeRO-3")
        from .fused_cpu_adam import configure_fused_cpu_adam, load_fused_cpu_adam

        load_fused_cpu_adam()
    adam_threads = getattr(args, "local_zero3_cpu_adam_threads", None)
    if adam_threads is not None and (not fused_adam or adam_threads < 1):
        raise ValueError(
            "CPU Adam thread count requires fused CPU AdamW and a positive count"
        )
    compressed_adam = getattr(args, "local_zero3_compressed_adam", None)
    saved_compressed_adam = (saved_contract or {}).get(
        "local_zero3_compressed_adam", False
    )
    if compressed_adam is None:
        compressed_adam = saved_compressed_adam
    if saved_contract is not None and compressed_adam != saved_compressed_adam:
        raise ValueError("Cannot change --local-zero3-compressed-adam on resume")
    cuda_streamed_adam = getattr(args, "local_zero3_cuda_streamed_adam", None)
    saved_cuda_streamed = (saved_contract or {}).get(
        "local_zero3_cuda_streamed_adam", False
    )
    if cuda_streamed_adam is None:
        cuda_streamed_adam = saved_cuda_streamed
    if saved_contract is not None and cuda_streamed_adam != saved_cuda_streamed:
        raise ValueError("Cannot change --local-zero3-cuda-streamed-adam on resume")
    if cuda_streamed_adam and (
        not compressed_adam
        or not getattr(args, "local_zero3_share_bf16_weights", False)
        or not getattr(args, "local_zero3_share_bf16_gradients", False)
    ):
        raise ValueError(
            "Streamed CUDA AdamW requires compressed moments and shared BF16 storage"
        )
    packed_weight_offload = getattr(args, "local_zero3_packed_weights", None)
    saved_packed_weights = (saved_contract or {}).get(
        "local_zero3_packed_weights", False
    )
    if packed_weight_offload is None:
        packed_weight_offload = saved_packed_weights
    if saved_contract is not None and packed_weight_offload != saved_packed_weights:
        raise ValueError("Cannot change packed weights on resume")
    packed_weight_resume = packed_weight_offload and position is not None
    if packed_weight_offload and (
        not synthetic
        or not cuda_streamed_adam
        or args.backend != "zero3-local"
        or getattr(args, "local_zero3_stream_ordered_fetch", None)
    ):
        raise ValueError(
            "Packed weights require synthetic ZeRO-3 qualification "
            "with streamed CUDA AdamW"
        )
    exponent_escape = getattr(args, "local_zero3_adam_exponent_escape", None)
    saved_exponent_escape = (saved_contract or {}).get(
        "local_zero3_adam_exponent_escape", False
    )
    if exponent_escape is None:
        exponent_escape = saved_exponent_escape
    if saved_contract is not None and exponent_escape != saved_exponent_escape:
        raise ValueError("Cannot change --local-zero3-adam-exponent-escape on resume")
    if exponent_escape and not compressed_adam:
        raise ValueError("Adam exponent escape requires --local-zero3-compressed-adam")
    implicit_sign = getattr(args, "local_zero3_adam_implicit_sign", None)
    saved_implicit_sign = (saved_contract or {}).get(
        "local_zero3_adam_implicit_sign", False
    )
    if implicit_sign is None:
        implicit_sign = saved_implicit_sign
    if saved_contract is not None and implicit_sign != saved_implicit_sign:
        raise ValueError("Cannot change --local-zero3-adam-implicit-sign on resume")
    if implicit_sign and not compressed_adam:
        raise ValueError("Adam implicit sign requires --local-zero3-compressed-adam")
    spill_gib = getattr(args, "local_zero3_compressed_adam_spill_gib", None)
    saved_spill_gib = (saved_contract or {}).get(
        "local_zero3_compressed_adam_spill_gib"
    )
    if spill_gib is None:
        spill_gib = saved_spill_gib
    if saved_contract is not None and spill_gib != saved_spill_gib:
        raise ValueError("Cannot change compressed Adam spill capacity on resume")
    if spill_gib is not None and not compressed_adam:
        raise ValueError("Compressed Adam spill requires --local-zero3-compressed-adam")
    chunk_local_adam = getattr(args, "local_zero3_chunk_local_adam", False)
    if chunk_local_adam and not compressed_adam:
        raise ValueError("Chunk-local AdamW requires --local-zero3-compressed-adam")
    adam_prefetch_mib = getattr(args, "local_zero3_adam_prefetch_mib", None)
    if adam_prefetch_mib is not None and (
        not compressed_adam or adam_prefetch_mib <= 0
    ):
        raise ValueError(
            "Adam read-ahead requires compressed Adam and a positive budget"
        )
    direct_adam_pack = getattr(args, "local_zero3_adam_direct_pack", False)
    if direct_adam_pack and not compressed_adam:
        raise ValueError("Direct Adam packing requires --local-zero3-compressed-adam")
    anonymous_adam = getattr(args, "local_zero3_adam_anonymous_moments", False)
    if anonymous_adam and not compressed_adam:
        raise ValueError(
            "Anonymous Adam moment storage requires --local-zero3-compressed-adam"
        )
    pinned_moment_mib = getattr(args, "local_zero3_adam_pin_moments_mib", None)
    saved_pinned_moment_mib = (saved_contract or {}).get(
        "local_zero3_adam_pin_moments_mib"
    )
    if pinned_moment_mib is None:
        pinned_moment_mib = saved_pinned_moment_mib
    if saved_contract is not None and pinned_moment_mib != saved_pinned_moment_mib:
        raise ValueError("Cannot change the pinned Adam moment budget on resume")
    if pinned_moment_mib is not None and (
        not cuda_streamed_adam or pinned_moment_mib <= 0
    ):
        raise ValueError(
            "Pinned Adam moments require streamed CUDA AdamW and a positive budget"
        )
    if compressed_adam:
        if not fused_adam or mapped_adam or discard_adam:
            raise ValueError(
                "Compressed Adam requires synthetic fused CPU AdamW with "
                "retained moments"
            )
        from .adam_moment_codec import (
            BF16MomentCodec,
            CompressedAdamMoments,
            select_spill_parameters,
        )

        moment_codec = BF16MomentCodec(
            exponent_escape=exponent_escape,
            implicit_sign=implicit_sign,
            direct_pack=direct_adam_pack,
            num_threads=adam_threads,
            anonymous_tiles=anonymous_adam,
        )
    if args.resume and not save_state:
        raise ValueError("Full synthetic resume requires --save-qualification-state")
    saved_static = (saved_contract or {}).get("static_model_replay", False)
    if getattr(args, "static_model_replay", None) is None:
        args.static_model_replay = saved_static
    if saved_contract is not None and args.static_model_replay != saved_static:
        raise ValueError("Cannot change --static-model-replay on resume")
    compiled_norms = getattr(args, "compiled_rmsnorm", False)
    if saved_contract is not None and (
        compiled_norms != saved_contract.get("compiled_rmsnorm", False)
    ):
        raise ValueError("Cannot change --compiled-rmsnorm on resume")
    pinned_requested = getattr(args, "pin_pack_memory", None)
    pinned_saved = (saved_contract or {}).get("pin_pack_memory", False)
    args.pin_pack_memory = (
        pinned_saved if pinned_requested is None else pinned_requested
    )
    if saved_contract is not None and args.pin_pack_memory != pinned_saved:
        raise ValueError("Cannot change --pin-pack-memory on resume")
    if args.pin_pack_memory and args.backend == "cpu":
        raise ValueError("--pin-pack-memory requires CUDA training")
    low_memory_norm = getattr(args, "local_zero2_low_memory_grad_norm", False)
    if low_memory_norm and args.backend != "zero2-local":
        raise ValueError("--local-zero2-low-memory-grad-norm requires zero2-local")
    if saved_contract is not None and (
        low_memory_norm != saved_contract.get("local_zero2_low_memory_grad_norm", False)
    ):
        raise ValueError("Cannot change --local-zero2-low-memory-grad-norm on resume")
    direct_weights = getattr(args, "local_zero2_direct_weight_copy", False)
    if direct_weights and (
        args.backend != "zero2-local"
        or not (args.local_bf16_optimizer or getattr(args, "local_bf16_master", False))
        or os.environ.get("DS_PIN_MEMORY_BACKEND", "torch").strip().lower() == "native"
    ):
        raise ValueError(
            "--local-zero2-direct-weight-copy requires zero2-local, BF16 master "
            "weights, and PyTorch host pinning"
        )
    if saved_contract is not None and (
        direct_weights != saved_contract.get("local_zero2_direct_weight_copy", False)
    ):
        raise ValueError("Cannot change --local-zero2-direct-weight-copy on resume")
    share_zero3_weights = getattr(args, "local_zero3_share_bf16_weights", False)
    share_zero3_grads = getattr(args, "local_zero3_share_bf16_gradients", False)
    gpu_gradient_mib = getattr(args, "local_zero3_gpu_gradients_mib", None)
    saved_gpu_gradient_mib = (saved_contract or {}).get("local_zero3_gpu_gradients_mib")
    if gpu_gradient_mib is None:
        gpu_gradient_mib = saved_gpu_gradient_mib
    if saved_contract is not None and gpu_gradient_mib != saved_gpu_gradient_mib:
        raise ValueError("Cannot change the GPU gradient capacity on resume")
    if gpu_gradient_mib and (
        not synthetic or not share_zero3_grads or args.backend != "zero3-local"
    ):
        raise ValueError(
            "GPU gradient storage requires synthetic local ZeRO-3 with shared gradients"
        )
    gpu_cold_adam = getattr(args, "local_zero3_gpu_cold_adam", False)
    if gpu_cold_adam and not (fused_adam and discard_adam and gpu_gradient_mib):
        raise ValueError("CUDA cold AdamW requires fused cold AdamW and GPU gradients")
    gpu_moments_mib = getattr(args, "local_zero3_gpu_adam_moments_mib", None)
    saved_gpu_moments_mib = (saved_contract or {}).get(
        "local_zero3_gpu_adam_moments_mib"
    )
    if gpu_moments_mib is None:
        gpu_moments_mib = saved_gpu_moments_mib
    if saved_contract is not None and gpu_moments_mib != saved_gpu_moments_mib:
        raise ValueError("Cannot change the GPU AdamW moment capacity on resume")
    if gpu_moments_mib and not (
        fused_adam and gpu_gradient_mib and not discard_adam and not mapped_adam
    ):
        raise ValueError(
            "GPU AdamW moments require GPU gradients and retained fused AdamW"
        )
    packed_gradients = getattr(args, "local_zero3_packed_gradients", None)
    saved_packed_gradients = (saved_contract or {}).get(
        "local_zero3_packed_gradients", False
    )
    if packed_gradients is None:
        packed_gradients = saved_packed_gradients
    if saved_contract is not None and packed_gradients != saved_packed_gradients:
        raise ValueError("Cannot change packed gradients on resume")
    if packed_gradients and (
        not synthetic or args.backend != "zero3-local" or not share_zero3_grads
    ):
        raise ValueError(
            "Packed gradients require synthetic local ZeRO-3 with shared BF16 gradients"
        )
    packed_gradient_duplex = getattr(args, "local_zero3_packed_gradient_duplex", None)
    saved_packed_duplex = (saved_contract or {}).get(
        "local_zero3_packed_gradient_duplex", False
    )
    if packed_gradient_duplex is None:
        packed_gradient_duplex = saved_packed_duplex
    if saved_contract is not None and packed_gradient_duplex != saved_packed_duplex:
        raise ValueError("Cannot change packed gradient transfer overlap on resume")
    if packed_gradient_duplex and not packed_gradients:
        raise ValueError("Packed gradient transfer overlap requires packed gradients")
    defer_first_moments = getattr(args, "local_zero3_defer_first_adam_moments", None)
    saved_defer_first = (saved_contract or {}).get(
        "local_zero3_defer_first_adam_moments", False
    )
    if defer_first_moments is None:
        defer_first_moments = saved_defer_first
    if saved_contract is not None and defer_first_moments != saved_defer_first:
        raise ValueError("Cannot change first Adam moment deferral on resume")
    if defer_first_moments and (not synthetic or not cuda_streamed_adam or spill_gib):
        raise ValueError(
            "Deferred Adam moments require synthetic training with "
            "in-RAM streamed CUDA AdamW"
        )
    release_final_dense_grads = getattr(
        args, "local_zero3_release_final_dense_gradients", None
    )
    saved_release_final = (saved_contract or {}).get(
        "local_zero3_release_final_dense_gradients", False
    )
    if release_final_dense_grads is None:
        release_final_dense_grads = saved_release_final
    if saved_contract is not None and release_final_dense_grads != saved_release_final:
        raise ValueError("Cannot change final dense gradient release on resume")
    if release_final_dense_grads and (
        not synthetic
        or args.backend != "zero3-local"
        or not gpu_gradient_mib
        or packed_gradients
        or not share_zero3_grads
        or not cuda_streamed_adam
    ):
        raise ValueError(
            "Final dense gradient release requires synthetic ZeRO-3 "
            "with dense hybrid gradients and streamed AdamW"
        )
    release_gradients_at_checkpoint = share_zero3_grads and not (
        gpu_gradient_mib or packed_gradients
    )
    local_reduction = getattr(args, "local_zero3_single_rank_reduction", None)
    saved_local_reduction = (saved_contract or {}).get(
        "local_zero3_single_rank_reduction", False
    )
    if local_reduction is None:
        local_reduction = saved_local_reduction
    if saved_contract is not None and local_reduction != saved_local_reduction:
        raise ValueError("Cannot change local ZeRO-3 single-rank reduction on resume")
    if local_reduction and (not synthetic or args.backend != "zero3-local"):
        raise ValueError("Single-rank reduction requires synthetic local ZeRO-3")
    stream_ordered_fetch = getattr(args, "local_zero3_stream_ordered_fetch", None)
    saved_stream_ordered_fetch = (saved_contract or {}).get(
        "local_zero3_stream_ordered_fetch", False
    )
    if stream_ordered_fetch is None:
        stream_ordered_fetch = saved_stream_ordered_fetch
    if (
        saved_contract is not None
        and stream_ordered_fetch != saved_stream_ordered_fetch
    ):
        raise ValueError("Cannot change stream-ordered ZeRO-3 fetch on resume")
    if stream_ordered_fetch and (not synthetic or args.backend != "zero3-local"):
        raise ValueError("Stream-ordered fetch requires synthetic local ZeRO-3")
    direct_partition_load = getattr(args, "local_zero3_direct_weight_load", False)
    packed_placeholders = getattr(args, "local_zero3_direct_pack_weight_load", None)
    saved_packed_placeholders = (saved_contract or {}).get(
        "local_zero3_direct_pack_weight_load", False
    )
    if packed_placeholders is None:
        packed_placeholders = saved_packed_placeholders
    if saved_contract is not None and packed_placeholders != saved_packed_placeholders:
        raise ValueError("Cannot change direct packed weight loading on resume")
    if packed_placeholders and (
        not packed_weight_offload or not (direct_partition_load or packed_weight_resume)
    ):
        raise ValueError(
            "Direct packed weight loading requires packed weights and "
            "direct weight load"
        )
    verify_during_load = getattr(args, "local_zero3_verify_during_load", False)
    if verify_during_load and not direct_partition_load:
        raise ValueError(
            "--local-zero3-verify-during-load requires direct weight loading"
        )
    if direct_partition_load and (
        not synthetic
        or args.backend != "zero3-local"
        or args.resume
        or not share_zero3_weights
    ):
        raise ValueError(
            "Direct checkpoint load requires a fresh synthetic local ZeRO-3 run "
            "with shared BF16 weights"
        )
    if (share_zero3_weights or share_zero3_grads) and (
        args.backend != "zero3-local"
        or not (args.local_bf16_optimizer or getattr(args, "local_bf16_master", False))
        or os.environ.get("DS_PIN_MEMORY_BACKEND", "torch").strip().lower() == "native"
    ):
        raise ValueError(
            "ZeRO-3 storage sharing requires zero3-local, BF16 master weights, "
            "and PyTorch host pinning"
        )
    shared_buffers = {
        "local_zero3_share_bf16_weights": share_zero3_weights,
        "local_zero3_share_bf16_gradients": share_zero3_grads,
    }
    mapped_grad = getattr(args, "local_zero3_mapped_grad_accumulation", None)
    saved_mapped_grad = (saved_contract or {}).get(
        "local_zero3_mapped_grad_accumulation", False
    )
    if mapped_grad is None:
        mapped_grad = saved_mapped_grad
    if saved_contract is not None and mapped_grad != saved_mapped_grad:
        raise ValueError("Cannot change mapped gradient accumulation on resume")
    if mapped_grad and (
        not synthetic
        or args.backend != "zero3-local"
        or not share_zero3_grads
        or args.accumulation < 3
    ):
        raise ValueError(
            "Mapped gradients require synthetic local ZeRO-3, shared BF16 gradients, "
            "and at least three accumulation microbatches"
        )
    mapped_boundary = getattr(args, "local_zero3_mapped_grad_boundary", None)
    saved_mapped_boundary = (saved_contract or {}).get(
        "local_zero3_mapped_grad_boundary", False
    )
    if mapped_boundary is None:
        mapped_boundary = saved_mapped_boundary
    if saved_contract is not None and mapped_boundary != saved_mapped_boundary:
        raise ValueError("Cannot change mapped gradient boundary handling on resume")
    if mapped_boundary and not mapped_grad:
        raise ValueError(
            "Mapped boundary handling requires mapped gradient accumulation"
        )
    grad_staging_mib = getattr(args, "local_zero3_grad_staging_mib", None)
    saved_grad_staging_mib = (saved_contract or {}).get("local_zero3_grad_staging_mib")
    if grad_staging_mib is None:
        grad_staging_mib = saved_grad_staging_mib
    if saved_contract is not None and grad_staging_mib != saved_grad_staging_mib:
        raise ValueError("Cannot change the gradient staging capacity on resume")
    if grad_staging_mib is not None and (
        not synthetic
        or args.backend != "zero3-local"
        or not share_zero3_grads
        or mapped_grad
        or args.accumulation < 2
        or grad_staging_mib <= 0
    ):
        raise ValueError(
            "Gradient staging requires synthetic local ZeRO-3 with "
            "shared BF16 gradients, "
            "at least two microbatches, and a positive budget"
        )
    grad_staging_duplex = getattr(args, "local_zero3_grad_staging_duplex", None)
    saved_staging_duplex = (saved_contract or {}).get(
        "local_zero3_grad_staging_duplex", False
    )
    if grad_staging_duplex is None:
        grad_staging_duplex = saved_staging_duplex
    if saved_contract is not None and grad_staging_duplex != saved_staging_duplex:
        raise ValueError("Cannot change gradient staging streams on resume")
    if grad_staging_duplex and grad_staging_mib is None:
        raise ValueError(
            "Overlapping gradient copies require --local-zero3-grad-staging-mib"
        )
    interval = getattr(args, "gradient_checkpointing_interval", None)
    scope = getattr(args, "gradient_checkpointing_scope", None)
    gradient_checkpointing = args.gradient_checkpointing or (
        interval is not None or scope is not None
    )
    offload_inputs = getattr(args, "local_zero3_offload_checkpoint_inputs", None)
    saved_offload_inputs = (saved_contract or {}).get(
        "local_zero3_offload_checkpoint_inputs", False
    )
    if offload_inputs is None:
        offload_inputs = saved_offload_inputs
    if saved_contract is not None and offload_inputs != saved_offload_inputs:
        raise ValueError("Cannot change checkpoint input offload on resume")
    if offload_inputs and (
        not synthetic
        or args.backend != "zero3-local"
        or not gradient_checkpointing
        or scope in SELECTIVE_CHECKPOINT_SCOPES
    ):
        raise ValueError(
            "Checkpoint input offload requires local synthetic ZeRO-3 "
            "and whole-layer checkpointing"
        )
    if saved_contract is not None:
        for key, enabled in shared_buffers.items():
            if enabled != saved_contract.get(key, False):
                raise ValueError(f"Cannot change --{key.replace('_', '-')} on resume")
    fused_chunk_multiplier = fused_loss_chunk_multiplier(args, saved_contract)
    args.attention = training_attention(
        args.backend,
        args.attention,
        saved_contract["attention"] if saved_contract else None,
    )
    bucket = (
        local_reduce_bucket(args, saved_contract)
        if args.backend in LOCAL_BACKENDS
        else None
    )
    subgroup = local_zero3_subgroup(args, saved_contract)
    zero3_cache = local_zero3_cache(args, saved_contract)
    if args.static_model_replay:
        if (
            args.backend != "fsdp2"
            or args.attention != FLEX_FA4
            or args.loss != "fused"
            or gradient_checkpointing
            or compiled_norms
            or args.xielu != "reference"
            or lora
        ):
            raise ValueError(
                "Static replay requires full-weight FSDP2, packed FA4, fused loss, "
                "reference xIELU, and the native uncheckpointed decoder"
            )
        args.static_pack_size = settings["context"] * args.micro_batch_packs
    accelerator = setup_accelerator(
        args, local_bucket=bucket, local_subgroup=subgroup, zero3_cache=zero3_cache
    )
    attention_runtime = (
        fa4_runtime(accelerator.device) if args.attention == FLEX_FA4 else None
    )
    if attention_runtime and accelerator.is_main_process:
        print("distill.attention " + json.dumps(attention_runtime), flush=True)
    if weight_digest_requested and accelerator.num_processes != 1:
        raise ValueError("A live weight digest requires one local training rank")
    host_grad_add = None
    if mapped_grad:
        if accelerator.num_processes != 1 or torch.version.cuda is None:
            raise ValueError("Mapped gradient accumulation requires one CUDA rank")
        from .gradient_accumulation import mapped_bf16_add

        host_grad_add = mapped_bf16_add
    if grad_staging_mib is not None:
        if accelerator.num_processes != 1 or torch.version.cuda is None:
            raise ValueError("Gradient staging requires one CUDA rank")
        from .gradient_accumulation import StagedBF16Gradients

        host_grad_add = StagedBF16Gradients(
            grad_staging_mib * 2**20, duplex=grad_staging_duplex
        )
    peak_tflops = args.peak_tflops
    if peak_tflops is None:
        if args.backend in (*LOCAL_BACKENDS, "cuda-local"):
            if "RTX 4090" not in torch.cuda.get_device_name(accelerator.device):
                raise ValueError("Supply --peak-tflops for this GPU")
            peak_tflops = RTX_4090_BF16_TFLOPS
        elif args.backend in {"fsdp2", "zero3"}:
            from .posttrain_mfu import dense_bf16_peak

            device = torch.cuda.get_device_name(accelerator.device)
            peak = dense_bf16_peak([{"name": device}])
            if peak is None:
                raise ValueError(f"Supply --peak-tflops for {device}")
            peak_tflops = peak / 1e12
        else:
            peak_tflops = 989.0
    if not math.isfinite(peak_tflops) or peak_tflops <= 0:
        raise ValueError("--peak-tflops must be finite and positive")
    set_seed(args.seed)
    verify_start = time.perf_counter()
    verify_workers = getattr(args, "checkpoint_verify_workers", 1)
    shard_hashes = None
    if verify_during_load:
        if accelerator.num_processes != 1:
            raise ValueError(
                "Verification during loading requires a single training rank"
            )
        initial_weights, shard_hashes = prepare_verified_partition_load(
            args.text_checkpoint, config
        )
    else:
        initial_weights = verify_training_checkpoint(
            accelerator,
            args.text_checkpoint,
            config,
            args.backend != "cpu",
            workers=verify_workers,
        )
    validation_start = time.perf_counter()
    tokenizer = hashes = None
    if not synthetic:
        tokenizer, hashes = load_recipe_tokenizer(config, args.tokenizer_cache)
        report, dataset_sha256 = read_training_data(
            args.data, config, digest, args.recipe, hashes, accelerator=accelerator
        )
    if args.backend != "cpu" and not args.eval_data and not synthetic:
        raise ValueError("A production run requires the frozen evaluation dataset")
    load_at = time.perf_counter()
    deferred_partition_bytes = 0
    if skip_base_weight_load or direct_partition_load or packed_weight_resume:
        model = initialize_zero3_text(
            args.text_checkpoint,
            args.attention,
            defer_partitions=direct_partition_load or packed_placeholders,
        )
        if direct_partition_load or packed_placeholders:
            deferred_partition_bytes = sum(
                partition.nbytes - partition.untyped_storage().nbytes()
                for partition in (
                    parameter.ds_tensor for parameter in model.parameters()
                )
                if partition.stride() == (0,)
            )
    else:
        model = load_text(
            args.text_checkpoint,
            dtype="float32" if args.backend == "cpu" else "auto",
            attn_implementation=args.attention,
        )
    if args.backend != "cpu":
        if model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32:
            raise ValueError("A production comparison must use Apertus 1.5 8B")
    assert_xielu(model, args.xielu)
    adapter_meta = None
    if lora:
        attach_lora(model, lora)
        adapter_meta = {"base": initial_weights, "student": config["student"], **lora}
        adapter_checkpoint_hooks(accelerator, adapter_meta)
    if compiled_norms:
        for module, forward in compiled_rmsnorm_forwards(model):
            module.forward = forward
    configure_loss(
        model, args.loss, args.chunk_size, fused_chunk_multiplier=fused_chunk_multiplier
    )
    if args.static_model_replay:
        from .static_apertus import install_static_apertus

        install_static_apertus(model, args.static_pack_size, fused_chunk_multiplier)
    if gradient_checkpointing:
        enable_activation_checkpointing(
            model, interval or 1, scope or "layer", offload_inputs=offload_inputs
        )
    work = model_work(model)
    vocab = (model.config.vocab_size, model.lm_head.out_features)
    packing = getattr(args, "packing", "next-fit")
    pack_start = time.perf_counter()
    if synthetic:
        data = synthetic_packs(
            synthetic, args.seed, vocab[1], length_profile, settings["context"]
        )
        dataset_sha256 = data.digest
    else:
        data = prepare_packs(
            args.data, report, settings["context"], args.seed, *vocab, packing=packing
        )
    pack_seconds = time.perf_counter() - pack_start
    eval_data = None
    if args.eval_data:
        eval_report, _ = read_training_data(
            args.eval_data,
            config,
            digest,
            args.eval_recipe,
            hashes,
            accelerator=accelerator,
        )
        if eval_report["split"] != "evaluation":
            raise ValueError("Evaluation must use the reserved family split")
        pack_start = time.perf_counter()
        eval_data = prepare_packs(
            args.eval_data,
            eval_report,
            config["recipes"][args.eval_recipe]["context"],
            args.seed,
            *vocab,
            packing=packing,
        )
        pack_seconds += time.perf_counter() - pack_start
    world = accelerator.num_processes
    width = world * args.micro_batch_packs * args.accumulation
    data.epochs = args.epochs
    total_steps = data.steps(width)
    if args.steps is not None:
        if args.steps > total_steps:
            raise ValueError(
                f"Data supports {total_steps} optimizer steps, requested {args.steps}"
            )
        total_steps = args.steps
    contract = {
        "epochs": args.epochs,
        "recipe": args.recipe,
        "recipe_sha256": digest,
        "data_schedule": data.digest,
        "evaluation_schedule": eval_data.digest if eval_data else None,
        "initial_weights": initial_weights,
        "world_size": world,
        "micro_batch_packs": args.micro_batch_packs,
        "accumulation": args.accumulation,
        "seed": args.seed,
        "steps": total_steps,
        "attention": args.attention,
        "loss": args.loss,
        "chunk_size": args.chunk_size,
        "xielu": args.xielu,
        "gradient_checkpointing": gradient_checkpointing,
        "learning_rate": args.learning_rate,
        "checkpoint_every": args.checkpoint_every,
        "eval_every": args.eval_every,
        "context": settings["context"],
        "gpu": torch.cuda.get_device_name()
        if accelerator.device.type == "cuda"
        else None,
        "torch_version": str(torch.__version__),
    }
    if interval is not None and interval != 1:
        contract["gradient_checkpointing_interval"] = interval
    if lora:
        contract["lora"] = lora
    if synthetic:
        contract["synthetic_packs"] = synthetic
        if length_profile != "short":
            contract["synthetic_length_profile"] = length_profile
    if discard_adam:
        contract["discard_cold_adam_state"] = True
    if fused_adam:
        contract["local_zero3_fused_cpu_adam"] = True
    if gpu_gradient_mib is not None:
        contract["local_zero3_gpu_gradients_mib"] = gpu_gradient_mib
    if gpu_cold_adam:
        contract["local_zero3_gpu_cold_adam"] = True
    if gpu_moments_mib is not None:
        contract["local_zero3_gpu_adam_moments_mib"] = gpu_moments_mib
    if stream_ordered_fetch:
        contract["local_zero3_stream_ordered_fetch"] = True
    if local_reduction:
        contract["local_zero3_single_rank_reduction"] = True
    if mapped_grad:
        contract["local_zero3_mapped_grad_accumulation"] = True
    if mapped_boundary:
        contract["local_zero3_mapped_grad_boundary"] = True
    if grad_staging_mib is not None:
        contract["local_zero3_grad_staging_mib"] = grad_staging_mib
    if grad_staging_duplex:
        contract["local_zero3_grad_staging_duplex"] = True
    if packed_gradients:
        contract["local_zero3_packed_gradients"] = True
    if packed_gradient_duplex:
        contract["local_zero3_packed_gradient_duplex"] = True
    if defer_first_moments:
        contract["local_zero3_defer_first_adam_moments"] = True
    if release_final_dense_grads:
        contract["local_zero3_release_final_dense_gradients"] = True
    if packed_weight_offload:
        contract["local_zero3_packed_weights"] = True
    if packed_placeholders:
        contract["local_zero3_direct_pack_weight_load"] = True
    if pinned_moment_mib is not None:
        contract["local_zero3_adam_pin_moments_mib"] = pinned_moment_mib
    if compressed_adam:
        contract["local_zero3_compressed_adam"] = True
        if cuda_streamed_adam:
            contract["local_zero3_cuda_streamed_adam"] = True
        if exponent_escape:
            contract["local_zero3_adam_exponent_escape"] = True
        if implicit_sign:
            contract["local_zero3_adam_implicit_sign"] = True
        if spill_gib is not None:
            contract["local_zero3_compressed_adam_spill_gib"] = spill_gib
    if mapped_adam:
        contract["local_zero3_file_backed_adam"] = True
        if mapped_gib is not None:
            contract["local_zero3_file_backed_adam_gib"] = mapped_gib
    if scope == HYBRID_CHECKPOINT_SCOPE or scope in SELECTIVE_CHECKPOINT_SCOPES:
        contract["gradient_checkpointing_scope"] = scope
    if offload_inputs:
        contract["local_zero3_offload_checkpoint_inputs"] = True
    if fused_chunk_multiplier != 1:
        contract["fused_loss_chunk_multiplier"] = fused_chunk_multiplier
    if compiled_norms:
        contract["compiled_rmsnorm"] = True
    if args.static_model_replay:
        contract["static_model_replay"] = True
    if args.pin_pack_memory:
        contract["pin_pack_memory"] = True
    if low_memory_norm:
        contract["local_zero2_low_memory_grad_norm"] = True
    if direct_weights:
        contract["local_zero2_direct_weight_copy"] = True
    contract.update({key: True for key, enabled in shared_buffers.items() if enabled})
    if args.backend in LOCAL_BACKENDS:
        contract["local_bf16_optimizer"] = args.local_bf16_optimizer
        if subgroup is not None:
            contract["local_zero3_subgroup_elements"] = subgroup
        if zero3_cache:
            contract["local_zero3_parameter_cache"] = zero3_cache
        if getattr(args, "local_bf16_master", False):
            contract["local_bf16_master"] = True
        # Older runs inherited DeepSpeed's default and omitted this field.
        if (
            saved_contract is None
            or "local_reduce_bucket_elements" in saved_contract
            or bucket != LEGACY_ZERO_REDUCE_BUCKET_ELEMENTS
        ):
            contract["local_reduce_bucket_elements"] = bucket
        optimizer = DummyOptim(
            model.parameters(), lr=args.learning_rate, weight_decay=0.01
        )
    else:
        if args.static_model_replay:
            from torch.distributed.fsdp import fully_shard

            # Accelerate normally shards the embedding and head separately.
            # Keep every communication hook outside the captured numerical model.
            for parameter in model.parameters():
                parameter.data = parameter.data.float()
            fully_shard(
                model.to(accelerator.device),
                mesh=torch.distributed.device_mesh.init_device_mesh(
                    "cuda", (accelerator.num_processes,)
                ),
                mp_policy=accelerator.state.fsdp_plugin.mixed_precision_policy,
                reshard_after_forward=False,
            )
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=args.learning_rate,
            fused=args.backend != "cpu",
        )
    defer_gradient_init = (
        position is not None and intermediate_only and release_gradients_at_checkpoint
    )
    with (
        local_zero3_weight_sharing(share_zero3_weights),
        local_zero3_uninitialized_flat_weights(
            direct_partition_load or packed_placeholders,
            packed_placeholders=packed_placeholders,
        ),
        local_zero3_gradient_sharing(
            share_zero3_grads,
            defer=defer_gradient_init,
            max_gpu_bytes=(gpu_gradient_mib or 0) * 2**20,
            stage_on_cpu=not gpu_cold_adam,
            max_gpu_moment_bytes=(gpu_moments_mib or 0) * 2**20,
            mapped_add=host_grad_add,
            mapped_boundary=mapped_boundary or grad_staging_mib is not None,
            packed_gradients=packed_gradients,
            streamed_adam=cuda_streamed_adam,
            discard_consumed_gradients=defer_first_moments and packed_gradients,
            packed_gradient_duplex=packed_gradient_duplex,
            split_host_gradients=release_final_dense_grads,
        ),
    ):
        model, optimizer = accelerator.prepare(model, optimizer)
    fetch_counts = (
        configure_zero3_stream_ordered_fetch(accelerator.unwrap_model(model))
        if stream_ordered_fetch
        else None
    )
    reduction_counts = (
        configure_zero3_single_rank_reduction(model.optimizer)
        if local_reduction
        else None
    )
    if direct_partition_load and not packed_placeholders:
        begin = time.perf_counter()
        model_to_load = accelerator.unwrap_model(model)
        if any(
            parameter.ds_tensor.stride() == (0,)
            for parameter in model_to_load.parameters()
        ):
            raise RuntimeError(
                "ZeRO-3 did not replace every deferred parameter partition"
            )
        load_zero3_text_partitions(
            model_to_load, args.text_checkpoint, expected_shard_hashes=shard_hashes
        )
        direct_partition_load_seconds = time.perf_counter() - begin
    if discard_adam:

        def discard_finished_subgroup(optimizer, *unused):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    optimizer.state.pop(param, None)

        model.optimizer.optimizer.register_step_post_hook(discard_finished_subgroup)
    if low_memory_norm:
        configure_zero2_grad_norm(model)
    if direct_weights:
        configure_zero2_direct_weight_copy(model)
    scheduler = get_scheduler(
        "cosine_with_min_lr",
        optimizer,
        num_warmup_steps=int(total_steps * 0.03),
        num_training_steps=total_steps,
        scheduler_specific_kwargs={"min_lr_rate": 0.1},
    )
    accelerator.register_for_checkpointing(scheduler)
    if accelerator.is_main_process:
        if args.resume:
            output.mkdir(parents=True, exist_ok=True)
        else:
            output.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    compressed_moments = None
    if compressed_adam:
        spill_parameters = ()
        pinned_parameters = ()
        cuda_subgroups = getattr(model.optimizer, "distill_unstaged_gpu_gradients", {})
        host_adam_parameters = [
            param
            for index, param in enumerate(model.optimizer.fp32_partitioned_groups_flat)
            if index not in cuda_subgroups
        ]
        if spill_gib is not None:
            if accelerator.num_processes != 1:
                raise ValueError(
                    "Compressed Adam spill requires one local training rank"
                )
            spill_parameters = select_spill_parameters(
                host_adam_parameters,
                spill_gib * 2**30,
            )
            spill_capacity = 2 * sum(param.nbytes for param in spill_parameters)
            if shutil.disk_usage(output).free < spill_capacity:
                raise ValueError(
                    f"Compressed Adam spill needs {spill_capacity:,} free bytes"
                )
        if pinned_moment_mib is not None:
            spilled = set(spill_parameters)
            pinned_parameters = select_spill_parameters(
                (param for param in host_adam_parameters if param not in spilled),
                pinned_moment_mib * 2**20,
            )
            if not pinned_parameters:
                raise ValueError(
                    "The pinned Adam moment budget must fit at least one host "
                    "Adam subgroup"
                )
        compressed_moments = CompressedAdamMoments(
            moment_codec,
            directory=output,
            spill_parameters=spill_parameters,
            chunk_local=chunk_local_adam,
            prefetch_bytes=(adam_prefetch_mib or 0) * 2**20,
            cuda_streamed=cuda_streamed_adam,
            pinned_parameters=pinned_parameters,
            defer_first_moments=defer_first_moments,
        )
    prefetch_adam = (
        partial(
            compressed_moments.prefetch_initial,
            model.optimizer.optimizer,
            model.optimizer.fp32_partitioned_groups_flat,
        )
        if adam_prefetch_mib
        else None
    )
    packed_weights = None
    packed_weight_setup = None
    if packed_weight_offload:
        from .packed_zero3 import install_zero3_packed_weights

        begin = time.perf_counter()
        pinned_before = torch.cuda.host_memory_stats()["allocated_bytes.current"]
        packed_weights = install_zero3_packed_weights(
            model.optimizer,
            accelerator.device,
            restore=packed_weight_resume,
            checkpoint=args.text_checkpoint
            if packed_placeholders and not packed_weight_resume
            else None,
            shard_hashes=shard_hashes,
        )
        install_seconds = time.perf_counter() - begin
        if direct_partition_load and packed_placeholders:
            direct_partition_load_seconds = install_seconds
        packed_weight_setup = {
            "install_seconds": install_seconds,
            "direct_load_staging_peak_bytes": packed_weights.setup_staging_peak,
            "direct_load_mapped_fragment_peak_bytes": (
                packed_weights.setup_mapped_fragments_peak
            ),
            "allocator_pinned_bytes_before_install": pinned_before,
            "allocator_pinned_bytes_after_install": (
                torch.cuda.host_memory_stats()["allocated_bytes.current"]
            ),
        }
    fused_adam_subgroups = (
        configure_fused_cpu_adam(
            model.optimizer,
            compressed_moments,
            discard_moments=discard_adam,
            num_threads=adam_threads,
            packed_weights=packed_weights,
        )
        if fused_adam
        else None
    )
    start_step = 0
    history = []
    gradient_layout = None
    if position is not None:
        start_step = position["next_step"]
        if (
            position["contract"] != contract
            or position["backend"] != args.backend
            or not 0 <= start_step <= total_steps
            or position["next_pack"] != start_step * width
            or position["next_request_id"] != data.next_request(start_step * width)
        ):
            raise ValueError(
                "Checkpoint does not match the training position or contract"
            )
        loader = (
            local_zero_checkpoint_loader(
                model,
                require_master_partitions=skip_base_weight_load
                and not packed_weight_resume,
            )
            if args.backend in LOCAL_BACKENDS
            else nullcontext()
        )
        gradient_layout = (
            release_shared_zero3_gradients(model.optimizer)
            if defer_gradient_init
            else None
        )
        with loader:
            accelerator.load_state(args.resume, load_kwargs={"weights_only": False})
        restore_rng(accelerator, args.resume)
        history = position["history"]
    mapped_moments = None
    adam_migration_seconds = None
    if mapped_adam:
        if accelerator.num_processes != 1:
            raise ValueError("File-backed Adam requires one local training rank")
        moments_bytes = 2 * sum(
            param.numel() * param.element_size()
            for param in model.optimizer.fp32_partitioned_groups_flat
        )
        max_bytes = mapped_gib * 2**30 if mapped_gib is not None else None
        if max_bytes is not None:
            moments_bytes = min(moments_bytes, max_bytes)
        if shutil.disk_usage(output).free < moments_bytes:
            raise ValueError(f"File-backed Adam needs {moments_bytes:,} free bytes")
        mapped_moments = FileBackedAdamMoments(
            model.optimizer.optimizer, output, max_bytes=max_bytes
        )
        if gradient_layout is not None:
            # Copy the saved moments before pinning the full gradient buffer.
            begin = time.perf_counter()
            mapped_moments.map_restored(
                model.optimizer.optimizer, model.optimizer.fp32_partitioned_groups_flat
            )
            adam_migration_seconds = time.perf_counter() - begin
    if gradient_layout is not None:
        allocate_shared_zero3_gradients(model.optimizer, gradient_layout)
    stop = (
        min(total_steps, start_step + args.stop_after)
        if args.stop_after
        else total_steps
    )
    if profile_step is not None and not start_step < profile_step <= stop:
        raise ValueError("--profile-step must be in this invocation's optimizer steps")
    setup_peak_allocated = setup_peak_reserved = setup_allocation_retries = 0
    cuda_allocator_backend = None
    if accelerator.device.type == "cuda":
        torch.cuda.synchronize()
        cuda_allocator_backend = torch.cuda.get_allocator_backend()
        setup_peak_allocated = torch.cuda.max_memory_allocated()
        setup_peak_reserved = torch.cuda.max_memory_reserved()
        setup_allocation_retries = torch.cuda.memory_stats().get("num_alloc_retries", 0)
        torch.cuda.reset_peak_memory_stats()
    setup_end = time.perf_counter()
    frozen_versions = (
        [
            (param, param._version)
            for param in model.parameters()
            if not param.requires_grad
        ]
        if lora
        else []
    )
    training_step_seconds = []
    compiler_steps = []
    if attention_runtime:
        from torch._dynamo.utils import compilation_time_metrics

        compiler_phases = {
            "dynamo": "_compile.compile_inner",
            "backward_inductor": "compile_fx.<locals>.bw_compiler",
        }
        compiler_offsets = {
            stage: len(compilation_time_metrics.get(key, ()))
            for stage, key in compiler_phases.items()
        }
    training_phase_seconds = []
    evaluation_seconds = checkpoint_seconds = 0.0
    tokens = Counter()
    model.train()
    for step in range(start_step, stop):
        if release_final_dense_grads and step + 1 == stop:
            model.optimizer.distill_release_dense_gradients = True
        begin = time.perf_counter()
        phase_times = Counter()
        adam_start = (
            compressed_moments.phase_times() if compressed_moments is not None else {}
        )
        microbatch_report = None
        if log_microbatches_every and accelerator.is_main_process:

            def microbatch_report(count):
                if (
                    count not in (1, args.accumulation)
                    and count % log_microbatches_every
                ):
                    return
                report = {
                    "step": step + 1,
                    "microbatches_completed": count,
                    "microbatches_per_update": args.accumulation,
                    "elapsed_seconds": time.perf_counter() - begin,
                    "phase_seconds": dict(phase_times),
                }
                if accelerator.device.type == "cuda":
                    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                if cuda_allocator_backend == "native":
                    report["cuda_allocation_retries"] = (
                        torch.cuda.memory_stats().get("num_alloc_retries", 0)
                        - setup_allocation_retries
                    )
                print("distill.microbatch_progress " + json.dumps(report), flush=True)

        with ExitStack() as instrumentation:
            advance_profile = None
            if profile_step == step + 1:
                rank = accelerator.process_index
                label = f"trace-step-{profile_step:06d}"
                if profile_microbatch is not None:
                    label += f"-microbatch-{profile_microbatch:04d}"
                path = output / f"{label}-rank-{rank:02d}.json"
                phase, advance_profile = instrumentation.enter_context(
                    capture_step(
                        accelerator, model, args.backend, path, profile_microbatch
                    )
                )
            else:
                phase = instrumentation.enter_context(
                    time_step_phases(model, args.backend, phase_times)
                )
            with phase("distill.batch_statistics"):
                stats = data.statistics(step * width, width)
            result = optimizer_step(
                accelerator,
                model,
                optimizer,
                scheduler,
                data,
                step,
                args,
                width,
                stats["supervised_tokens"],
                phase=phase,
                before_last_microbatch=prefetch_adam,
                microbatch_report=microbatch_report,
                advance_profile=advance_profile,
            )
            if cuda_streamed_adam:
                compressed_moments.release_cuda_workspace()
        if not math.isfinite(result):
            raise RuntimeError(f"Nonfinite loss at optimizer step {step + 1}")
        step_seconds = time.perf_counter() - begin
        training_step_seconds.append(step_seconds)
        if attention_runtime:
            compiler_step = []
            for stage, key in compiler_phases.items():
                times = compilation_time_metrics.get(key, ())
                new_times = times[compiler_offsets[stage] :]
                compiler_step.extend((len(new_times), math.fsum(new_times)))
                compiler_offsets[stage] = len(times)
            compiler_steps.append(compiler_step)
        if phase_times:
            if adam_start:
                # These counters are nested inside the CPU Adam wall time.
                phase_times.update(
                    {
                        key: seconds - adam_start[key]
                        for key, seconds in compressed_moments.phase_times().items()
                    }
                )
            training_phase_seconds.append(
                {"step": step + 1, "seconds": dict(phase_times)}
            )
        tokens.update(stats)
        event = {"step": step + 1, "loss": result, **stats}
        history.append(event)
        if synthetic and accelerator.is_main_process:
            step_report = {
                **event,
                "training_seconds": step_seconds,
                "input_tokens_per_second": stats["input_tokens"] / step_seconds,
                "supervised_tokens_per_second": stats["supervised_tokens"]
                / step_seconds,
                "useful_mfu": useful_training_flops(work, stats)
                / (step_seconds * world * peak_tflops * 1e12),
                "phase_seconds": dict(phase_times),
                "profiled": profile_step == step + 1,
            }
            print("distill.train_step " + json.dumps(step_report), flush=True)
        if eval_data and ((step + 1) % args.eval_every == 0 or step + 1 == total_steps):
            begin = time.perf_counter()
            event["eval_loss"] = evaluate(accelerator, model, eval_data, args)
            evaluation_seconds += time.perf_counter() - begin
        if (
            save_state
            and (not intermediate_only or step + 1 < total_steps)
            and ((step + 1) % args.checkpoint_every == 0 or step + 1 == stop)
        ):
            begin = time.perf_counter()
            gradient_storage = (
                suspend_shared_zero3_gradients(model.optimizer)
                if intermediate_only and release_gradients_at_checkpoint
                else nullcontext()
            )
            with gradient_storage:
                checkpoint(
                    accelerator,
                    output / f"checkpoint-{step + 1:06d}",
                    {
                        "contract": contract,
                        "backend": args.backend,
                        "history": history,
                        "next_step": step + 1,
                        "next_pack": (step + 1) * width,
                        "next_request_id": data.next_request((step + 1) * width),
                    },
                )
            checkpoint_seconds += time.perf_counter() - begin
    loop_end = time.perf_counter()
    if any(param._version != version for param, version in frozen_versions):
        raise RuntimeError("A frozen LoRA base parameter changed during training")
    training_seconds = math.fsum(training_step_seconds)
    compressed_stats = (
        compressed_moments.stats(model.optimizer.optimizer)
        if compressed_moments is not None
        else None
    )
    gradient_stats = None
    if packed_gradients:
        gradient_stats = model.optimizer.distill_packed_gradients.stats()
        tail_bytes = (compressed_stats or {}).get("pinned_gradient_tile_bytes", 0)
        gradient_stats["pinned_fallback_tile_bytes"] = tail_bytes
        if defer_first_moments:
            before_update = getattr(
                model.optimizer,
                "distill_packed_gradient_stats_before_update",
                {},
            )
            pinned_at_update = before_update.get("pinned_bytes", 0)
            gradient_stats["pinned_bytes_before_last_update"] = pinned_at_update
            gradient_stats["unused_capacity_bytes_before_last_update"] = (
                before_update.get(
                    "unused_packed_capacity_bytes",
                    0,
                )
            )
            gradient_stats["pinned_bytes_saved"] += (
                gradient_stats["pinned_bytes"] - pinned_at_update
            )
        gradient_stats["pinned_bytes_saved"] -= tail_bytes
    packed_weight_stats = packed_weights.stats() if packed_weights is not None else None
    if compressed_moments is not None:
        compressed_moments.close(model.optimizer.optimizer)
    if mapped_moments is not None:
        mapped_moments.close(model.optimizer.optimizer)
    release_packed_training = (
        synthetic
        and args.backend == "zero3-local"
        and (packed_weights is not None or packed_gradients)
    )
    gradient_release_seconds = teardown_seconds = None
    teardown_pinned_bytes = {}
    if args.backend == "zero3-local" and (
        release_packed_training or intermediate_only or (synthetic and not save_state)
    ):
        # No later training state write consumes these moments. Release them
        # before gathering or hashing BF16 weights and ending the process.
        model.optimizer.optimizer.state.clear()
        if release_packed_training:
            begin = time.perf_counter()
            teardown_pinned_bytes["before_gradient_release"] = (
                torch.cuda.host_memory_stats()["allocated_bytes.current"]
            )
            release_zero3_qualification_gradients(model.optimizer)
            teardown_pinned_bytes["after_gradient_release"] = (
                torch.cuda.host_memory_stats()["allocated_bytes.current"]
            )
            gradient_release_seconds = time.perf_counter() - begin
        elif (
            intermediate_only
            and stop == total_steps
            and release_gradients_at_checkpoint
        ):
            release_shared_zero3_gradients(model.optimizer)
    live_weight_diff = None
    if stop == total_steps:
        if lora and accelerator.is_main_process:
            with new_directory(output / "adapter") as staging:
                save_adapter(accelerator.unwrap_model(model), staging, adapter_meta)
        elif restart_reference is not None:
            from .qualification import check_live_restart_weights

            if args.backend == "zero3-local":
                state = accelerator.unwrap_model(model).state_dict(keep_vars=True)
                live_weight_diff = check_live_restart_weights(
                    restart_reference,
                    state,
                    load_tensor=local_zero3_export_tensor,
                )
            else:
                state = accelerator.get_state_dict(model)
                live_weight_diff = check_live_restart_weights(restart_reference, state)
            del state
        elif save_state:
            if synthetic:
                tokenizer = AutoTokenizer.from_pretrained(
                    args.text_checkpoint, local_files_only=True
                )
            if packed_weights is None:
                export_training_weights(
                    accelerator, model, tokenizer, output / "weights"
                )
            else:
                unwrapped = accelerator.unwrap_model(model)
                with new_directory(output / "weights") as staging:
                    save_streamed_delivery_weights(
                        unwrapped,
                        tokenizer,
                        staging,
                        iter_local_zero3_export_state(unwrapped),
                    )
    final_weight_digest = None
    if weight_digest_requested:
        start_digest = time.perf_counter()
        final_weight_digest = digest_cpu_tensors(
            iter_local_zero3_export_state(accelerator.unwrap_model(model))
        )
        weight_digest_seconds = time.perf_counter() - start_digest
    if release_packed_training:
        begin = time.perf_counter()
        close_zero3_qualification(model, packed_weights)
        teardown_pinned_bytes["after_engine_teardown"] = torch.cuda.host_memory_stats()[
            "allocated_bytes.current"
        ]
        teardown_seconds = time.perf_counter() - begin
    accelerator.wait_for_everyone()
    run_end = time.perf_counter()
    elapsed = run_end - start_time
    peak_allocated = peak_reserved = 0
    rank_peaks = None
    if accelerator.device.type == "cuda":
        peaks = torch.tensor(
            [
                [
                    max(setup_peak_allocated, torch.cuda.max_memory_allocated()),
                    max(setup_peak_reserved, torch.cuda.max_memory_reserved()),
                ]
            ],
            device=accelerator.device,
        )
        gathered_peaks = accelerator.gather(peaks)
        peak_allocated, peak_reserved = gathered_peaks.max(dim=0).values.tolist()
        rank_peaks = [
            {"allocated_bytes": allocated, "reserved_bytes": reserved}
            for allocated, reserved in gathered_peaks.tolist()
        ]
    useful = useful_training_flops(work, tokens)
    peak = world * peak_tflops * 1e12
    result = {
        "contract": contract,
        "backend": args.backend,
        "start_step": start_step,
        "next_step": stop,
        "completed": stop == total_steps,
        "history": history,
        "training_step_seconds": training_step_seconds,
        "training_phase_seconds": training_phase_seconds,
        "dataset_sha256": dataset_sha256,
        "packing": packing,
        "scheduled_packs": min(len(data), total_steps * width),
        "tokens_this_run": dict(tokens),
        "work_model": work,
        "useful_training_flops": useful,
        "peak_bf16_tflops_per_device": peak_tflops,
        "useful_mfu_training": useful / (peak * training_seconds)
        if training_seconds
        else 0.0,
        "useful_mfu_end_to_end": useful / (peak * elapsed),
        "input_tokens_per_second_training": (
            tokens["input_tokens"] / training_seconds if training_seconds else 0
        ),
        "input_tokens_per_second_end_to_end": tokens["input_tokens"] / elapsed,
        "supervised_tokens_per_second_end_to_end": tokens["supervised_tokens"]
        / elapsed,
        "supervised_tokens_per_second_training": (
            tokens["supervised_tokens"] / training_seconds if training_seconds else 0
        ),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "peak_pinned_host_bytes": torch.cuda.memory.host_memory_stats().get(
            "allocated_bytes.peak", 0
        )
        if accelerator.device.type == "cuda"
        else 0,
        "runtime": {
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "omp_proc_bind": os.environ.get("OMP_PROC_BIND"),
            "omp_places": os.environ.get("OMP_PLACES"),
            "torch_num_threads": torch.get_num_threads(),
            "checkpoint_verify_workers": verify_workers,
            "loaded_base_weights": not (skip_base_weight_load or packed_weight_resume),
            "torch_cuda_version": torch.version.cuda,
            "pytorch_allocator_config": (
                os.environ.get("PYTORCH_ALLOC_CONF")
                or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
            ),
            "cuda_allocator_backend": cuda_allocator_backend,
            "training_cuda_allocation_retries": (
                torch.cuda.memory_stats().get("num_alloc_retries", 0)
                - setup_allocation_retries
                if cuda_allocator_backend == "native"
                else (None if cuda_allocator_backend else 0)
            ),
        },
        "wall_seconds": {
            "total": elapsed,
            "setup": setup_end - start_time,
            "checkpoint_verification": validation_start - verify_start,
            "data_validation_and_tokenizer": load_at - validation_start,
            "pack_preparation": pack_seconds,
            "training": training_seconds,
            "evaluation": evaluation_seconds,
            "checkpointing": checkpoint_seconds,
            "loop_overhead": loop_end
            - setup_end
            - training_seconds
            - evaluation_seconds
            - checkpoint_seconds,
            "export_and_finalization": run_end - loop_end,
        },
    }
    if profile_step is not None:
        result["profiled_step"] = profile_step
        if profile_microbatch is not None:
            result["profiled_microbatch"] = profile_microbatch
    if attention_runtime:
        result["attention_runtime"] = attention_runtime
        gathered = (
            accelerator.gather(
                torch.tensor(
                    compiler_steps, dtype=torch.float64, device=accelerator.device
                ).unsqueeze(0)
            ).tolist()
            if compiler_steps
            else [[] for _ in range(world)]
        )
        result["compiler_by_rank"] = [
            [
                {
                    stage: {"calls": int(count), "seconds": seconds}
                    for stage, count, seconds in zip(
                        compiler_phases, values[::2], values[1::2], strict=True
                    )
                }
                for values in steps
            ]
            for steps in gathered
        ]
    if rank_peaks is not None:
        result["gpu_memory_by_rank"] = rank_peaks
    if final_weight_digest is not None:
        result["final_weight_sha256"] = final_weight_digest
        result["wall_seconds"]["weight_digest_within_finalization"] = (
            weight_digest_seconds
        )
    if gradient_release_seconds is not None:
        result["wall_seconds"]["gradient_release_within_finalization"] = (
            gradient_release_seconds
        )
        result["wall_seconds"]["engine_teardown_within_finalization"] = teardown_seconds
        result["runtime"]["zero3_teardown_pinned_bytes"] = teardown_pinned_bytes
    if args.backend == "zero3-local":
        result["runtime"]["zero3_persistent_parameter_elements"] = sum(
            parameter.ds_numel for parameter in model.optimizer.persistent_parameters
        )
        result["runtime"]["zero3_deferred_gradient_init"] = defer_gradient_init
    if mapped_moments is not None:
        result["optimizer_moment_file_bytes"] = mapped_moments.bytes
    if fused_adam:
        result["runtime"]["local_zero3_cpu_adam_threads"] = (
            adam_threads if adam_threads is not None else torch.get_num_threads()
        )
    if compressed_stats is not None:
        result["runtime"]["compressed_adam_moments"] = compressed_stats
        if direct_adam_pack:
            result["runtime"]["local_zero3_adam_direct_pack"] = True
        if anonymous_adam:
            result["runtime"]["local_zero3_adam_anonymous_moments"] = True
    if gpu_gradient_mib is not None:
        result["runtime"]["zero3_gpu_gradient_layout"] = (
            model.optimizer.distill_gpu_gradient_layout
        )
    if gradient_stats is not None:
        result["runtime"]["zero3_packed_gradients"] = gradient_stats
    if packed_weight_stats is not None:
        result["runtime"]["zero3_packed_weights"] = {
            **packed_weight_setup,
            **packed_weight_stats,
        }
    if fetch_counts is not None:
        result["runtime"]["zero3_stream_ordered_fetch"] = fetch_counts
    if reduction_counts is not None:
        result["runtime"]["zero3_single_rank_reduction"] = reduction_counts
    if mapped_grad:
        result["runtime"]["zero3_mapped_gradient_updates"] = (
            model.optimizer.distill_mapped_gradient_updates
        )
    if mapped_boundary:
        result["runtime"]["zero3_mapped_boundary_updates"] = (
            model.optimizer.distill_mapped_boundary_updates
        )
    if grad_staging_mib is not None:
        result["runtime"]["zero3_grad_staging_updates"] = (
            model.optimizer.distill_mapped_gradient_updates
        )
        result["runtime"]["zero3_grad_staging_boundary_updates"] = (
            model.optimizer.distill_mapped_boundary_updates
        )
    if fused_adam_subgroups is not None:
        result["runtime"]["fused_cpu_adam_subgroups"] = fused_adam_subgroups
        result["runtime"]["fused_cpu_adam_discard_moment_writes"] = discard_adam
    if direct_partition_load:
        result["runtime"]["local_zero3_direct_weight_load"] = True
        result["runtime"]["local_zero3_verify_during_load"] = verify_during_load
        result["runtime"]["local_zero3_skip_initial_partition_copy"] = True
        result["runtime"]["local_zero3_deferred_partition_bytes"] = (
            deferred_partition_bytes
        )
        result["wall_seconds"]["direct_partition_load_within_setup"] = (
            direct_partition_load_seconds
        )
    if adam_migration_seconds is not None:
        result["wall_seconds"]["resume_adam_migration_within_setup"] = (
            adam_migration_seconds
        )
    if lora:
        result["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        result["frozen_parameter_versions_unchanged"] = True
    if restart_reference is not None:
        from .qualification import check_restart

        restart = check_restart(reference_report, result)
        restart["max_restart_weight_diff"] = live_weight_diff
        restart["resumed_run_sha256"] = identity(result)
        write_json(output / "restart.json", restart)
    if accelerator.is_main_process:
        pending = output / ".run.json.pending"
        write_json(pending, result)
        os.replace(pending, output / "run.json")
    accelerator.end_training()
