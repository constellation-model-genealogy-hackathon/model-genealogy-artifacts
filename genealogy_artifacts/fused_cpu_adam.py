"""Fuse BF16 gradient clipping and CPU AdamW for local ZeRO-3."""

import ctypes
import os
import shlex
import subprocess
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import torch


def supports_fused_cpu_adam(*, exponent_escape=False, implicit_sign=False):
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return False
    required = {"avx2", "avx512f", "avx512bw", "avx512vl", "fma"}
    if exponent_escape:
        required.update(("avx512_vbmi2", "popcnt"))
    if implicit_sign:
        required.add("bmi2")
    flags = [
        line.split(":", 1)[1].split()
        for line in cpuinfo.read_text().splitlines()
        if line.startswith("flags")
    ]
    return bool(flags) and all(required.issubset(cpu) for cpu in flags)


@lru_cache(maxsize=None)
def load_cpu_adam_library(name, *, exponent_escape=False, implicit_sign=False):
    if not supports_fused_cpu_adam(
        exponent_escape=exponent_escape, implicit_sign=implicit_sign
    ):
        required = ["AVX-512BW", "AVX-512VL"]
        if exponent_escape:
            required.extend(("AVX-512 VBMI2", "POPCNT"))
        if implicit_sign:
            required.append("BMI2")
        raise ValueError("Fused CPU AdamW requires Linux with " + ", ".join(required))
    codec_flags = []
    if exponent_escape:
        codec_flags.extend(
            ("-mavx512vbmi2", "-mpopcnt", "-DDISTILL_MOMENT_EXPONENT_ESCAPE")
        )
    if implicit_sign:
        codec_flags.extend(("-mbmi2", "-DDISTILL_MOMENT_IMPLICIT_SIGN"))
    source = Path(__file__).with_name(name + ".cpp")
    with TemporaryDirectory(prefix="apertus-cpu-adam-") as build:
        library = Path(build) / "cpu_adam.so"
        compiler = shlex.split(os.environ.get("CXX") or "c++")
        try:
            subprocess.run(
                [
                    *compiler,
                    "-std=c++20",
                    "-O3",
                    "-mavx2",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mfma",
                    "-fopenmp",
                    "-fPIC",
                    "-shared",
                    *codec_flags,
                    str(source),
                    "-o",
                    str(library),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "Fused CPU AdamW needs a C++ compiler with OpenMP: "
                + (getattr(exc, "stderr", None) or str(exc))
            ) from exc
        return ctypes.CDLL(str(library))


@lru_cache(maxsize=1)
def load_fused_cpu_adam():
    update = load_cpu_adam_library("fused_cpu_adam").adam
    update.argtypes = [
        *([ctypes.c_void_p] * 4),
        ctypes.c_size_t,
        *([ctypes.c_float] * 6),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    update.restype = ctypes.c_int
    return update


def _bf16_cpu_contiguous(tensor):
    return (
        tensor is not None
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


def configure_fused_cpu_adam(
    zero,
    compressed_moments=None,
    *,
    discard_moments=False,
    num_threads=None,
    packed_weights=None,
):
    optimizer = zero.optimizer
    if not (optimizer.adam_w_mode and not optimizer.fp32_optimizer_states):
        raise ValueError("Fused CPU AdamW requires BF16 DeepSpeed CPU AdamW")
    update = load_fused_cpu_adam()
    stock_clip = zero.unscale_and_clip_grads
    stock_step = optimizer.step.__func__.__wrapped__
    pending = None
    subgroups = {"fused": 0, "stock": 0, "stock_tail_elements": 0}
    gpu_gradients = getattr(zero, "distill_unstaged_gpu_gradients", {})
    streamed_gpu_gradients = getattr(zero, "distill_streamed_gpu_gradients", {})
    if packed_weights is not None and (
        compressed_moments is None
        or compressed_moments.cuda_adam is None
        or discard_moments
    ):
        raise ValueError("Packed weights require streamed retained AdamW")
    direct_gradients = {}
    if compressed_moments is not None and compressed_moments.cuda_adam is not None:

        def load_resident(source, begin, destination, error=None):
            destination.copy_(source[begin : begin + destination.numel()])

        for index, gradient in streamed_gpu_gradients.items():
            direct_gradients[index] = partial(load_resident, gradient)
        packed = getattr(zero, "distill_packed_gradients", None)
        for index in getattr(zero, "distill_packed_gradient_groups", ()):
            master = zero.fp32_partitioned_groups_flat[index]
            if packed_weights is None and not master.is_pinned():
                continue
            layout = []
            start = 0
            for param in zero.fp16_groups[index]:
                stop = start + param.partition_numel()
                layout.append((param.ds_id, start, stop))
                start = stop
            if start != master.numel():
                raise ValueError("Packed gradients differ from the AdamW subgroup")
            direct_gradients[index] = partial(packed.load_subgroup_tile, tuple(layout))
        zero.distill_direct_gradients = direct_gradients
    if gpu_gradients:
        from .cuda_adam import CudaAdam

        cuda_adam = CudaAdam()
        cuda_counter = "cuda_cold" if discard_moments else "cuda_retained"
        subgroups[cuda_counter] = 0

    def capture_clip(subgroup, total_norm):
        nonlocal pending
        if pending is not None:
            raise RuntimeError("Previous CPU AdamW subgroup was not updated")
        parameter = zero.fp32_partitioned_groups_flat[subgroup]
        gradient = gpu_gradients.get(subgroup, parameter.grad)
        load_gradient = direct_gradients.get(subgroup)
        if (
            subgroup not in gpu_gradients
            and load_gradient is None
            and (
                (
                    packed_weights is None
                    and (parameter.numel() < 16 or not _bf16_cpu_contiguous(parameter))
                )
                or not _bf16_cpu_contiguous(gradient)
            )
        ):
            if packed_weights is not None:
                raise RuntimeError("Packed AdamW subgroup is missing its gradient")
            stock_clip(subgroup, total_norm)
            return
        scale = zero.loss_scale
        if zero.clip_grad > 0:
            clip = ((total_norm / scale) + 1e-6) / zero.clip_grad
            scale = torch.clamp(clip, min=1.0) * scale
        pending = subgroup, parameter, gradient, float(1.0 / scale), load_gradient

    @torch.no_grad()
    def step(optimizer, closure=None):
        nonlocal pending
        if pending is None:
            if compressed_moments is not None:
                compressed_moments.prepare_stock(optimizer)
            result = stock_step(optimizer, closure)
            if compressed_moments is not None:
                compressed_moments.store_stock(optimizer)
            subgroups["stock"] += 1
            return result
        subgroup, parameter, gradient, scale, load_gradient = pending
        pending = None
        groups = [group for group in optimizer.param_groups if group["params"]]
        if (
            closure is not None
            or len(groups) != 1
            or len(groups[0]["params"]) != 1
            or groups[0]["params"][0] is not parameter
            or not groups[0]["bias_correction"]
        ):
            raise RuntimeError("Unexpected DeepSpeed AdamW subgroup")
        group = groups[0]
        state = optimizer.state[parameter]
        step_number = state.get("step", 0) + 1
        hyperparameters = (
            group["lr"],
            *group["betas"],
            group["eps"],
            group["weight_decay"],
        )
        threads = num_threads if num_threads is not None else torch.get_num_threads()

        def update_part(weight, gradient, moments):
            size = weight.numel()
            prefix = size - size % 16
            if prefix:
                if gradient.is_cuda:
                    cuda_adam.update(
                        weight.view(-1)[:prefix],
                        gradient.view(-1)[:prefix],
                        tuple(
                            t.view(-1)[:prefix] if t is not None else None
                            for t in moments
                        ),
                        step_number,
                        scale,
                        *hyperparameters,
                    )
                elif update(
                    weight.data_ptr(),
                    gradient.data_ptr(),
                    *(
                        tensor.data_ptr() if tensor is not None else None
                        for tensor in moments
                    ),
                    prefix,
                    scale,
                    *hyperparameters,
                    step_number,
                    threads,
                ):
                    raise RuntimeError("Fused CPU AdamW rejected the subgroup")
            if prefix != size:
                # Preserve the stock scalar update and its rounding.
                weight_tail, gradient_tail = (
                    tensor.view(-1)[prefix:] for tensor in (weight, gradient)
                )
                retained_tail = tuple(
                    tensor.view(-1)[prefix:] if tensor is not None else None
                    for tensor in moments
                )
                momentum, variance = (
                    tensor.cpu()
                    if tensor is not None
                    else torch.empty_like(weight_tail)
                    for tensor in retained_tail
                )
                if step_number == 1:
                    momentum.zero_()
                    variance.zero_()
                optimizer.ds_opt_adam.adam_update(
                    optimizer.opt_id,
                    step_number,
                    *hyperparameters,
                    True,
                    weight_tail,
                    gradient_tail.cpu() * scale,
                    momentum,
                    variance,
                )
                if gradient.is_cuda:
                    for dest, value in zip(
                        retained_tail, (momentum, variance), strict=True
                    ):
                        if dest is not None:
                            dest.copy_(value)
                subgroups["stock_tail_elements"] += size - prefix

        if discard_moments:
            if state:
                raise ValueError(
                    "Discarding fused CPU AdamW moments requires a cold update"
                )
            update_part(parameter, gradient, (None, None))
            torch.autograd.graph.increment_version(parameter)
        elif gradient is not None and gradient.is_cuda:
            for key in ("exp_avg", "exp_avg_sq"):
                # PyTorch maps restored optimizer state to the CPU master
                # parameter. Return only these moments to CUDA on first use.
                state[key] = (
                    state[key].to(gradient.device)
                    if key in state
                    else torch.empty_like(gradient)
                )
            moments = state["exp_avg"], state["exp_avg_sq"]
            if packed_weights is None:
                update_part(parameter, gradient, moments)
            else:
                capacity = packed_weights.tile_elements
                buffer = cuda_adam.weight_buffer(
                    min(capacity, parameter.numel()), gradient.device
                )
                for begin in range(0, parameter.numel(), capacity):
                    end = min(begin + capacity, parameter.numel())
                    weights = buffer[: end - begin]
                    packed_weights.load(subgroup, begin, weights)
                    prefix = end - (end - begin) % 16
                    if prefix > begin:
                        cuda_adam.update_device(
                            weights[: prefix - begin],
                            gradient[begin:prefix],
                            tuple(moment[begin:prefix] for moment in moments),
                            step_number,
                            scale,
                            *hyperparameters,
                        )
                    if prefix < end:
                        tail = weights[prefix - begin :]
                        staged = tail.cpu()
                        update_part(
                            staged,
                            gradient[prefix:end],
                            tuple(moment[prefix:end] for moment in moments),
                        )
                        tail.copy_(staged)
                    packed_weights.save(subgroup, begin, weights)
                packed_weights.finish()
            torch.autograd.graph.increment_version((parameter, *moments))
        elif compressed_moments is not None:
            compressed_moments.update(
                parameter,
                state,
                update_part,
                native_update=(update, (scale, *hyperparameters), step_number),
                load_gradient=load_gradient,
                resident_gradient=subgroup in streamed_gpu_gradients,
                load_weight=partial(packed_weights.load, subgroup)
                if packed_weights
                else None,
                save_weight=partial(packed_weights.save, subgroup)
                if packed_weights
                else None,
            )
            torch.autograd.graph.increment_version(parameter)
        else:
            # The fused prefix overwrites cold moments. A pre-step hook may
            # also have supplied file-backed moments with step equal to zero.
            if not state:
                state.update(
                    exp_avg=torch.empty_like(parameter),
                    exp_avg_sq=torch.empty_like(parameter),
                )
            moments = state["exp_avg"], state["exp_avg_sq"]
            if any(
                not _bf16_cpu_contiguous(tensor) or tensor.shape != parameter.shape
                for tensor in moments
            ):
                raise ValueError("Fused CPU AdamW moment layout changed")
            update_part(parameter, parameter.grad, moments)
            torch.autograd.graph.increment_version((parameter, *moments))
        state["step"] = step_number
        if gradient is not None and gradient.is_cuda:
            subgroups[cuda_counter] += 1
        subgroups["fused"] += 1
        return None

    zero.unscale_and_clip_grads = capture_clip
    # Keep PyTorch's pre/post hooks for temporary moment storage and release.
    optimizer.step = MethodType(optimizer.profile_hook_step(step), optimizer)
    return subgroups
