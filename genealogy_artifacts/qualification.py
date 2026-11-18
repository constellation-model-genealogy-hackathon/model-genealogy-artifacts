"""Numerical checks and the matched backend selection rule."""

import math
from pathlib import Path

import torch
from safetensors import safe_open

from .frozen import frozen_rows
from .models import load_text
from .packing import collate
from .recipe import checksum, read_json
from .training import assert_xielu, configure_loss


def gradient_samples(model, full):
    samples = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise ValueError(f"No gradient for {name}")
        gradient = parameter.grad.detach().flatten()
        if not full and gradient.numel() > 4096:
            gradient = gradient[:: max(1, gradient.numel() // 4096)]
        samples[name] = gradient.float().cpu().clone()
    return samples


def packed_parity(model, rows, attention, device, chunk_size, test_fused, full_grads):
    count = sum(row["supervised_tokens"] for row in rows)
    kwargs = {"num_items_in_batch": count}
    model.eval()
    model.config.use_cache = False
    model.zero_grad(set_to_none=True)
    activations = [
        module for module in model.modules() if hasattr(module, "_xielu_cuda_obj")
    ]
    fused = [module._xielu_cuda_obj for module in activations]
    if test_fused:
        assert_xielu(model, "fused")
    assert_xielu(model, "reference")
    original = model.forward
    atol = 0.05 if device.type == "cuda" else 1e-5
    rtol = 0.08 if device.type == "cuda" else 1e-4

    def reference():
        result = 0.0
        for row in rows:
            batch = collate([row], device, attention)
            loss = model(**batch, **kwargs).loss
            loss.backward()
            result += loss.item()
        return result, gradient_samples(model, full_grads)

    loss_ref, grads_ref = reference()
    results = {}
    paths = [("dense_packed", False, False), ("trl_chunked", True, False)]
    if test_fused:
        paths.append(("trl_chunked_fused_xielu", True, True))
    try:
        for name, chunked, fused_xielu in paths:
            model.zero_grad(set_to_none=True)
            model.forward = original
            if chunked:
                configure_loss(model, "chunked", chunk_size)
            for module, kernel in zip(activations, fused, strict=True):
                module._xielu_cuda_obj = kernel if fused_xielu else None
            loss = model(**collate(rows, device, attention), **kwargs).loss
            loss.backward()
            torch.testing.assert_close(loss.item(), loss_ref, atol=atol, rtol=rtol)
            diff = 0.0
            for key, gradient in gradient_samples(model, full_grads).items():
                torch.testing.assert_close(
                    gradient, grads_ref[key], atol=atol, rtol=rtol, msg=key
                )
                diff = max(diff, (gradient - grads_ref[key]).abs().max().item())
            results[name] = {"loss": loss.item(), "max_gradient_sample_abs_diff": diff}
    finally:
        model.forward = original
        for module, kernel in zip(activations, fused, strict=True):
            module._xielu_cuda_obj = kernel
        model.zero_grad(set_to_none=True)
    return {"unpacked_loss": loss_ref, "supervised_tokens": count, "paths": results}


def qualify(args, report, initial_weights):
    rows = []
    for row in frozen_rows(
        args.data, report, ["input_ids", "labels", "supervised_tokens"]
    ):
        rows.append(row)
        if len(rows) == args.examples:
            break
    if len(rows) < 2:
        raise ValueError("Packed parity requires at least two examples")
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = load_text(
        args.text_checkpoint, dtype=dtype, attn_implementation=args.attention
    ).to(device)
    checks = packed_parity(
        model,
        rows,
        args.attention,
        device,
        args.chunk_size,
        args.test_fused_xielu,
        model.config.hidden_size < 256,
    )
    return {
        **checks,
        "status": "passed",
        "device": device.type,
        "attention": args.attention,
        "chunk_size": args.chunk_size,
        "dataset_sha256": checksum(Path(args.data) / "dataset.json"),
        "initial_weights": initial_weights,
    }


def check_restart(reference, resumed):
    if (
        reference["contract"] != resumed["contract"]
        or reference["backend"] != resumed["backend"]
        or reference["start_step"] != 0
        or resumed["start_step"] <= 0
        or not (reference["completed"] and resumed["completed"])
    ):
        raise ValueError(
            "Restart check requires a completed reference and a resumed run "
            "with the same contract"
        )
    for left, right in zip(reference["history"], resumed["history"], strict=True):
        if left.keys() != right.keys():
            raise ValueError("Restart has different step metrics")
        for key in left:
            if key in {"loss", "eval_loss"}:
                if not math.isclose(left[key], right[key], rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError(f"Restart diverged at step {left['step']} ({key})")
            elif left[key] != right[key]:
                raise ValueError(f"Restart changed the dataset position ({key})")
    return {
        "status": "passed",
        "backend": reference["backend"],
        "contract": reference["contract"],
    }


def check_restart_weights(reference, resumed):
    reference, resumed = Path(reference) / "weights", Path(resumed) / "weights"
    files = sorted(reference.glob("model*.safetensors"))
    if not files or {path.name for path in files} != {
        path.name for path in resumed.glob("model*.safetensors")
    }:
        raise ValueError("Restart produced a different weight shard inventory")
    max_diff = 0.0
    for shard in files:
        other = resumed / shard.name
        if checksum(shard) == checksum(other):
            continue
        with (
            safe_open(shard, framework="pt", device="cpu") as before,
            safe_open(other, framework="pt", device="cpu") as after,
        ):
            if set(before.keys()) != set(after.keys()):
                raise ValueError(f"Restart produced different tensors in {shard.name}")
            for key in before.keys():
                a, b = before.get_slice(key), after.get_slice(key)
                if a.get_shape() != b.get_shape() or a.get_dtype() != b.get_dtype():
                    raise ValueError(f"Restart changed shape or dtype of {key}")
                shape = a.get_shape()
                size = shape[0] if shape else 1
                for offset in range(0, size, 256):
                    left, right = (
                        (a[offset : offset + 256], b[offset : offset + 256])
                        if shape
                        else (before.get_tensor(key), after.get_tensor(key))
                    )
                    torch.testing.assert_close(
                        left, right, rtol=8e-3, atol=2e-5, msg=key
                    )
                    max_diff = max(
                        max_diff, (left.float() - right.float()).abs().max().item()
                    )
    return max_diff


def select_backend(zero, fsdp, zero_checks, fsdp_checks, numerical):
    if (
        zero["backend"] != "zero3"
        or fsdp["backend"] != "fsdp2"
        or zero["contract"] != fsdp["contract"]
        or zero["dataset_sha256"] != fsdp["dataset_sha256"]
        or zero["contract"]["world_size"] != 8
        or zero["start_step"] != 0
        or fsdp["start_step"] != 0
        or not (zero["completed"] and fsdp["completed"])
        or zero["peak_bf16_tflops_per_device"] != fsdp["peak_bf16_tflops_per_device"]
        or zero["tokens_this_run"] != fsdp["tokens_this_run"]
    ):
        raise ValueError("Benchmark is not a matched, completed eight-GPU comparison")
    contract = zero["contract"]
    expected_path = "dense_packed" if contract["loss"] == "dense" else "trl_chunked"
    if (
        numerical["status"] != "passed"
        or numerical["device"] != "cuda"
        or numerical["initial_weights"] != contract["initial_weights"]
        or numerical["dataset_sha256"] != zero["dataset_sha256"]
        or numerical["attention"] != contract["attention"]
        or numerical["chunk_size"] != contract["chunk_size"]
        or expected_path not in numerical["paths"]
        or (
            contract["xielu"] == "fused"
            and "trl_chunked_fused_xielu" not in numerical["paths"]
        )
    ):
        raise ValueError("Exact-checkpoint numerical qualification is required")

    def passed(run, checks):
        return (
            checks["status"] == "passed"
            and checks["contract"] == run["contract"]
            and checks["backend"] == run["backend"]
            and checks.get("source_parity", False)
            and checks.get("blind_export_load_and_score", False)
        )

    if not passed(zero, zero_checks):
        raise ValueError(
            "ZeRO-3 baseline did not pass restart and export qualification"
        )
    key = "supervised_tokens_per_second_end_to_end"
    gain = fsdp[key] / zero[key] - 1
    return {
        "selected": "fsdp2" if passed(fsdp, fsdp_checks) and gain >= 0.05 else "zero3",
        "fsdp2_throughput_gain": gain,
        "zero3_useful_training_mfu": zero["useful_mfu_training"],
        "fsdp2_useful_training_mfu": fsdp["useful_mfu_training"],
        "useful_training_mfu_target": 0.50,
        "zero3_meets_mfu_target": zero["useful_mfu_training"] >= 0.50,
        "fsdp2_meets_mfu_target": fsdp["useful_mfu_training"] >= 0.50,
    }


def read_benchmark(path):
    return read_json(Path(path) / "run.json")
