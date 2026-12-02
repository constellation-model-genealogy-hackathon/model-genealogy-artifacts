"""Numerical checks and the matched backend selection rule."""

import json
import math
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from safetensors import safe_open

from .attention import FLEX_FA4, fa4_runtime
from .cli_args import HYBRID_CHECKPOINT_SCOPE, SELECTIVE_CHECKPOINT_SCOPES
from .frozen import frozen_rows, verify_frozen_shards
from .lora import attach_lora, resolve_lora
from .models import load_text, text_weight_key
from .normalization import compiled_rmsnorm_forwards
from .packing import STAT_FIELDS, collate, prepare_packs, synthetic_packs
from .recipe import checksum, identity, read_json
from .training import (
    LOCAL_BACKENDS,
    RTX_4090_BF16_TFLOPS,
    checkpoint_decoder_layer,
    configure_loss,
    model_work,
    selective_checkpoint_forwards,
    useful_training_flops,
)
from .xielu import assert_xielu, compiled_xielu


def sample_gradient(name, parameter, full, *, device="cpu"):
    if parameter.grad is None:
        raise ValueError(f"No gradient for {name}")
    gradient = parameter.grad.detach().flatten()
    if not full and gradient.numel() > 4096:
        gradient = gradient[:: max(1, gradient.numel() // 4096)]
    return gradient.to(device=device, dtype=torch.float32, copy=True)


class QualificationGradients:
    def __init__(self, model, full, stream):
        self.model = model
        self.full = full
        self.stream = stream
        self.samples = {}
        self.hooks = []

    def trainable_parameters(self):
        return ((n, p) for n, p in self.model.named_parameters() if p.requires_grad)

    def __enter__(self):
        if self.stream:
            for name, parameter in self.trainable_parameters():
                self.hooks.append(
                    parameter.register_post_accumulate_grad_hook(self.capture(name))
                )
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()

    def capture(self, name):
        def capture_gradient(parameter):
            sample = sample_gradient(
                name, parameter, self.full, device=parameter.device
            )
            if name in self.samples:
                self.samples[name].add_(sample)
            else:
                self.samples[name] = sample
            parameter.grad = None

        return capture_gradient

    def take(self):
        if any(
            p.grad is not None for p in self.model.parameters() if not p.requires_grad
        ):
            raise ValueError(
                "Numerical qualification found gradients on frozen weights"
            )
        parameters = self.trainable_parameters()
        if not self.stream:
            return {
                name: sample_gradient(name, parameter, self.full)
                for name, parameter in parameters
            }
        for name, _ in parameters:
            if name not in self.samples:
                raise ValueError(f"No gradient for {name}")
        samples, self.samples = self.samples, {}
        if not samples:
            return {}
        # Keep only sampled values on the device during backward and use one
        # host transfer for the whole comparison pass.
        sizes = [sample.numel() for sample in samples.values()]
        with torch.no_grad():
            packed = torch.cat(list(samples.values())).cpu()
        return dict(zip(samples, packed.split(sizes), strict=True))


@contextmanager
def qualification_recomputation(model, enabled, *, scope=None, interval=1):
    selective = scope in SELECTIVE_CHECKPOINT_SCOPES
    with ExitStack() as stack:
        if selective or scope == HYBRID_CHECKPOINT_SCOPE:
            for module, forward in selective_checkpoint_forwards(
                model, interval, scope, checkpoint_in_eval=True
            ):
                stack.enter_context(patch.object(module, "forward", forward))
        if selective or (not enabled and scope is None and interval == 1):
            yield
            return
        # Leave the attention children in eval mode so dropout stays off.
        if not model.is_gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            stack.callback(model.gradient_checkpointing_disable)
        for index, layer in enumerate(model.base_model.layers):
            active = checkpoint_decoder_layer(index, interval)
            stack.enter_context(patch.object(layer, "gradient_checkpointing", active))
            if active:
                stack.enter_context(patch.object(layer, "training", True))
        yield


def packed_parity(
    model,
    rows,
    attention,
    device,
    chunk_size,
    test_fused,
    full_grads,
    *,
    stream_grads=None,
    test_fused_loss=False,
    test_compiled_xielu=False,
    checkpoint_scope=None,
    checkpoint_interval=1,
    fused_chunk_multiplier=1,
    compiled_rmsnorm=False,
):
    if stream_grads is None:
        stream_grads = device.type == "cuda"
    model.eval()
    with QualificationGradients(model, full_grads, stream_grads) as gradients:
        return compare_packed_gradients(
            model,
            rows,
            attention,
            device,
            chunk_size,
            test_fused,
            gradients,
            test_fused_loss,
            test_compiled_xielu,
            checkpoint_scope,
            checkpoint_interval,
            fused_chunk_multiplier,
            compiled_rmsnorm,
        )


def compare_packed_gradients(
    model,
    rows,
    attention,
    device,
    chunk_size,
    test_fused,
    gradients,
    test_fused_loss,
    test_compiled_xielu,
    checkpoint_scope,
    checkpoint_interval,
    fused_chunk_multiplier,
    compiled_rmsnorm,
):
    count = sum(row["supervised_tokens"] for row in rows)
    kwargs = {"num_items_in_batch": count}
    model.config.use_cache = False
    model.zero_grad(set_to_none=True)
    activations = [
        module for module in model.modules() if hasattr(module, "_xielu_cuda_obj")
    ]
    fused = [module._xielu_cuda_obj for module in activations]
    original_activations = [module.forward for module in activations]
    if test_fused:
        assert_xielu(model, "fused")
    assert_xielu(model, "reference")
    original = model.forward
    packed_attention = model.config._attn_implementation
    atol = 0.05 if device.type == "cuda" else 1e-5
    rtol = 0.08 if device.type == "cuda" else 1e-4

    def reference():
        model.set_attn_implementation("eager")
        if model.config._attn_implementation != "eager":
            raise ValueError("Could not select independent eager attention")
        result = 0.0
        for row in rows:
            batch = collate([row], device, "eager")
            loss = model(**batch, **kwargs).loss
            loss.backward()
            result += loss.item()
        return result, gradients.take()

    results = {}
    paths = [("dense_packed", "dense"), ("trl_chunked", "chunked")]
    if test_fused_loss:
        paths.append(("liger_fused", "fused"))
    modes = ["reference"]
    if test_fused:
        modes.append("fused")
    if test_compiled_xielu:
        modes.append("compiled")
    original_norms = []
    try:
        with qualification_recomputation(model, device.type == "cuda"):
            loss_ref, grads_ref = reference()
        if compiled_rmsnorm:
            for module, forward in compiled_rmsnorm_forwards(model):
                original_norms.append((module, module.forward))
                module.forward = forward
        model.set_attn_implementation(packed_attention)
        if model.config._attn_implementation != packed_attention:
            raise ValueError("Could not restore the requested packed attention")
        for mode, (name, loss_path) in product(modes, paths):
            model.zero_grad(set_to_none=True)
            model.forward = original
            configure_loss(
                model,
                loss_path,
                chunk_size,
                fused_chunk_multiplier=fused_chunk_multiplier,
            )
            for module, kernel, forward in zip(
                activations, fused, original_activations, strict=True
            ):
                module._xielu_cuda_obj = kernel if mode == "fused" else None
                module.forward = (
                    partial(compiled_xielu(), module) if mode == "compiled" else forward
                )
            batch = collate(
                rows, device, attention, preselect_labels=loss_path == "fused"
            )
            with qualification_recomputation(
                model,
                device.type == "cuda",
                scope=checkpoint_scope,
                interval=checkpoint_interval,
            ):
                loss = model(**batch, **kwargs).loss
                loss.backward()
            torch.testing.assert_close(loss.item(), loss_ref, atol=atol, rtol=rtol)
            diff = 0.0
            for key, gradient in gradients.take().items():
                torch.testing.assert_close(
                    gradient,
                    grads_ref[key],
                    atol=atol,
                    rtol=rtol,
                    msg=lambda detail: f"{name}/{mode}, {key}\n{detail}",
                )
                diff = max(diff, (gradient - grads_ref[key]).abs().max().item())
            key = name if mode == "reference" else f"{name}_{mode}_xielu"
            results[key] = {"loss": loss.item(), "max_gradient_sample_abs_diff": diff}
    finally:
        model.set_attn_implementation(packed_attention)
        model.forward = original
        for module, forward in original_norms:
            module.forward = forward
        for module, kernel, forward in zip(
            activations, fused, original_activations, strict=True
        ):
            module._xielu_cuda_obj = kernel
            module.forward = forward
        model.zero_grad(set_to_none=True)
    return {
        "reference_attention": "eager",
        "unpacked_loss": loss_ref,
        "supervised_tokens": count,
        "tolerances": {"atol": atol, "rtol": rtol},
        "paths": results,
    }


def qualify(args, report, initial_weights, dataset_sha256):
    requested_multiplier = getattr(args, "fused_loss_chunk_multiplier", None)
    test_compiled_xielu = getattr(args, "test_compiled_xielu", False)
    compiled_rmsnorm = getattr(args, "compiled_rmsnorm", False)
    if requested_multiplier is not None and not args.test_fused_loss:
        raise ValueError("--fused-loss-chunk-multiplier requires --test-fused-loss")
    fused_chunk_multiplier = 1 if requested_multiplier is None else requested_multiplier
    synthetic = getattr(args, "synthetic_parity", False)
    if args.examples < 2:
        raise ValueError("Packed parity requires at least two examples")
    rows = []
    if not synthetic:
        rows = list(
            islice(
                frozen_rows(
                    args.data, report, ["input_ids", "labels", "supervised_tokens"]
                ),
                args.examples,
            )
        )
        if len(rows) < 2:
            raise ValueError("Packed parity requires at least two examples")
    device = torch.device(args.device)
    attention_runtime = fa4_runtime(device) if args.attention == FLEX_FA4 else None
    if args.test_fused_loss and device.type != "cuda":
        raise ValueError("Fused loss qualification requires CUDA")
    if test_compiled_xielu and device.type != "cuda":
        raise ValueError("Compiled xIELU qualification requires CUDA")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = load_text(
        args.text_checkpoint, dtype=dtype, attn_implementation=args.attention
    ).to(device)
    if synthetic:
        data = synthetic_packs(
            args.examples, 42, model.lm_head.out_features, "mixed", context=768
        )
        rows = data.rows[: args.examples]
        dataset_sha256 = data.digest
    lora = resolve_lora(args)
    if lora:
        attach_lora(model, lora)
    checks = packed_parity(
        model,
        rows,
        args.attention,
        device,
        args.chunk_size,
        args.test_fused_xielu,
        model.config.hidden_size < 256,
        test_fused_loss=args.test_fused_loss,
        test_compiled_xielu=test_compiled_xielu,
        checkpoint_scope=args.gradient_checkpointing_scope,
        checkpoint_interval=args.gradient_checkpointing_interval,
        fused_chunk_multiplier=fused_chunk_multiplier,
        compiled_rmsnorm=compiled_rmsnorm,
    )
    checks["work_model"] = model_work(model)
    if attention_runtime:
        checks["attention_runtime"] = attention_runtime
    if synthetic:
        checks["synthetic_parity"] = True
    if lora:
        checks["lora"] = lora
    scope = args.gradient_checkpointing_scope
    if scope == HYBRID_CHECKPOINT_SCOPE or scope in SELECTIVE_CHECKPOINT_SCOPES:
        checks["gradient_checkpointing_scope"] = scope
    if args.gradient_checkpointing_interval != 1:
        checks["gradient_checkpointing_interval"] = args.gradient_checkpointing_interval
    if fused_chunk_multiplier != 1:
        checks["fused_loss_chunk_multiplier"] = fused_chunk_multiplier
    if compiled_rmsnorm:
        checks["compiled_rmsnorm"] = True
    return {
        **checks,
        "status": "passed",
        "device": device.type,
        "attention": args.attention,
        "chunk_size": args.chunk_size,
        "dataset_sha256": dataset_sha256,
        "initial_weights": initial_weights,
    }


def check_restart(reference, resumed):
    steps = reference["contract"]["steps"]
    if (
        reference["contract"] != resumed["contract"]
        or reference["backend"] != resumed["backend"]
        or reference["dataset_sha256"] != resumed["dataset_sha256"]
        or reference["start_step"] != 0
        or not 0 < resumed["start_step"] < steps
        or reference["next_step"] != steps
        or resumed["next_step"] != steps
        or len(reference["history"]) != steps
        or len(resumed["history"]) != steps
        or not (reference["completed"] and resumed["completed"])
    ):
        raise ValueError(
            "Restart check requires a completed reference and a resumed run "
            "with the same contract"
        )
    for step, (left, right) in enumerate(
        zip(reference["history"], resumed["history"], strict=True), 1
    ):
        if left["step"] != step or right["step"] != step:
            raise ValueError("Restart history has a missing or duplicate step")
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
        "run_sha256": identity(reference),
    }


def restart_tensor_diff(key, shape, before, after):
    maximum = 0.0
    for offset in range(0, max(1, shape[0]) if shape else 1, 256):
        section = slice(offset, offset + 256) if shape else ()
        left, right = before(section), after(section)
        torch.testing.assert_close(left, right, rtol=8e-3, atol=2e-5, msg=key)
        if left.numel():
            maximum = max(maximum, (left.float() - right.float()).abs().max().item())
    return maximum


def check_restart_weights(reference, resumed):
    reference, resumed = Path(reference), Path(resumed)
    if (reference / "adapter").is_dir():
        reference, resumed = reference / "adapter", resumed / "adapter"
        if read_json(reference / "adapter_config.json") != read_json(
            resumed / "adapter_config.json"
        ):
            raise ValueError("Restart produced a different adapter configuration")
        pattern = "adapter_model.safetensors"
    else:
        reference, resumed = reference / "weights", resumed / "weights"
        pattern = "model*.safetensors"
    files = sorted(reference.glob(pattern))
    if not files or {path.name for path in files} != {
        path.name for path in resumed.glob(pattern)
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
                max_diff = max(
                    max_diff,
                    restart_tensor_diff(
                        key, a.get_shape(), a.__getitem__, b.__getitem__
                    ),
                )
    return max_diff


def check_live_restart_weights(reference, state, *, load_tensor=None):
    files = sorted((Path(reference) / "weights").glob("model*.safetensors"))
    if not files:
        raise ValueError("Restart reference has no full-weight export")
    remaining = set(state)
    max_diff = 0.0
    for shard in files:
        with safe_open(shard, framework="pt", device="cpu") as before:
            for serialized_key in before.keys():
                key = text_weight_key(serialized_key)
                if key not in remaining:
                    raise ValueError(
                        f"Unexpected or duplicate restart tensor {serialized_key}"
                    )
                remaining.remove(key)
                reference_tensor = before.get_slice(serialized_key)
                live_tensor = state[key]
                if load_tensor is not None:
                    live_tensor = load_tensor(key, live_tensor)
                if tuple(reference_tensor.get_shape()) != tuple(live_tensor.shape):
                    raise ValueError(f"Restart changed shape of {key}")
                max_diff = max(
                    max_diff,
                    restart_tensor_diff(
                        key,
                        live_tensor.shape,
                        reference_tensor.__getitem__,
                        live_tensor.__getitem__,
                    ),
                )
                del live_tensor
    if remaining:
        raise ValueError(f"Restart reference is missing tensors {sorted(remaining)}")
    return max_diff


def require_numerical_parity(run, numerical):
    contract = run["contract"]
    expected_path = {
        "dense": "dense_packed",
        "chunked": "trl_chunked",
        "fused": "liger_fused",
    }[contract["loss"]]
    xielu = contract["xielu"]
    expected_xielu_path = f"{expected_path}_{xielu}_xielu"
    scope = contract.get("gradient_checkpointing_scope")
    if (
        numerical["status"] != "passed"
        or numerical["device"] != "cuda"
        or numerical["initial_weights"] != contract["initial_weights"]
        or numerical["dataset_sha256"] != run["dataset_sha256"]
        or numerical.get("lora") != contract.get("lora")
        or (
            "work_model" in numerical
            and numerical["work_model"] != run.get("work_model")
        )
        or numerical["attention"] != contract["attention"]
        or (
            contract["attention"] == FLEX_FA4
            and numerical.get("reference_attention") != "eager"
        )
        or numerical["chunk_size"] != contract["chunk_size"]
        or numerical.get("compiled_rmsnorm", False)
        != contract.get("compiled_rmsnorm", False)
        or (
            contract["loss"] == "fused"
            and numerical.get("fused_loss_chunk_multiplier", 1)
            != contract.get("fused_loss_chunk_multiplier", 1)
        )
        or numerical.get("gradient_checkpointing_scope") != scope
        or numerical.get("gradient_checkpointing_interval", 1)
        != contract.get("gradient_checkpointing_interval", 1)
        or expected_path not in numerical["paths"]
        or (xielu != "reference" and expected_xielu_path not in numerical["paths"])
    ):
        raise ValueError("Exact-checkpoint numerical qualification is required")


def run_is_qualified(run, checks):
    return (
        checks["status"] == "passed"
        and checks["contract"] == run["contract"]
        and checks["backend"] == run["backend"]
        and checks.get("run_sha256") == identity(run)
        and checks.get("source_parity", False)
        and checks.get("blind_export_load_and_score", False)
    )


def select_backend(zero, fsdp, zero_checks, fsdp_checks, numerical):
    if "profiled_step" in zero or "profiled_step" in fsdp:
        raise ValueError("Use unprofiled runs for throughput comparisons")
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
    require_numerical_parity(zero, numerical)
    if not run_is_qualified(zero, zero_checks):
        raise ValueError(
            "ZeRO-3 baseline did not pass restart and export qualification"
        )
    key = "supervised_tokens_per_second_end_to_end"
    gain = fsdp[key] / zero[key] - 1
    return {
        "selected": "fsdp2"
        if run_is_qualified(fsdp, fsdp_checks) and gain >= 0.05
        else "zero3",
        "fsdp2_throughput_gain": gain,
        "zero3_useful_training_mfu": zero["useful_mfu_training"],
        "fsdp2_useful_training_mfu": fsdp["useful_mfu_training"],
        "useful_training_mfu_target": 0.50,
        "zero3_meets_mfu_target": zero["useful_mfu_training"] >= 0.50,
        "fsdp2_meets_mfu_target": fsdp["useful_mfu_training"] >= 0.50,
    }


def check_step_work(counts, context, max_inputs):
    examples, inputs, targets, pairs = counts
    if any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Optimizer-step token counts must be positive integers")
    if not examples <= targets <= inputs - examples:
        raise ValueError("Supervised-token counts disagree with the packed examples")
    shortest, longer = divmod(inputs, examples)
    # The minimum is attained when example lengths differ by at most one token.
    min_pairs = examples * shortest * (shortest + 1) // 2 + longer * (shortest + 1)
    longest = min(context, inputs) if context is not None else inputs
    max_pairs = inputs * (longest + 1) // 2
    if (
        (max_inputs is not None and inputs > max_inputs)
        or (context is not None and inputs > examples * context)
        or not min_pairs <= pairs <= max_pairs
    ):
        raise ValueError("Optimizer-step work exceeds the packed schedule bounds")


def verify_training_schedule(run, dataset):
    dataset = Path(dataset)
    payload = (dataset / "dataset.json").read_bytes()
    if sha256(payload).hexdigest() != run["dataset_sha256"]:
        raise ValueError("Frozen dataset differs from the timed run")
    report = json.loads(payload)
    verify_frozen_shards(dataset, report)
    contract = run["contract"]
    if (
        report["recipe"] != contract["recipe"]
        or report["recipe_sha256"] != contract["recipe_sha256"]
    ):
        raise ValueError("Frozen dataset differs from the timed recipe")
    # Older reports record the resulting schedule hash but omit the requested
    # packing strategy. Either strategy can reconstruct an identical schedule.
    strategies = (run["packing"],) if "packing" in run else ("next-fit", "best-fit")
    for strategy in strategies:
        data = prepare_packs(
            dataset, report, contract["context"], contract["seed"], packing=strategy
        )
        if data.digest == contract["data_schedule"]:
            break
    else:
        raise ValueError("Reconstructed packs disagree with the timed schedule")
    data.epochs = contract["epochs"]
    width = (
        contract["world_size"]
        * contract["micro_batch_packs"]
        * contract["accumulation"]
    )
    packs = min(len(data), contract["steps"] * width)
    if (
        data.steps(width) < contract["steps"]
        or run.get("scheduled_packs", packs) != packs
    ):
        raise ValueError("Reconstructed pack count disagrees with the timed schedule")
    for index, event in enumerate(run["history"]):
        expected = data.statistics(index * width, width)
        if any(event[key] != value for key, value in expected.items()):
            raise ValueError(
                f"Optimizer step {index + 1} disagrees with the frozen packs"
            )


def check_local_performance(run, checks, numerical, *, window=None, dataset=None):
    if "profiled_step" in run:
        raise ValueError("Use an unprofiled run to qualify MFU")
    contract = run["contract"]
    if (
        run["backend"] not in LOCAL_BACKENDS
        or contract["world_size"] != 1
        or "RTX 4090" not in (contract["gpu"] or "")
        or run["peak_bf16_tflops_per_device"] != RTX_4090_BF16_TFLOPS
        or run["start_step"] != 0
        or not run["completed"]
        or run["next_step"] != contract["steps"]
        or not contract["evaluation_schedule"]
    ):
        raise ValueError("Expected a completed RTX 4090 run with the frozen eval set")
    totals = Counter()
    history = run["history"]
    if (
        not history
        or len(history) != contract["steps"]
        or "eval_loss" not in history[-1]
    ):
        raise ValueError("Training history must cover the run and its final evaluation")
    context = contract.get("context")
    pack_width = contract.get("micro_batch_packs", 0) * contract.get("accumulation", 0)
    scheduled = run.get("scheduled_packs")
    if scheduled is not None and (
        type(scheduled) is not int
        or scheduled <= 0
        or not context
        or pack_width <= 0
        or (scheduled + pack_width - 1) // pack_width != len(history)
    ):
        raise ValueError("Scheduled pack count disagrees with the optimizer steps")
    for step, event in enumerate(history, 1):
        if step != event["step"]:
            raise ValueError("Training history has a missing or duplicate step")
        if not math.isfinite(event["loss"]) or (
            "eval_loss" in event and not math.isfinite(event["eval_loss"])
        ):
            raise ValueError("Training history contains nonfinite loss")
        packs = pack_width
        if scheduled is not None:
            packs = min(packs, scheduled - (step - 1) * pack_width)
        counts = tuple(event[key] for key in STAT_FIELDS)
        check_step_work(counts, context, context * packs if context and packs else None)
        totals.update(dict(zip(STAT_FIELDS, counts, strict=True)))
    work = useful_training_flops(run["work_model"], totals)
    if dict(totals) != run["tokens_this_run"] or work != run["useful_training_flops"]:
        raise ValueError(
            "Recorded token or FLOP accounting disagrees with step history"
        )
    wall = run["wall_seconds"]
    phases = (wall["training"], wall["evaluation"], wall["checkpointing"])
    if (
        work <= 0
        or any(not math.isfinite(x) or x <= 0 for x in phases)
        or not math.isfinite(wall["total"])
        or sum(phases) > wall["total"]
    ):
        raise ValueError("Run lacks valid training, evaluation, and checkpoint timings")
    step_seconds = run.get("training_step_seconds")
    if step_seconds is not None and (
        len(step_seconds) != len(history)
        or any(not math.isfinite(t) or t <= 0 for t in step_seconds)
        or not math.isclose(math.fsum(step_seconds), wall["training"], rel_tol=1e-12)
    ):
        raise ValueError("Optimizer-step timings disagree with the training wall time")
    peak = RTX_4090_BF16_TFLOPS * 1e12
    measured = work / (peak * wall["training"])
    end_to_end = work / (peak * wall["total"])
    if not (
        math.isclose(measured, run["useful_mfu_training"], rel_tol=1e-12)
        and math.isclose(end_to_end, run["useful_mfu_end_to_end"], rel_tol=1e-12)
    ):
        raise ValueError("Reported MFU disagrees with the recorded work and timings")
    require_numerical_parity(run, numerical)
    qualified = run_is_qualified(run, checks)
    result = {
        "backend": run["backend"],
        "useful_training_mfu": measured,
        "useful_end_to_end_mfu": end_to_end,
        "useful_training_mfu_target": 0.60,
        "qualification_passed": qualified,
        "meets_mfu_target": qualified and measured >= 0.60,
    }
    if dataset is not None:
        verify_training_schedule(run, dataset)
        result["dataset_schedule_verified"] = True
    if window is not None:
        first, last = window
        if step_seconds is None or not 1 <= first <= last <= len(history):
            raise ValueError(
                "--window requires available timings for the selected steps"
            )
        timings = step_seconds[first - 1 : last]
        selected = history[first - 1 : last]
        seconds = math.fsum(timings)
        result["diagnostic_window"] = {
            "first_step": first,
            "last_step": last,
            "training_seconds": seconds,
            "median_step_seconds": median(timings),
            "useful_training_mfu": sum(
                useful_training_flops(run["work_model"], entry) for entry in selected
            )
            / (seconds * peak),
            "supervised_tokens_per_second": sum(
                entry["supervised_tokens"] for entry in selected
            )
            / seconds,
        }
    return result


def read_benchmark(path):
    return read_json(Path(path) / "run.json")


def synthetic_run_metrics(run, width):
    contract = run["contract"]
    history = run["history"]
    steps = run["training_step_seconds"]
    packs = run["scheduled_packs"]
    if (
        not contract.get("synthetic_packs")
        or not run["completed"]
        or run["start_step"] != 0
        or "profiled_step" in run
        or not len(steps) == len(history) == run["next_step"] == contract["steps"]
        or not (len(steps) - 1) * width < packs <= len(steps) * width
        or any(not math.isfinite(seconds) or seconds <= 0 for seconds in steps)
    ):
        raise ValueError("Expected a complete, unprofiled synthetic run from step zero")
    totals = Counter()
    for index, event in enumerate(history):
        counts = tuple(event[key] for key in STAT_FIELDS)
        step_packs = min(width, packs - index * width)
        context = contract["context"]
        check_step_work(counts, context, context * step_packs)
        if event["step"] != index + 1 or not math.isfinite(event["loss"]):
            raise ValueError("Synthetic run history has invalid steps or loss")
        totals.update(dict(zip(STAT_FIELDS, counts, strict=True)))

    work = useful_training_flops(run["work_model"], totals)
    wall = run["wall_seconds"]
    training = math.fsum(steps)
    peak = contract["world_size"] * run["peak_bf16_tflops_per_device"] * 1e12
    if (
        work <= 0
        or work != run["useful_training_flops"]
        or totals != run["tokens_this_run"]
        or not math.isclose(training, wall["training"], rel_tol=1e-12)
        or not math.isfinite(wall["total"])
        or wall["total"] < training
        or not math.isfinite(peak)
        or peak <= 0
    ):
        raise ValueError("Synthetic run has inconsistent work or wall time")
    metrics = {
        "useful_mfu_training": work / (peak * training),
        "useful_mfu_end_to_end": work / (peak * wall["total"]),
        "supervised_tokens_per_second_training": totals["supervised_tokens"] / training,
        "supervised_tokens_per_second_end_to_end": (
            totals["supervised_tokens"] / wall["total"]
        ),
    }
    if any(
        not math.isclose(run[key], value, rel_tol=1e-12)
        for key, value in metrics.items()
    ):
        raise ValueError("Synthetic throughput disagrees with the work and timing")
    return {
        **metrics,
        "training_step_seconds": steps,
        "training_step_mfu": [
            useful_training_flops(run["work_model"], event) / (peak * seconds)
            for event, seconds in zip(history, steps, strict=True)
        ],
        "median_step_seconds": median(steps),
        "peak_allocated_bytes": run["peak_allocated_bytes"],
        "peak_reserved_bytes": run["peak_reserved_bytes"],
        "peak_process_rss_bytes": run["peak_process_rss_bytes"],
    }


def compare_synthetic_runs(reference, candidate):
    left, right = reference["contract"], candidate["contract"]

    def effective_batch(contract):
        return (
            contract["world_size"]
            * contract["micro_batch_packs"]
            * contract["accumulation"]
        )

    contract_keys = (
        "initial_weights",
        "data_schedule",
        "context",
        "epochs",
        "steps",
        "synthetic_packs",
        "gpu",
        "world_size",
    )
    run_keys = (
        "dataset_sha256",
        "scheduled_packs",
        "work_model",
        "peak_bf16_tflops_per_device",
    )
    width = effective_batch(left)
    if (
        width < 1
        or width != effective_batch(right)
        or any(left[key] != right[key] for key in contract_keys)
        or any(reference[key] != candidate[key] for key in run_keys)
    ):
        raise ValueError("Runs must use the same weights, GPU, packed order, and batch")
    ref_metrics = synthetic_run_metrics(reference, width)
    new_metrics = synthetic_run_metrics(candidate, width)
    losses = []
    for previous, current in zip(
        reference["history"], candidate["history"], strict=True
    ):
        if any(previous[key] != current[key] for key in STAT_FIELDS):
            raise ValueError("Matched runs have different work per optimizer step")
        losses.append(abs(previous["loss"] - current["loss"]))
    result = {
        "initial_weights": left["initial_weights"],
        "data_schedule": left["data_schedule"],
        "effective_packs_per_update": width,
        "scheduled_packs": reference["scheduled_packs"],
        "reference_run_sha256": identity(reference),
        "candidate_run_sha256": identity(candidate),
        "reference": ref_metrics,
        "candidate": new_metrics,
        "training_speedup": (
            new_metrics["supervised_tokens_per_second_training"]
            / ref_metrics["supervised_tokens_per_second_training"]
        ),
        "max_step_loss_abs_diff": max(losses),
    }
    if "final_weight_sha256" in reference and "final_weight_sha256" in candidate:
        result["final_weights_bitwise_equal"] = (
            reference["final_weight_sha256"] == candidate["final_weight_sha256"]
        )
    return result
