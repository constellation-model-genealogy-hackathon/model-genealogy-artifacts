"""Compare the two BF16 loss implementations on a released Gemma GRPO scoring pack."""

import argparse
import json
import statistics
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# The pinned Transformers import emits a documentation diagnostic on stdout.
with redirect_stdout(sys.stderr):
    import torch

    from genealogy_artifacts import posttrain_updates as updates
    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory
    from genealogy_artifacts.posttrain_weights import GEMMA_TEXT, read_config
    from scripts.qualify_gemma_served_policy import released_model


@torch.no_grad()
def compare_tensors(tensors, reference, device):
    # Keep the reference on the host and bound the comparison's device workspace.
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    maxima = []
    names = []
    for name, value in tensors:
        if value is None:
            raise ValueError(f"Missing comparison tensor {name}")
        left = reference[name].reshape(-1)
        right = value.detach().reshape(-1)
        maximum = torch.zeros((), device=device)
        for start in range(0, right.numel(), 2**22):
            chunk = slice(start, start + 2**22)
            x, y = left[chunk].to(device).float(), right[chunk].float()
            difference = y - x
            sums += torch.stack(
                (
                    x.square().sum(),
                    y.square().sum(),
                    difference.square().sum(),
                    (x * y).sum(),
                )
            ).double()
            maximum = torch.maximum(maximum, difference.abs().max())
        maxima.append(maximum)
        names.append(name)
    ref, observed, squared_error, product = sums.cpu().tolist()
    maxima = torch.stack(maxima).cpu()
    index = maxima.argmax().item()
    return dict(
        relative_l2=(squared_error / max(ref, 1e-30)) ** 0.5,
        global_reference_norm=ref**0.5,
        global_norm=observed**0.5,
        cosine=product / max((ref * observed) ** 0.5, 1e-30),
        max_abs=maxima[index].item(),
        max_abs_tensor=names[index],
    )


def backward_variant(name, compare_global_backward):
    if not compare_global_backward:
        return nullcontext()
    from genealogy_artifacts import gemma_global_attention as wide

    baseline = wide.packed_global_bmm_backward

    def run(*args, **kwargs):
        return baseline(*args, **(kwargs | {"fused_weights": name == "fused"}))

    return patch.object(wide, "packed_global_bmm_backward", run)


def full_gradient_controls(model, spec, rows, variants, compare_global_backward):
    def parameter_gradients():
        return (
            (name, p.grad) for name, p in model.named_parameters() if p.requires_grad
        )

    reference = {}
    results = []
    candidate = "fused" if compare_global_backward else "compiled"
    for repeat, name in enumerate(("eager", "eager", candidate, candidate)):
        model.zero_grad(set_to_none=True)
        head = {}

        def nll(logits, targets, temperature):
            head["capped_logits"] = logits.detach()

            def save(gradient):
                head["logit_gradient"] = gradient.detach()

            logits.register_hook(save)
            return variants[name](logits, targets, temperature)

        with (
            patch.object(updates, "_compiled_token_nll", nll),
            backward_variant(name, compare_global_backward),
        ):
            objective, _ = updates.rl_objective(model, None, spec, rows, None)
            (objective / 2048).backward()
        if repeat == 0:
            reference.update(
                (key, value.detach().cpu()) for key, value in parameter_gradients()
            )
            reference.update((key, value.detach().cpu()) for key, value in head.items())
        else:
            results.append(
                dict(
                    variant=name,
                    repeat=repeat,
                    all_parameter_gradients=compare_tensors(
                        parameter_gradients(), reference, model.device
                    ),
                    **{
                        k: compare_tensors([(k, v)], reference, model.device)
                        for k, v in head.items()
                    },
                )
            )
        head.clear()
        del objective
    return results


@torch.no_grad()
def global_backward_components(checkpoint, lengths=(2048, 8192, 16384)):
    """Time the wide global layer's backward with unchanged saved Q, K and V."""
    from genealogy_artifacts.gemma_global_attention import _PackedGlobalAttention

    config = read_config(checkpoint).get_text_config()
    if (
        config.model_type not in GEMMA_TEXT
        or "full_attention" not in config.layer_types
    ):
        raise ValueError("Expected a Gemma text policy with global attention")
    layer = config.per_layer_config[config.layer_types.index("full_attention")]
    heads, kv, dim = (
        layer.num_attention_heads,
        layer.num_key_value_heads,
        layer.head_dim,
    )
    if dim != 512:
        raise ValueError("Expected a Gemma text policy with 512-wide global attention")
    results = []
    for length in lengths:
        generator = torch.Generator(device="cuda").manual_seed(1729)

        def values(n):
            return torch.randn(
                1,
                n,
                length,
                dim,
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )

        q, k, v, grad = (
            values(heads) * dim**-0.5,
            values(kv),
            values(kv),
            values(heads) * dim**-0.5,
        )
        ctx = SimpleNamespace(
            saved_tensors=(q, k, v), boundaries=(0, length), scale=1.0
        )
        measurements = {name: [] for name in ("eager", "fused")}
        peaks = {name: [] for name in measurements}
        deltas = {}
        for repeat in range(4):
            for name in measurements if repeat % 2 == 0 else reversed(measurements):
                ctx.fused_weights = name == "fused"
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                allocated = torch.cuda.memory_allocated()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                gradients = _PackedGlobalAttention.backward(ctx, grad)[:3]
                end.record()
                end.synchronize()
                if repeat:
                    measurements[name].append(begin.elapsed_time(end))
                    peaks[name].append(
                        (torch.cuda.max_memory_allocated() - allocated) / 2**30
                    )
                elif name == "eager":
                    reference = [tensor.cpu() for tensor in gradients]
                else:
                    for key, actual, expected in zip(
                        ("q", "k", "v"), gradients, reference, strict=True
                    ):
                        target = expected.to(actual.device).float()
                        difference = actual.float() - target
                        deltas[key] = dict(
                            max_abs=difference.abs().max().item(),
                            relative_l2=(difference.norm() / target.norm()).item(),
                        )
                        del target, difference
                del gradients
        results.append(
            dict(
                context=length,
                heads=heads,
                kv_heads=kv,
                width=dim,
                deltas=deltas,
                variants={
                    name: dict(
                        ms=times,
                        median_ms=statistics.median(times),
                        extra_peak_gib=max(peaks[name]),
                    )
                    for name, times in measurements.items()
                },
            )
        )
    return results


def measure(checkpoint, *, full_gradients=False, compare_global_backward=False):
    model = released_model(checkpoint)
    if model.config.model_type not in GEMMA_TEXT:
        raise ValueError("Expected a released Gemma text backbone")
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    updates.set_policy_scoring_mode(model)
    task = Task("synthetic-scoring", [])
    generator = torch.Generator().manual_seed(7101)
    length, stride = (8192, 8) if compare_global_backward else (2048, 2)
    rows = [
        (
            Trajectory(
                task,
                torch.randint(32, 12000, (length,), generator=generator).tolist(),
                [i % stride == stride - 1 for i in range(length)],
                reward=reward,
            ),
            advantage,
        )
        for reward, advantage in ((0, -1.0), (1, 1.0))
    ]
    spec = dict(
        logprob_backend="packed",
        temperature=0.8,
        clip_ratio=0.2,
        compile_policy_loss=True,
    )
    variants = {"eager": updates._token_nll, "compiled": updates._compiled_token_nll}
    elapsed, peaks, checks = {}, {}, {}
    with updates.sft_attention(model, fused_global_backward=compare_global_backward):
        kernels = {
            layer.self_attn.layer_type: layer.self_attn._packed_backend
            for layer in model.base_model.layers
        }
        if (
            compare_global_backward
            and kernels["full_attention"] != "TRITON_FUSED_BMM_BACKWARD"
        ):
            raise ValueError(
                f"Expected the tiled global attention backward, found {kernels}"
            )
        if compare_global_backward:
            # Both variants use identical loss, batching and checkpointing.
            variants = {"eager": updates._token_nll, "fused": updates._token_nll}
        if full_gradients:
            return full_gradient_controls(
                model, spec, rows, variants, compare_global_backward
            )
        for repetition in range(4):
            order = variants if repetition % 2 == 0 else reversed(variants)
            for name in order:
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

                with (
                    patch.object(updates, "_compiled_token_nll", variants[name]),
                    backward_variant(name, compare_global_backward),
                ):
                    begin.record()
                    objective, logps = updates.rl_objective(
                        model, None, spec, rows, None
                    )
                    (objective / 2048).backward()
                    end.record()
                end.synchronize()
                if repetition:
                    elapsed.setdefault(name, []).append(begin.elapsed_time(end))
                    peaks.setdefault(name, []).append(
                        torch.cuda.max_memory_allocated() - before
                    )
                else:
                    # Sample each gradient without storing another full copy.
                    checks[name] = (
                        logps.cpu(),
                        [
                            p.grad.flatten()[:: max(1, p.numel() // 128)][:128]
                            .detach()
                            .cpu()
                            .float()
                            for p in model.parameters()
                            if p.requires_grad
                        ],
                    )
    logp_eager, grad_eager = checks["eager"]
    candidate = "fused" if compare_global_backward else "compiled"
    logp_compiled, grad_compiled = checks[candidate]
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        parameters=sum(p.numel() for p in model.parameters()),
        checkpointed=True,
        attention_backends=kernels,
        comparison="global_attention_backward" if compare_global_backward else "loss",
        transcript_positions=2 * length,
        action_positions=2048,
        max_logprob_delta=(logp_eager - logp_compiled).abs().max().item(),
        max_sampled_parameter_gradient_delta=max(
            (a - b).abs().max().item()
            for a, b in zip(grad_eager, grad_compiled, strict=True)
        ),
        measurements={
            key: dict(
                milliseconds=values,
                median_ms=statistics.median(values),
                peak_above_model_gib=max(peaks[key]) / 2**30,
            )
            for key, values in elapsed.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument(
        "--full-gradients",
        action="store_true",
        help="Compare every gradient against an eager backward repeat",
    )
    cases.add_argument(
        "--compare-global-backward",
        action="store_true",
        help="Time the tiled attention gradient on two 8,192-token transcripts",
    )
    cases.add_argument(
        "--full-global-gradients",
        action="store_true",
        help="Compare all long-pack gradients with repeated eager and fused backwards",
    )
    cases.add_argument(
        "--global-backward-only",
        action="store_true",
        help="Benchmark one wide layer at 2k, 8k and 16k context",
    )
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        if args.global_backward_only:
            result = global_backward_components(args.checkpoint)
        else:
            result = measure(
                args.checkpoint,
                full_gradients=args.full_gradients or args.full_global_gradients,
                compare_global_backward=args.compare_global_backward
                or args.full_global_gradients,
            )
    print(json.dumps(result, indent=2))
