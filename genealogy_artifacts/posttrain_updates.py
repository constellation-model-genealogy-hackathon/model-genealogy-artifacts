"""Packed-next-token objectives for SFT and grouped policy updates."""

import math
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from time import perf_counter

import torch
import torch.nn.functional as F

from .attention import (
    FLEX_FA4,
    fa4_runtime,
    probe_gemma_layer,
    register_packed_attention,
)
from .fused_loss import patch_fused_loss
from .packing import best_fit_packs, collate
from .posttrain_data import Example
from .posttrain_rollouts import Trajectory, padded, rollout
from .posttrain_weights import GEMMA_TEXT
from .tokenization import IGNORE


def synchronise(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


def slices(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def schedule_lr(spec, step):
    warmup = spec["warmup_steps"]
    if step < warmup:
        return spec["lr"] * (step + 1) / warmup
    progress = (step - warmup) / (spec["steps"] - warmup)
    curve = {
        "constant": 1.0,
        "linear": 1 - progress,
        "cosine": (1 + math.cos(math.pi * progress)) / 2,
    }
    return spec["lr"] * curve[spec["schedule"]]


SELECTED_HEAD_TYPES = {"llama", "qwen2", "qwen3"}


def _token_nll(logits, targets, temperature):
    scores = logits.float()
    if temperature != 1:
        scores = scores / temperature
    return F.cross_entropy(scores, targets, reduction="none")


_compiled_token_nll = torch.compile(_token_nll, fullgraph=True, dynamic=True)


class _ChunkedPolicyNLL(torch.autograd.Function):
    """Recompute each vocabulary tile in backward, retaining only the input logits."""

    @staticmethod
    def forward(ctx, logits, targets, temperature, rows_per_chunk, nll):
        ctx.save_for_backward(logits, targets)
        ctx.temperature = temperature
        ctx.rows_per_chunk = rows_per_chunk
        ctx.nll = nll
        return torch.cat(
            [
                nll(values, labels, temperature)
                for values, labels in zip(
                    logits.split(rows_per_chunk),
                    targets.split(rows_per_chunk),
                    strict=True,
                )
            ]
        )

    @staticmethod
    def backward(ctx, derivatives):
        logits, targets = ctx.saved_tensors
        gradient = torch.empty_like(logits)
        for start in range(0, len(targets), ctx.rows_per_chunk):
            rows = slice(start, start + ctx.rows_per_chunk)
            with torch.enable_grad():
                values = logits[rows].detach().requires_grad_(True)
                losses = ctx.nll(values, targets[rows], ctx.temperature)
                (partial,) = torch.autograd.grad(losses, values, derivatives[rows])
            gradient[rows].copy_(partial)
        return gradient, None, None, None, None


def gemma_policy_nll(logits, targets, temperature, *, nll=_token_nll):
    # One tile of temperature-scaled FP32 logits occupies at most 256 MiB.
    rows_per_chunk = max(1, (256 << 20) // (4 * logits.shape[-1]))
    if len(targets) <= rows_per_chunk:
        return nll(logits, targets, temperature)
    return _ChunkedPolicyNLL.apply(logits, targets, temperature, rows_per_chunk, nll)


def token_logps(
    model,
    token_rows,
    target_mask,
    pad_id,
    temperature=1,
    *,
    backend="dense",
    forward=None,
    nll=_token_nll,
):
    forward = model if forward is None else forward
    inputs, attention = padded(token_rows, pad_id, model.device)
    mask, _ = padded(target_mask, False, model.device)
    mask = mask[:, 1:].bool()
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"
    ):
        if backend == "selected" and (
            model.config.model_type
            in {"llama", "gpt_oss", "apertus1p5_text", *GEMMA_TEXT}
        ):
            positions = mask.any(dim=0).nonzero().flatten()
            logits = forward(
                input_ids=inputs,
                attention_mask=attention,
                use_cache=False,
                logits_to_keep=positions,
            ).logits
            selected = logits[mask[:, positions]]
        elif backend == "selected":
            if model.config.model_type not in SELECTED_HEAD_TYPES:
                raise ValueError(
                    f"Selected LM head is unverified for {model.config.model_type}"
                )
            hidden = model.base_model(
                input_ids=inputs,
                attention_mask=attention,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            selected = model.get_output_embeddings()(hidden[:, :-1][mask])
        else:
            logits = forward(
                input_ids=inputs, attention_mask=attention, use_cache=False
            ).logits
            selected = logits[:, :-1][mask]
    return -nll(selected, inputs[:, 1:][mask], temperature)


def packed_sft_window(config):
    text = config.get_text_config()
    if text.model_type in GEMMA_TEXT:
        widths = {"sliding_attention": 256, "full_attention": 512}
        if (
            set(text.layer_types) != widths.keys()
            or any(
                text.per_layer_config[i].head_dim != widths[layer]
                for i, layer in enumerate(text.layer_types)
            )
            or text.use_bidirectional_attention == "all"
            or text.attention_dropout
            or not isinstance(text.sliding_window, int)
            or text.sliding_window < 1
        ):
            raise ValueError("Unsupported packed Gemma text attention configuration")
    elif text.model_type not in {"apertus1p5_text", "gpt_oss", *SELECTED_HEAD_TYPES}:
        raise ValueError(f"Packed FA4 SFT does not support {text.model_type}")
    return (
        getattr(text, "sliding_window", None)
        if "sliding_attention" in (getattr(text, "layer_types", None) or ())
        else None
    )


def packed_attention_runtime(config, device, *, fused_global_backward=False):
    window = packed_sft_window(config)
    runtime = fa4_runtime(device)
    text = config.get_text_config()
    if text.model_type not in GEMMA_TEXT:
        if fused_global_backward:
            raise ValueError("Fused global backward requires packed Gemma attention")
        return runtime
    layers = {}
    for i, kind in enumerate(text.layer_types):
        cfg = text.per_layer_config[i]
        selected = probe_gemma_layer(
            device,
            text.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            window if kind == "sliding_attention" else None,
            fused_global_backward=fused_global_backward and kind == "full_attention",
        )
        if selected != layers.setdefault(kind, selected):
            raise ValueError(f"Inconsistent Gemma head geometry for {kind}")
    return {
        **runtime,
        "kernel_backend": "per_layer",
        "kernel_family": "FlexAttention",
        "layers": layers,
    }


@contextmanager
def sft_attention(model, *, fused_loss=False, fused_global_backward=False):
    if model.device.type != "cuda":
        yield
        return
    runtime = packed_attention_runtime(
        model.config, model.device, fused_global_backward=fused_global_backward
    )
    register_packed_attention(FLEX_FA4)
    previous = model.config._attn_implementation
    original_forward = model.forward
    model.set_attn_implementation(FLEX_FA4)
    try:
        if model.config._attn_implementation != FLEX_FA4:
            raise RuntimeError("The model did not select packed FA4")
        if fused_loss:
            patch_fused_loss(model)
        if "layers" in runtime:
            model._packed_sliding_tile = tuple(
                runtime["layers"]["sliding_attention"]["block_size"]
            )
            for layer in model.base_model.layers:
                attn = layer.self_attn
                attn._packed_backend = runtime["layers"][attn.layer_type]["backend"]
        yield
    finally:
        if "layers" in runtime:
            model.__dict__.pop("_packed_sliding_tile", None)
            for layer in model.base_model.layers:
                layer.self_attn.__dict__.pop("_packed_backend", None)
        if fused_loss:
            model.forward = original_forward
        model.set_attn_implementation(previous)


def sft_minibatches(rows, width, context, *, example, pack_tokens=None):
    """Limit each flattened microbatch by examples and total input tokens."""
    limit = context if pack_tokens is None else pack_tokens
    chunk, tokens = [], 0
    for row in rows:
        length = len(example(row).tokens)
        if length > context:
            item = example(row)
            key = item.task.key if isinstance(item, Trajectory) else item.key
            raise ValueError(f"Example {key} exceeds configured context")
        if chunk and (len(chunk) == width or tokens + length > limit):
            yield chunk
            chunk, tokens = [], 0
        chunk.append(row)
        tokens += length
    if chunk:
        yield chunk


def packed_sft_batch(model, rows, dummy_token):
    if model.config._attn_implementation != FLEX_FA4:
        raise RuntimeError("CUDA SFT requires packed FA4 for forward and backward")
    tile = getattr(model, "_packed_sliding_tile", None)
    if model.config.model_type in GEMMA_TEXT:
        if tile is None:
            raise RuntimeError(
                "Gemma SFT requires the per-layer packed attention preflight"
            )
        limit = model.config.max_position_embeddings
        if any(len(row.tokens) > limit for row in rows):
            raise ValueError(
                f"Packed Gemma example exceeds the model's {limit}-position limit"
            )
    return collate(
        [{"input_ids": row.tokens, "labels": row.labels} for row in rows],
        model.device,
        FLEX_FA4,
        dummy_token,
        preselect_labels=True,
        sliding_window=packed_sft_window(model.config),
        sliding_block_size=tile,
    )


def sft_nll(
    model,
    tokenizer,
    rows,
    *,
    backend="dense",
    forward=None,
    dummy_token=0,
    temperature=1,
    nll=_token_nll,
):
    if model.device.type != "cuda":
        if not rows:
            # Idle ZeRO ranks still participate in the same forward and backward.
            tokens = torch.full(
                (1, 2), dummy_token, dtype=torch.long, device=model.device
            )
            run = model if forward is None else forward
            return run(input_ids=tokens, use_cache=False).logits.reshape(-1)[:0].float()
        return -token_logps(
            model,
            [row.tokens for row in rows],
            [[label != IGNORE for label in row.labels] for row in rows],
            tokenizer.pad_token_id,
            temperature,
            backend=backend,
            forward=forward,
            nll=nll,
        )
    batch = packed_sft_batch(model, rows, dummy_token)
    positions = batch.pop("loss_hidden_positions")
    targets = batch.pop("loss_targets")
    forward = model if forward is None else forward
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not targets.numel():
            # Traverse the LM head on exhausted data-parallel ranks as well.
            return forward(**batch, use_cache=False).logits.reshape(-1)[:0].float()
        if isinstance(positions, slice):
            positions = torch.arange(
                positions.start, positions.stop, device=model.device
            )
        logits = forward(**batch, use_cache=False, logits_to_keep=positions).logits
    return nll(logits[0], targets, temperature)


def sft_loss_sum(model, tokenizer, rows, *, forward=None, dummy_token=0):
    if model.device.type != "cuda":
        return sft_nll(model, tokenizer, rows, forward=forward).sum()
    forward = model if forward is None else forward
    batch = packed_sft_batch(model, rows, dummy_token)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return forward(**batch, use_cache=False, num_items_in_batch=1).loss


def update_sft(model, tokenizer, spec, batch, optimizer, params):
    model.train()
    count = sum(sum(label != IGNORE for label in row.labels) for _, row in batch)
    distribution = defaultdict(
        lambda: {"examples": 0, "input_tokens": 0, "target_tokens": 0}
    )
    for name, example in batch:
        if len(example.tokens) > spec["context"]:
            raise ValueError(
                f"SFT example {example.key} exceeds the configured context"
            )
        distribution[name]["examples"] += 1
        distribution[name]["input_tokens"] += len(example.tokens)
        distribution[name]["target_tokens"] += sum(
            label != IGNORE for label in example.labels
        )
    loss = torch.zeros((), device=model.device)
    with sft_attention(model, fused_loss=True):
        minibatches = sft_minibatches(
            batch,
            spec["micro_batch_size"],
            spec["context"],
            example=lambda pair: pair[1],
        )
        for minibatch in minibatches:
            rows = [row for _, row in minibatch]
            objective = sft_loss_sum(model, tokenizer, rows) / count
            objective.backward()
            loss += objective.detach()
    norm = torch.nn.utils.clip_grad_norm_(
        params, spec["max_grad_norm"], error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": loss.item(),
        "grad_norm": norm.item(),
        "sources": dict(distribution),
    }


def group_advantages(rewards, width):
    values = torch.tensor(rewards, dtype=torch.float64).view(-1, width)
    # Center on an observed reward first so exactly tied groups remain zero.
    values = values - values[:, :1]
    mean = values.mean(dim=1, keepdim=True)
    std = values.std(dim=1, unbiased=False, keepdim=True)
    return ((values - mean) / std.clamp_min(1e-6)).flatten().tolist()


def ratio_loss(current, old, advantage, clip):
    ratio = (current - old).exp()
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    )


def update_rl(model, tokenizer, spec, batch, optimizer, params, *, seed):
    width = spec["samples_per_prompt"]
    repeated = [task for _, task in batch for _ in range(width)]
    start = perf_counter()
    generated = rollout(
        model,
        tokenizer,
        repeated,
        spec,
        temperature=spec["temperature"],
        seed=seed,
        group_size=width,
    )
    synchronise(model)
    generation_seconds = perf_counter() - start
    advantages = group_advantages([item.reward for item in generated], width)
    all_tokens, distribution = rollout_statistics(batch, generated, width)

    effective = [(item, a) for item, a in zip(generated, advantages, strict=True) if a]
    minibatches = rl_minibatches(effective, spec)
    if minibatches:
        set_policy_scoring_mode(model)
    start = perf_counter()
    losses = []
    norms = []
    olds = [None] * len(minibatches)
    for epoch in range(spec["update_epochs"]):
        loss = torch.zeros((), device=model.device)
        for i, minibatch in enumerate(minibatches):
            objective, olds[i] = rl_objective(
                model, tokenizer, spec, minibatch, olds[i]
            )
            objective = objective / all_tokens
            objective.backward()
            loss += objective.detach()
        if minibatches:
            norm = torch.nn.utils.clip_grad_norm_(
                params, spec["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            norms.append(norm.item())
    synchronise(model)
    return {
        "loss": losses,
        "grad_norm": norms,
        "sources": dict(distribution),
        "generation_seconds": generation_seconds,
        "update_seconds": perf_counter() - start,
        "policy_updates": len(losses),
        "update_tokens": sum(len(item.tokens) for item, _ in effective) * len(losses),
    }


def rollout_statistics(batch, generated, width):
    distribution = defaultdict(
        lambda: {
            "prompt_groups": 0,
            "episodes": 0,
            "transcript_tokens": 0,
            "generated_tokens": 0,
            "reward_sum": 0.0,
            "truncated": 0,
            "mixed_reward_groups": 0,
        }
    )
    all_tokens = sum(sum(item.mask) for item in generated)
    for (name, _), group in zip(batch, slices(generated, width), strict=True):
        stats = distribution[name]
        stats["prompt_groups"] += 1
        stats["episodes"] += len(group)
        stats["transcript_tokens"] += sum(len(item.tokens) for item in group)
        stats["generated_tokens"] += sum(sum(item.mask) for item in group)
        stats["reward_sum"] += sum(item.reward for item in group)
        stats["truncated"] += sum(item.truncated for item in group)
        stats["mixed_reward_groups"] += len({item.reward for item in group}) > 1
        for key in ("invalid_actions", "native_envelope_actions"):
            count = sum(getattr(item, key, 0) for item in group)
            if count:
                stats[key] = stats.get(key, 0) + count

    return all_tokens, dict(distribution)


def action_limited_packs(lengths, actions, token_target, action_target, max_examples):
    """Pack whole transcripts within the context and vocabulary-head budgets."""
    bins = []
    free = []
    # Keep the same ordering and tie break as best_fit_packs when the action
    # target is inactive. A single large episode always remains intact.
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        length, count = lengths[i], actions[i]
        slot = min(
            (
                j
                for j, (tokens, labels) in enumerate(free)
                if len(bins[j]) < max_examples and tokens >= length and labels >= count
            ),
            key=lambda j: (free[j][0], j),
            default=None,
        )
        if slot is None:
            slot = len(bins)
            bins.append([])
            free.append((token_target, action_target))
        bins[slot].append(i)
        tokens, labels = free[slot]
        free[slot] = (tokens - length, labels - count)
    return bins


def rl_minibatches(effective, spec):
    text = [pair for pair in effective if not pair[0].task.agent]
    agentic = [pair for pair in effective if pair[0].task.agent]
    if spec.get("score_best_fit"):
        packed = []
        for rows, width in (
            (text, spec["micro_batch_size"]),
            (agentic, spec.get("agent_micro_batch_size", 1)),
        ):
            lengths = [len(t.tokens) for t, _ in rows]
            if any(n > spec["context"] for n in lengths):
                raise ValueError("GRPO transcript exceeds configured context")
            token_target = spec.get("score_pack_tokens", spec["context"])
            if "score_pack_actions" in spec:
                plan = action_limited_packs(
                    lengths,
                    [sum(t.mask) for t, _ in rows],
                    token_target,
                    spec["score_pack_actions"],
                    width,
                )
            else:
                plan = best_fit_packs(
                    lengths, token_target, window=max(len(rows), 1), max_examples=width
                )
            packed.extend([rows[i] for i in pack] for pack in plan)
        return packed
    if spec.get("logprob_backend") == "packed":
        return [
            pack
            for group, width in (
                (text, spec["micro_batch_size"]),
                (agentic, spec.get("agent_micro_batch_size", 1)),
            )
            for pack in sft_minibatches(
                group,
                width,
                spec["context"],
                example=lambda pair: pair[0],
                pack_tokens=spec.get("score_pack_tokens"),
            )
        ]
    return [
        *slices(text, spec["micro_batch_size"]),
        *slices(agentic, spec.get("agent_micro_batch_size", 1)),
    ]


def set_policy_scoring_mode(model):
    model.eval()
    if getattr(model, "is_gradient_checkpointing", False):
        if getattr(model.config, "attention_dropout", 0) or any(
            isinstance(module, torch.nn.Dropout) and module.p
            for module in model.modules()
        ):
            raise ValueError(
                "Checkpointed policy scoring requires a dropout-free model"
            )
        model.train()


def rl_objective(model, tokenizer, spec, minibatch, old, *, forward=None):
    items = [item for item, _ in minibatch]
    # The model applies any final soft cap before this temperature-scaled loss.
    nll = _token_nll
    if spec.get("compile_policy_loss", False):
        if (
            model.device.type != "cuda"
            or model.config.model_type not in {*GEMMA_TEXT, "gpt_oss", "llama"}
            or model.dtype != torch.bfloat16
        ):
            raise ValueError(
                "Compiled loss requires a CUDA BF16 Gemma, GPT-OSS or Llama policy"
            )
        nll = _compiled_token_nll
    if model.config.model_type in {*GEMMA_TEXT, "gpt_oss"}:
        nll = partial(gemma_policy_nll, nll=nll)
    if spec["logprob_backend"] == "packed":
        rows = [
            Example(
                item.task.key,
                item.tokens,
                [
                    token if target else IGNORE
                    for token, target in zip(item.tokens, item.mask, strict=True)
                ],
            )
            for item in items
        ]
        logps = -sft_nll(
            model,
            tokenizer,
            rows,
            temperature=spec["temperature"],
            forward=forward,
            nll=nll,
        )
    else:
        logps = token_logps(
            model,
            [item.tokens for item in items],
            [item.mask for item in items],
            tokenizer.pad_token_id,
            spec["temperature"],
            backend=spec["logprob_backend"],
            forward=forward,
            nll=nll,
        )
    if old is None:
        old = logps.detach()
    repeats = torch.tensor([sum(item.mask) for item in items], device=model.device)
    advantage = torch.tensor(
        [a for _, a in minibatch], device=model.device
    ).repeat_interleave(repeats, output_size=logps.numel())
    return ratio_loss(logps, old, advantage, spec["clip_ratio"]).sum(), old
