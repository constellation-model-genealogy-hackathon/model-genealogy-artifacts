"""Packed-next-token objectives for SFT and grouped policy updates."""

import math
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import cache
from time import perf_counter
from types import MethodType

import torch
import torch.nn.functional as F

from .attention import (
    FLEX_FA4,
    fa4_runtime,
    probe_gemma_layer,
    register_packed_attention,
)
from .fused_loss import patch_fused_loss
from .packing import collate
from .posttrain_rollouts import padded, rollout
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


def token_logps(
    model,
    token_rows,
    target_mask,
    pad_id,
    temperature=1,
    *,
    backend="dense",
    forward=None,
):
    forward = model if forward is None else forward
    inputs, attention = padded(token_rows, pad_id, model.device)
    mask, _ = padded(target_mask, False, model.device)
    mask = mask[:, 1:].bool()
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"
    ):
        if backend == "selected" and (
            model.config.model_type in {"gpt_oss", "apertus1p5_text", *GEMMA_TEXT}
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
    return -F.cross_entropy(
        selected.float() / temperature, inputs[:, 1:][mask], reduction="none"
    )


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


def packed_attention_runtime(config, device):
    window = packed_sft_window(config)
    runtime = fa4_runtime(device)
    text = config.get_text_config()
    if text.model_type not in GEMMA_TEXT:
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
        )
        if selected != layers.setdefault(kind, selected):
            raise ValueError(f"Inconsistent Gemma head geometry for {kind}")
    return {
        **runtime,
        "kernel_backend": "per_layer",
        "kernel_family": "FlexAttention",
        "layers": layers,
    }


@cache
def compiled_apertus_rotary():
    from transformers.models.apertus1p5.modeling_apertus1p5 import apply_rotary_pos_emb

    return torch.compile(
        apply_rotary_pos_emb,
        dynamic=True,
        fullgraph=True,
        options={"emulate_precision_casts": True},
    )


def apertus_attention_with_compiled_rotary(
    module,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_values=None,
    **kwargs,
):
    """Keep Apertus projection modules and fuse the two rotary expressions."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.apertus1p5.modeling_apertus1p5 import (
        eager_attention_forward,
    )

    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
    q = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    k = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = module.q_norm(q), module.k_norm(k)
    q, k = compiled_apertus_rotary()(q, k, *position_embeddings)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, module.layer_idx)
    attention = ALL_ATTENTION_FUNCTIONS.get_interface(
        module.config._attn_implementation, eager_attention_forward
    )
    output, weights = attention(
        module, q, k, v, attention_mask, dropout=0.0, scaling=module.scaling, **kwargs
    )
    output = output.reshape(*hidden_states.shape[:-1], -1).contiguous()
    return module.o_proj(output), weights


@contextmanager
def sft_attention(
    model,
    *,
    fused_loss=False,
    fused_loss_chunk_multiplier=1,
    native_causal_fa4=False,
    native_sink_fa4=False,
    compile_rotary=False,
):
    if (native_causal_fa4 or compile_rotary) and (
        model.config.model_type != "apertus1p5_text"
        or packed_sft_window(model.config) is not None
        or model.config.attention_dropout
    ):
        raise ValueError("Native causal FA4 requires dense Apertus with zero dropout")
    if native_sink_fa4 and (
        model.config.model_type != "gpt_oss"
        or getattr(model.config, "attention_dropout", 0)
    ):
        raise ValueError("Native sink FA4 requires GPT-OSS with zero dropout")
    if model.device.type != "cuda":
        yield
        return
    runtime = packed_attention_runtime(model.config, model.device)
    register_packed_attention(FLEX_FA4)
    previous = model.config._attn_implementation
    original_forward = model.forward
    previous_backends = {}
    previous_attention = {}
    model.set_attn_implementation(FLEX_FA4)
    try:
        if model.config._attn_implementation != FLEX_FA4:
            raise RuntimeError("The model did not select packed FA4")
        if fused_loss:
            patch_fused_loss(model, chunk_multiplier=fused_loss_chunk_multiplier)
        if native_causal_fa4 or native_sink_fa4:
            for layer in model.base_model.layers:
                attn = layer.self_attn
                previous_backends[attn] = getattr(attn, "_packed_backend", None)
                attn._packed_backend = "SINK_FA4" if native_sink_fa4 else "VARLEN_FA4"
        if compile_rotary:
            for layer in model.base_model.layers:
                attn = layer.self_attn
                previous_attention[attn] = attn.forward
                attn.forward = MethodType(apertus_attention_with_compiled_rotary, attn)
        if "layers" in runtime:
            model._packed_sliding_tile = tuple(
                runtime["layers"]["sliding_attention"]["block_size"]
            )
            for layer in model.base_model.layers:
                attn = layer.self_attn
                attn._packed_backend = runtime["layers"][attn.layer_type]["backend"]
        yield
    finally:
        for attn, forward in previous_attention.items():
            attn.forward = forward
        for attn, backend in previous_backends.items():
            if backend is None:
                attn.__dict__.pop("_packed_backend", None)
            else:
                attn._packed_backend = backend
        if "layers" in runtime:
            model.__dict__.pop("_packed_sliding_tile", None)
            for layer in model.base_model.layers:
                layer.self_attn.__dict__.pop("_packed_backend", None)
        if fused_loss:
            model.forward = original_forward
        model.set_attn_implementation(previous)


def sft_minibatches(rows, width, context, *, example):
    """Limit each flattened microbatch by examples and total input tokens."""
    chunk, tokens = [], 0
    for row in rows:
        length = len(example(row).tokens)
        if length > context:
            raise ValueError(
                f"SFT example {example(row).key} exceeds configured context"
            )
        if chunk and (len(chunk) == width or tokens + length > context):
            yield chunk
            chunk, tokens = [], 0
        chunk.append(row)
        tokens += length
    if chunk:
        yield chunk


def packed_sft_batch(
    model,
    rows,
    dummy_token,
    sequence_group=None,
    *,
    native_varlen=False,
    pin_memory=False,
):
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
        native_varlen=native_varlen,
        pin_memory=pin_memory,
        sequence_size=sequence_group.size() if sequence_group is not None else 1,
        sequence_rank=sequence_group.rank() if sequence_group is not None else 0,
    )


def prepare_sequence_llama(model, size, pack_target):
    """Fuse Llama's MLP and norms without replacing any ZeRO-managed parameters."""
    from liger_kernel.transformers.functional import liger_rms_norm, liger_swiglu

    cfg = model.config
    if (
        cfg.model_type != "llama"
        or cfg.hidden_act != "silu"
        or cfg.num_attention_heads % size
        or cfg.num_key_value_heads % size
    ):
        raise ValueError(
            "Ulysses requires Llama SwiGLU and evenly divisible Q and KV heads"
        )

    def norm(module, x):
        return liger_rms_norm(x, module.weight, module.variance_epsilon, in_place=False)

    def mlp(module, x):
        gate, up = module.gate_proj(x), module.up_proj(x)
        # Only outlier rows exceed the packing target. Save their two large
        # SwiGLU inputs in host RAM for backward without a second forward pass.
        offload = x.shape[1] * size > pack_target
        with (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if offload
            else nullcontext()
        ):
            product = liger_swiglu(gate, up)
        return module.down_proj(product)

    backbone = model.base_model
    backbone.norm.forward = MethodType(norm, backbone.norm)
    for layer in backbone.layers:
        layer.mlp.forward = MethodType(mlp, layer.mlp)
        for module in (layer.input_layernorm, layer.post_attention_layernorm):
            module.forward = MethodType(norm, module)


@cache
def _compiled_expert_gate():
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    # Keep the released interleaving, clipping, offsets and BF16 casts.
    return torch.compile(
        GptOssExperts._apply_gate,
        dynamic=True,
        fullgraph=True,
        options={"emulate_precision_casts": True},
    )


def prepare_fused_sft(model):
    """Fuse elementwise operations without changing parameter or sharding hooks."""
    from liger_kernel.transformers.functional import liger_geglu, liger_rms_norm

    family = model.config.model_type
    if family in GEMMA_TEXT:
        if model.config.hidden_activation != "gelu_pytorch_tanh":
            raise ValueError("Fused Gemma SFT requires tanh GELU")

        def mlp(module, x):
            return module.down_proj(liger_geglu(module.gate_proj(x), module.up_proj(x)))

        for layer in model.base_model.layers:
            layer.mlp.forward = MethodType(mlp, layer.mlp)
    elif family == "gpt_oss":
        for layer in model.base_model.layers:
            experts = layer.mlp.experts
            experts._apply_gate = MethodType(_compiled_expert_gate(), experts)
    elif family == "apertus1p5_text":
        from .xielu import assert_xielu

        assert_xielu(model, "compiled")
    else:
        raise ValueError(f"Fused pointwise SFT is unsupported for {family}")

    def norm(module, x):
        gemma = family in GEMMA_TEXT
        eps = module.eps if gemma else module.variance_epsilon
        # GPT and Gemma multiply the weight in FP32; Apertus rounds first.
        mode = "llama" if family == "apertus1p5_text" else "gemma"
        return liger_rms_norm(x, module.weight, eps, casting_mode=mode, in_place=False)

    for module in model.base_model.modules():
        if type(module).__name__.endswith("RMSNorm") and hasattr(module, "weight"):
            module.forward = MethodType(norm, module)


def sft_nll(model, tokenizer, rows, *, backend="dense", forward=None, dummy_token=0):
    if model.device.type != "cuda":
        return -token_logps(
            model,
            [row.tokens for row in rows],
            [[label != IGNORE for label in row.labels] for row in rows],
            tokenizer.pad_token_id,
            backend=backend,
            forward=forward,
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
    return F.cross_entropy(logits[0].float(), targets, reduction="none")


def sft_loss_sum(
    model, tokenizer, rows, *, forward=None, dummy_token=0, sequence_group=None
):
    if model.device.type != "cuda":
        return sft_nll(model, tokenizer, rows, forward=forward).sum()
    forward = model if forward is None else forward
    batch = packed_sft_batch(model, rows, dummy_token, sequence_group)
    if sequence_group is not None:
        batch["sequence_group"] = sequence_group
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

    return all_tokens, dict(distribution)


def rl_minibatches(effective, spec):
    text = [pair for pair in effective if not pair[0].task.agent]
    agentic = [pair for pair in effective if pair[0].task.agent]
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
    logps = token_logps(
        model,
        [item.tokens for item in items],
        [item.mask for item in items],
        tokenizer.pad_token_id,
        spec["temperature"],
        backend=spec["logprob_backend"],
        forward=forward,
    )
    if old is None:
        old = logps.detach()
    repeats = torch.tensor([sum(item.mask) for item in items], device=model.device)
    advantage = torch.tensor(
        [a for _, a in minibatch], device=model.device
    ).repeat_interleave(repeats, output_size=logps.numel())
    return ratio_loss(logps, old, advantage, spec["clip_ratio"]).sum(), old
