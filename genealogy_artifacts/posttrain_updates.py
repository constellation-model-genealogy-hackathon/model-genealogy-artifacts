"""Packed-next-token objectives for SFT and grouped policy updates."""

import math
from collections import defaultdict
from time import perf_counter

import torch
import torch.nn.functional as F

from .posttrain_rollouts import padded, rollout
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
            model.config.model_type in {"gpt_oss", "apertus1p5_text"}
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


def sft_nll(model, tokenizer, rows, *, backend="dense", forward=None):
    return -token_logps(
        model,
        [row.tokens for row in rows],
        [[label != IGNORE for label in row.labels] for row in rows],
        tokenizer.pad_token_id,
        backend=backend,
        forward=forward,
    )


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
    for minibatch in slices(batch, spec["micro_batch_size"]):
        rows = [row for _, row in minibatch]
        objective = sft_nll(model, tokenizer, rows).sum() / count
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
