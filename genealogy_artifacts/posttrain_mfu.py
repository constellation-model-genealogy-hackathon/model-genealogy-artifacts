"""Useful BF16 matmul work for a full-weight, packed decoder update."""

from collections import Counter
from math import prod

from torch import nn


def sft_work(model):
    cfg = model.config
    widths = Counter()
    for i, layer in enumerate(model.base_model.layers):
        types = getattr(cfg, "layer_types", None)
        window = cfg.sliding_window if types and types[i] == "sliding_attention" else 0
        widths[window] += layer.self_attn.q_proj.out_features

    # The text backbone omits the LM head. Embedding lookups and elementwise
    # operations are outside the numerator, including tied embedding weights.
    decoder = sum(
        m.in_features * m.out_features
        for m in model.base_model.modules()
        if isinstance(m, nn.Linear)
    )
    if cfg.model_type == "gpt_oss":
        # The HF router and the two stacked expert matrices are raw Parameters.
        # Only the selected experts execute for a given token.
        for layer in model.base_model.layers:
            mlp = layer.mlp
            decoder += mlp.router.num_experts * mlp.router.hidden_dim
            decoder += cfg.num_experts_per_tok * sum(
                prod(getattr(p, "ds_shape", p.shape)[1:])
                for p in (mlp.experts.gate_up_proj, mlp.experts.down_proj)
            )
    head = model.get_output_embeddings()
    return {
        "decoder_linear_parameters": decoder,
        "lm_head_parameters": head.in_features * head.out_features,
        "full_attention_width": widths.pop(0, 0),
        "sliding_attention_width": sum(widths.values()),
    }


def sft_flops(work, inputs, targets, pairs):
    return 6 * (
        work["decoder_linear_parameters"] * inputs
        + work["lm_head_parameters"] * targets
    ) + 12 * (
        work["full_attention_width"] * pairs["causal_attention_pairs"]
        + (
            work["sliding_attention_width"] * pairs["sliding_attention_pairs"]
            if work["sliding_attention_width"]
            else 0
        )
    )


def dense_bf16_peak(devices):
    # Name-specific dense rates. A different SKU or a MIG slice requires
    # its own denominator before a utilization percentage can be reported.
    tflops = {
        "NVIDIA H200": 989,
        "NVIDIA H200 NVL": 835.5,
        "NVIDIA H100 80GB HBM3": 989,
        "NVIDIA H100 NVL": 835.5,
        "NVIDIA B200": 2250,
    }
    if devices and all(d["name"] in tflops for d in devices):
        return sum(tflops[d["name"]] for d in devices) * 10**12
