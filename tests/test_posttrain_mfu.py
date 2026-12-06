from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma4UnifiedTextConfig, GptOssConfig, LlamaConfig

from genealogy_artifacts.posttrain_mfu import dense_bf16_peak, sft_flops, sft_work
from genealogy_artifacts.posttrain_weights import construct_sharded_model
from genealogy_artifacts.posttrain_zero3 import engine_config, sft_plan


@pytest.mark.parametrize("experts", [32, 128])
def test_routed_work_counts_active_experts_and_router(experts):
    config = GptOssConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        head_dim=32,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        num_local_experts=experts,
        num_experts_per_tok=4,
        sliding_window=3,
        layer_types=["full_attention", "sliding_attention"],
    )
    with torch.device("meta"):
        model = construct_sharded_model(config)
    work = sft_work(model)
    decoder = 2 * (2 * 64 * 32 * (8 + 2) + 3 * 64 * 128 * 4 + 64 * experts)
    assert work == dict(
        decoder_linear_parameters=decoder,
        lm_head_parameters=6400,
        full_attention_width=256,
        sliding_attention_width=256,
    )
    batch = [
        (
            "s",
            SimpleNamespace(key=str(n), tokens=range(n), labels=[-100] + [1] * (n - 1)),
        )
        for n in (2, 7)
    ]
    (targets, _, counts, inputs), _ = sft_plan(
        batch, dict(micro_batch_size=2, context=16), 2, window=3
    )
    assert (targets, inputs) == (7, 9)
    assert counts["causal_attention_pairs"] == 31
    assert counts["sliding_attention_pairs"] == 21
    assert sft_flops(work, inputs, targets, counts) == (
        6 * (decoder * 9 + 6400 * 7) + 12 * 256 * (31 + 21)
    )


def test_gemma_heterogeneous_heads_and_tied_embedding():
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=1,
        num_kv_shared_layers=0,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
    )
    with torch.device("meta"):
        model = construct_sharded_model(cfg)
    work = sft_work(model)
    attention = 2 * 64 * 16 * (256 + 512) + 64 * (2 * 8 * 256 + 512)
    assert work["decoder_linear_parameters"] == attention + 2 * 3 * 64 * 128
    assert work["lm_head_parameters"] == 64 * 128
    assert (work["full_attention_width"], work["sliding_attention_width"]) == (
        8192,
        4096,
    )


def test_dense_work_matches_llama_and_known_sku():
    from genealogy_artifacts.training import model_work

    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with torch.device("meta"):
        model = construct_sharded_model(cfg)
    old, new = model_work(model), sft_work(model)
    assert old["decoder_linear_parameters"] == new["decoder_linear_parameters"]
    assert old["lm_head_parameters"] == new["lm_head_parameters"]
    assert old["attention_width_times_layers"] == new["full_attention_width"]
    assert new["sliding_attention_width"] == 0
    assert dense_bf16_peak([{"name": "NVIDIA H200"}] * 2) == 1978e12
    assert dense_bf16_peak([{"name": "NVIDIA H200 NVL"}] * 4) == 3342e12
    assert dense_bf16_peak([{"name": "unknown SKU"}]) is None


def test_resident_adamw_preserves_fp32_accumulation_and_regular_offload():
    stage = dict(lr=1e-5, weight_decay=0, max_grad_norm=1)
    cpu, gpu = (engine_config(stage, 2, p) for p in ("cpu", "gpu"))
    assert cpu["zero_optimization"].pop("offload_optimizer")["device"] == "cpu"
    assert cpu == gpu
    assert gpu["data_types"]["grad_accum_dtype"] == "fp32"
    retained = engine_config({**stage, "persistent_parameter_elements": 1234}, 2, "gpu")
    zero = retained["zero_optimization"]
    assert zero["stage3_param_persistence_threshold"] == 1234
    assert zero["stage3_model_persistence_threshold"] == 1234
