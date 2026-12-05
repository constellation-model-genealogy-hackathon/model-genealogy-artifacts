"""Frozen-parent and greedy held-out controls for the paired Gemma 31B launcher."""

from types import SimpleNamespace
import torch
from transformers import Gemma4TextConfig, GenerationConfig

from genealogy_artifacts.posttrain_rollouts import sample
from genealogy_artifacts.posttrain_weights import (
    construct_sharded_model,
    load_frozen_evaluation_parent,
    write_weights,
)


def test_frozen_gemma_case_uses_exported_logits_and_stop_ids(tmp_path):
    torch.manual_seed(29)
    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
    )
    config.save_pretrained(tmp_path)
    reference = construct_sharded_model(config).eval()
    # Portable Gemma aliases the language head to the stored embedding weight.
    state = reference.state_dict()
    weights = [
        (name, tensor) for name, tensor in state.items() if name != "lm_head.weight"
    ]
    write_weights(tmp_path, weights, len(weights))
    GenerationConfig(eos_token_id=[2, 61], pad_token_id=0).save_pretrained(tmp_path)
    restored = load_frozen_evaluation_parent(tmp_path, torch.device("cpu"))
    assert restored.generation_config.eos_token_id == [2, 61]
    assert restored.lm_head.weight is restored.get_input_embeddings().weight
    assert all(torch.equal(restored.state_dict()[k], v) for k, v in state.items())
    ids = torch.randint(3, 60, (1, 193))
    with torch.no_grad():
        assert torch.equal(reference(ids).logits, restored(ids).logits)
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    args = (restored, tok, ids.tolist(), 4, 0)
    assert sample(*args, stops=[2, 61]) == sample(
        *args, stops=[2, 61], prefill_chunk_size=128
    )
