"""Check the actual parent sidecar on the three sealed rollout paths, without using a GPU."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

D = Path(__file__).resolve().parents[1]
profile = D / "candidate-turn-close-106/profile"
sys.path.insert(0, str(profile / "runtime"))

import torch
from transformers import GenerationConfig, Gemma4TextConfig
from genealogy_artifacts import posttrain_rollouts as rollout_module
from genealogy_artifacts.posttrain_graph_decode import GraphSampler
from genealogy_artifacts.posttrain_expert_rollout import ModelParallelSampler
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
from genealogy_artifacts.posttrain_weights import construct_sharded_model


def seed_check(model, tokenizer, generation):
    model.generation_config = GenerationConfig.from_dict(generation)
    before = model.generation_config.to_dict()
    sampled = []
    prompts = [[2, 9, 7, 3], [2, 7, 42, 4]]
    for seed in range(12):
        torch.manual_seed(32 + seed)
        sampler = GraphSampler([1], pipeline_tools=True, rollout_context=16384)
        # The CPU runs the native decoder's prefill and first sample. The first
        # token is also the cap here, so no subsequent CUDA graph is allocated.
        sampler.unique = [tuple(row) for row in prompts]
        sampler.indices = [0, 1]
        tokens = rollout_module.sample(
            model,
            tokenizer,
            prompts,
            1,
            0.8,
            synced_gpus=False,
            stops=[1],
            custom_generate=sampler.decode,
        )
        sampled.append(tokens)
    if before != model.generation_config.to_dict():
        raise ValueError("Generation config mutated by sampling")
    return sampled


def main():
    archive = (
        D.parents[1]
        / "outputs/sft-mfu-dec04/gemma-opt/sf-goldfield/custody/gemma-31b-large-250m-each/native-restore.json.gz"
    )
    with gzip.open(archive, "rt") as f:
        parent = json.load(f)
    raw = base64.b64decode(
        parent["private_sidecars"]["generation_config.json"], validate=True
    )
    sha = hashlib.sha256(raw).hexdigest()
    if sha != "639150ef1b6aece2138bb8c5cd767c60bed6ca6ec34847a8ca28a79d11c55009":
        raise ValueError("Unexpected trained-parent generation sidecar")
    full = json.loads(raw)
    neutral = {
        "output_attentions": False,
        "output_hidden_states": False,
        "use_cache": True,
    }
    assert all(full[k] is v for k, v in neutral.items())
    torch.set_num_threads(1)
    torch.manual_seed(14)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=64,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        final_logit_softcapping=30.0,
        eos_token_id=1,
        bos_token_id=2,
        pad_token_id=0,
    )
    model = construct_sharded_model(cfg).to(dtype=torch.bfloat16).eval()
    model.generation_config = GenerationConfig.from_dict(full)
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    routes = {}
    for p in sorted((profile / "recipes").glob("*.yaml")):
        spec = read_posttrain_recipe(p).stages[0]
        assert (
            spec["rollout_backend"] == "tensor_parallel_envscaler"
            and spec["rollout_tensor_parallel_size"] == 2
        )
        assert ModelParallelSampler.decode is GraphSampler.decode
        with patch.object(
            rollout_module,
            "check_response_quantum",
            wraps=rollout_module.check_response_quantum,
        ) as guard:
            assert (
                rollout_module.rollout(
                    model, tok, [], spec, temperature=spec["temperature"], seed=32
                )
                == []
            )
            assert guard.call_count == 0
        routes[p.stem] = dict(
            backend=spec["rollout_backend"],
            decode=spec["rollout_decode"],
            response_quantum=spec.get("rollout_response_quantum"),
            guard_calls=guard.call_count,
        )
    try:
        rollout_module.rollout(
            model,
            tok,
            [],
            dict(spec, rollout_response_quantum=32),
            temperature=0.8,
            seed=32,
        )
    except ValueError as e:
        control_error = str(e)
        assert (
            control_error
            == "Response slicing is unqualified for generation settings ['output_attentions', 'output_hidden_states', 'use_cache']"
        )
    else:
        raise AssertionError("Expected positive-control rejection on the sliced path")
    ids = seed_check(model, tok, full)
    assert ids == seed_check(
        model, tok, {k: v for k, v in full.items() if k not in neutral}
    )
    result = dict(
        release=json.loads((profile / "release.json").read_bytes())["release"],
        parent=parent["fingerprint"],
        sidecar_sha256=sha,
        sidecar=full,
        routes=routes,
        sliced_control=control_error,
        exact_or_omitted_neutral_flags_sampled_ids_equal=True,
        seeds=12,
        prompts_per_seed=2,
        sampled_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        device="CPU",
        scope="reduced BF16 Gemma, actual decoder prefill and first sample; no CUDA graph replay",
    )
    out = D / "handoff/parent-template/31b-generation-config.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
