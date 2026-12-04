from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    Apertus1p5TextConfig,
    AutoModelForCausalLM,
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    GenerationConfig,
    GptOssConfig,
    LlamaConfig,
)

from genealogy_artifacts.posttrain_updates import token_logps
from genealogy_artifacts.posttrain_weights import (
    TensorFiles,
    construct_sharded_model,
    layout,
    read_config,
    read_parameter,
    write_weights,
)


@pytest.mark.parametrize("unified", [True, False])
def test_gemma_released_layout_and_portable_text_reload(tmp_path, unified):
    wrapper, family = (
        (Gemma4UnifiedConfig, Gemma4UnifiedTextConfig)
        if unified
        else (Gemma4Config, Gemma4TextConfig)
    )
    torch.manual_seed(42)
    text = family(
        vocab_size=128,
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
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=0.5,
    )
    config = wrapper(text_config=text.to_dict())
    config.save_pretrained(tmp_path)
    reference = AutoModelForCausalLM.from_config(
        text, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    released = {
        "model.language_model." + k.removeprefix("model."): v
        for k, v in reference.state_dict().items()
        if k.startswith("model.")
    }
    released["model.embed_vision.embedding_projection.weight"] = torch.ones(2)
    if unified:
        save_file(released, tmp_path / "model.safetensors")
    else:
        write_weights(tmp_path, released.items(), len(released))

    if torch.cuda.is_available():
        from scripts.qualify_gemma_served_policy import released_model

        generation = GenerationConfig(eos_token_id=[3, 9], pad_token_id=0)
        generation.save_pretrained(tmp_path)
        diagnostic_model = released_model(tmp_path)
        assert diagnostic_model.generation_config.eos_token_id == [3, 9]
        from genealogy_artifacts.posttrain_rollouts import check_response_quantum

        check_response_quantum(diagnostic_model)
        del diagnostic_model

    config = read_config(tmp_path)
    files = TensorFiles(tmp_path, config)
    model = construct_sharded_model(config)
    with torch.no_grad():
        for tensor, names in layout(model, files):
            tensor.copy_(read_parameter(files, names, tensor.shape, tensor.dtype))
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    ids = torch.tensor([[2, 24, 17, 99, 12, 55, 9]])
    expected = reference(ids).logits.detach()
    torch.testing.assert_close(model(ids).logits, expected, atol=0, rtol=0)
    model.save_pretrained(tmp_path / "portable")
    exported = read_config(tmp_path / "portable")
    assert exported.model_type == text.model_type
    branch = AutoModelForCausalLM.from_pretrained(
        tmp_path / "portable", attn_implementation="sdpa"
    )
    assert branch.get_input_embeddings().weight is branch.get_output_embeddings().weight
    torch.testing.assert_close(branch(ids).logits, expected, atol=0, rtol=0)

    values = []
    gradients = []
    for backend in ("dense", "selected"):
        branch.zero_grad()
        logps = token_logps(
            branch,
            [ids[0].tolist()],
            [[False, True, False, True, True, True, False]],
            0,
            temperature=0.8,
            backend=backend,
        )
        values.append(logps.detach())
        logps.sum().backward()
        gradients.append([p.grad.clone() for p in branch.parameters()])
    torch.testing.assert_close(*values)
    for dense, selected in zip(*gradients, strict=True):
        torch.testing.assert_close(dense, selected)

    files.index["model.language_model.unexpected.weight"] = None
    with pytest.raises(ValueError, match="Unexpected checkpoint tensors"):
        layout(model, files)


@pytest.mark.parametrize("bad", [torch.ones(2), torch.ones(3, dtype=torch.bfloat16)])
def test_gemma_checks_all_tied_aliases(bad):
    good = torch.ones(2, dtype=torch.bfloat16)
    files = SimpleNamespace(read=lambda *names: [good, bad])
    with pytest.raises(ValueError, match="Conflicting tied"):
        read_parameter(
            files, ["model.embed_tokens.weight", "lm_head.weight"], good.shape
        )


def _replicated_zero3_rank(rank, world, root, rendezvous):
    import os

    import deepspeed
    import torch.distributed as dist
    from deepspeed.accelerator import set_accelerator
    from deepspeed.accelerator.cpu_accelerator import CPU_Accelerator

    from genealogy_artifacts.lora import base_identity
    from genealogy_artifacts.posttrain_weights import (
        load_sharded,
        replicated_initializer_identity,
    )
    from genealogy_artifacts.posttrain_zero3 import Mesh, engine_config

    os.environ.update(
        RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK="0", LOCAL_WORLD_SIZE="1"
    )
    set_accelerator(CPU_Accelerator())
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        mesh = Mesh()
        cfg = engine_config(
            dict(
                lr=1e-5,
                weight_decay=0,
                max_grad_norm=1,
                zero3_cpu_parameter_shards=True,
            ),
            world,
        )
        # Use Gloo for the emulated hosts, including plain BF16 tensor collectives.
        with patch.dict(deepspeed.ops.__compatible_ops__, deepspeed_shm_comm=False):
            deepspeed.init_distributed(dist_backend="gloo")
        for family in (
            "apertus1p5_text",
            "gpt_oss",
            "llama",
            "gemma4_text",
            "gemma4_unified_text",
        ):
            path = root / str(rank) / family
            assert replicated_initializer_identity(path, mesh) == base_identity(path)
            with (
                patch.object(
                    deepspeed.zero,
                    "GatheredParameters",
                    side_effect=AssertionError("initializer gathered weights"),
                ),
                patch.object(
                    deepspeed.comm,
                    "broadcast",
                    side_effect=AssertionError("initializer broadcast weights"),
                ),
            ):
                model = load_sharded(
                    path,
                    cfg,
                    mesh=mesh,
                    activation_checkpointing=False,
                    replicated=True,
                )
            hints = (
                dict(attn_implementation="eager", experts_implementation="grouped_mm")
                if family == "gpt_oss"
                else dict(attn_implementation="sdpa")
            )
            ref = AutoModelForCausalLM.from_pretrained(path, **hints)
            assert (
                model.get_input_embeddings().weight
                is model.get_output_embeddings().weight
            ) == ref.config.tie_word_embeddings
            assert any(p.ds_numel % world for p in model.parameters())
            for param in model.parameters():
                width = param.partition_numel()
                valid = min(width, max(0, param.ds_numel - rank * width))
                assert param.ds_tensor[valid:].count_nonzero() == 0
            with deepspeed.zero.GatheredParameters(list(model.parameters())):
                reference = ref.state_dict()
                for name, tensor in model.state_dict().items():
                    torch.testing.assert_close(tensor, reference[name], rtol=0, atol=0)
                ids = torch.tensor([[2, 5, 10, 12]])
                torch.testing.assert_close(
                    model(ids).logits, ref(ids).logits, atol=0, rtol=0
                )

        if rank == world - 1:
            with (path / "config.json").open("a") as config:
                config.write("\n")
        dist.barrier()
        with pytest.raises(
            RuntimeError, match=f"initializer differs on host {world - 1}"
        ):
            replicated_initializer_identity(path, mesh)
        assert mesh.all(lambda: 7) == 7
    finally:
        dist.destroy_process_group()


def test_replicated_initializer_matches_hf_on_three_zero3_partitions(tmp_path):
    import shutil

    pytest.importorskip("deepspeed")
    common = dict(
        vocab_size=131,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        eos_token_id=2,
        pad_token_id=1,
    )
    configs = [
        LlamaConfig(**common),
        Apertus1p5TextConfig(**common, output_vocab_size=32),
        GptOssConfig(**common, head_dim=16, num_local_experts=4, num_experts_per_tok=2),
    ]
    configs.extend(
        family(
            **common,
            num_global_key_value_heads=1,
            num_kv_shared_layers=0,
            hidden_size_per_layer_input=0,
            head_dim=256,
            global_head_dim=512,
            attention_k_eq_v=True,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
            final_logit_softcapping=2.0,
        )
        for family in (Gemma4TextConfig, Gemma4UnifiedTextConfig)
    )
    for config in configs:
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        path = tmp_path / "0" / config.model_type
        model.save_pretrained(path)
        for rank in (1, 2):
            shutil.copytree(path, tmp_path / str(rank) / config.model_type)
    torch.multiprocessing.spawn(
        _replicated_zero3_rank,
        args=(3, tmp_path, (tmp_path / "rdzv").as_uri()),
        nprocs=3,
    )
