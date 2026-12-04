from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    GenerationConfig,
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
