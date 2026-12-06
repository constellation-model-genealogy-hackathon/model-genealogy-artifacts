"""Round-trip a trained tensor-parallel snapshot through the normal HF loader."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, Gemma4TextConfig, Gemma4UnifiedTextConfig

from genealogy_artifacts.gemma_tensor import model as tp_model
from genealogy_artifacts.gemma_tensor.checkpoint import export_weights
from genealogy_artifacts.posttrain_pipeline import verified_export
from genealogy_artifacts.posttrain_zero3 import Mesh


class Tokenizer:
    def save_pretrained(self, path):
        (path / "tokenizer_config.json").write_text("{}")


def export_and_compare(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + str(root / "store"), rank=rank, world_size=2
    )
    mesh = Mesh()
    with patch.multiple(
        tp_model,
        register=lambda: "eager",
        qualify=lambda *args: {},
        prepare_fused_sft=lambda _: None,
        fa4_runtime=lambda _: {},
    ):
        model, *_ = tp_model.load(
            root / "weights", torch.device("cpu"), rank, 2, None, 16384
        )
    dense = AutoModelForCausalLM.from_pretrained(
        root / "weights", dtype=torch.bfloat16, attn_implementation="eager"
    )
    by_name = dict(dense.named_parameters())
    with torch.no_grad():
        for name, param in model.named_parameters():
            axis = model._gemma_tensor_axes.get(param)
            full = by_name[name]
            if axis is None:
                full.add_(0.125)
                param.add_(0.125)
            else:
                # Different shard edits expose rank-order and concatenation errors.
                for owner, chunk in enumerate(full.chunk(2, dim=axis)):
                    chunk.add_((owner + 1) * 0.03125)
                param.add_((rank + 1) * 0.03125)
    out = root / "intermediate-checkpoints" / "stage" / "step-000003"
    fingerprint = export_weights(
        model,
        model._gemma_tensor_axes,
        mesh,
        out,
        Tokenizer(),
        {},
        {"recipe": "example", "stage": "stage", "step": 3},
    )
    assert fingerprint == verified_export(out, "example", "stage", 3)
    saved = AutoModelForCausalLM.from_pretrained(
        out, dtype=torch.bfloat16, attn_implementation="eager"
    )
    assert saved.lm_head.weight is saved.base_model.embed_tokens.weight
    assert set(saved.state_dict()) == set(dense.state_dict())
    for name, tensor in saved.state_dict().items():
        torch.testing.assert_close(tensor, dense.state_dict()[name], atol=0, rtol=0)
    dist.destroy_process_group()


@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
def test_portable_tp_snapshot(tmp_path, family):
    torch.manual_seed(269)
    config = family(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        num_global_key_value_heads=1 if family is Gemma4UnifiedTextConfig else 2,
        num_kv_shared_layers=0,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        hidden_size_per_layer_input=0,
        sliding_window=20,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    with torch.no_grad():
        model.base_model.layers[0].layer_scalar.fill_(0.052978515625)
    model.save_pretrained(tmp_path / "weights")
    mp.spawn(export_and_compare, args=(tmp_path,), nprocs=2)


def check_gradient_accumulation(rank, root):
    from genealogy_artifacts.gemma_tensor.ops import ColumnProjections, RowLinear

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/gradient-store", rank=rank, world_size=2
    )
    torch.manual_seed(461 + rank)
    for op in ("column", "row"):
        # Exercise the retained short input and the sequence-sharded long input.
        for length in (9, 8225):
            width = 8
            x = torch.randn(1, length, width, dtype=torch.float64, requires_grad=True)
            weight = torch.randn(width, width, dtype=x.dtype, requires_grad=True)

            def project():
                if op == "column":
                    return ColumnProjections.apply(x, None, weight)[1]
                return RowLinear.apply(x.repeat(1, 2, 1), weight)

            actual = project()
            upstream = torch.randn_like(actual)
            dx, dw = torch.autograd.grad(actual, (x, weight), upstream)
            weight._gemma_gradient = torch.zeros_like(weight)
            for repeat in (1, 2):
                candidate = project()
                measured, ordinary = torch.autograd.grad(
                    candidate, (x, weight), upstream, allow_unused=True
                )
                assert ordinary is None
                torch.testing.assert_close(measured, dx, rtol=0, atol=0)
                torch.testing.assert_close(weight._gemma_gradient, dw * repeat)
    dist.destroy_process_group()


def test_accumulate_into_optimizer_gradient(tmp_path):
    mp.spawn(check_gradient_accumulation, args=(tmp_path,), nprocs=2)


def compare_tp8_with_dense(rank, root):
    from genealogy_artifacts.gemma_tensor.mesh import TensorMesh

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/store", rank=rank, world_size=8
    )
    group = TensorMesh(Mesh(), 8).tensor_group
    with patch.multiple(
        tp_model,
        register=lambda: "eager",
        qualify=lambda *args: {},
        prepare_fused_sft=lambda _: None,
        fa4_runtime=lambda _: {},
    ):
        model, replicated, *_ = tp_model.load(
            root / "weights", torch.device("cpu"), rank, 8, group, 32768
        )
    model.double()
    dense = AutoModelForCausalLM.from_pretrained(
        root / "weights", dtype=torch.float64, attn_implementation="eager"
    )
    ids = torch.arange(32).unsqueeze(0) + 2
    i = torch.arange(32)
    distance = i[:, None] - i
    valid = (distance >= 0) & ((i >= 19)[:, None] == (i >= 19)[None, :])
    masks = {
        kind: torch.zeros(1, 1, 32, 32, dtype=torch.float64).masked_fill(
            ~mask, -torch.inf
        )
        for kind, mask in (
            ("full_attention", valid),
            ("sliding_attention", valid & (distance < 12)),
        )
    }
    pos = torch.cat((i[:19], i[:13])).unsqueeze(0)
    selected = torch.tensor([2, 6, 11, 17, 22, 25, 29])
    labels = ids[0, selected + 1]
    batch = dict(
        input_ids=ids,
        position_ids=pos,
        attention_mask=masks,
        loss_hidden_positions=selected,
        loss_targets=labels,
    )
    actual = tp_model.objective(model, batch, rank, 4, group) / labels.numel()
    logits = dense(
        input_ids=ids, position_ids=pos, attention_mask=masks, use_cache=False
    ).logits
    expected = torch.nn.functional.cross_entropy(logits[0, selected], labels)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)
    actual.backward()
    expected.backward()
    reference = dict(dense.named_parameters())
    for name, parameter in model.named_parameters():
        gradient = reference[name].grad
        if parameter in replicated:
            dist.all_reduce(parameter.grad, group=group)
        else:
            axis = model._gemma_tensor_axes[parameter]
            gradient = gradient.chunk(8, dim=axis)[rank]
        torch.testing.assert_close(
            parameter.grad, gradient, rtol=3e-5, atol=2e-7, msg=lambda s: f"{name}: {s}"
        )
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "family,global_kv", [(Gemma4TextConfig, 4), (Gemma4UnifiedTextConfig, 1)]
)
def test_tp8_global_kv_groups(tmp_path, family, global_kv):
    torch.manual_seed(568)
    config = family(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=global_kv,
        num_kv_shared_layers=0,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        hidden_size_per_layer_input=0,
        sliding_window=12,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    with torch.no_grad():
        for layer in model.base_model.layers:
            layer.layer_scalar.fill_(0.25)
    global_layer = model.base_model.layers[1].self_attn
    assert global_layer.k_proj.out_features == global_layer.head_dim * global_kv
    model.save_pretrained(tmp_path / "weights")
    mp.start_processes(
        compare_tp8_with_dense, args=(tmp_path,), nprocs=8, start_method="fork"
    )
