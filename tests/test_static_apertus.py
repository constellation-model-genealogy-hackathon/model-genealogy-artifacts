import pytest
import torch

from genealogy_artifacts.static_apertus import _last_dim_mean


def test_static_pack_keeps_padding_separate_and_zero_loss(monkeypatch):
    from genealogy_artifacts import packing
    from genealogy_artifacts.attention import FLEX_FA4

    monkeypatch.setattr(packing, "fa4_runtime", lambda device: {"block_size": [2, 2]})
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    pack = packing.collate(rows, "cpu", FLEX_FA4, preselect_labels=True, pad_to=8)
    assert pack["input_ids"].tolist() == [[1, 2, 3, 0, 0, 0, 0, 0]]
    assert pack["position_ids"].tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]]
    assert pack["loss_targets"].tolist() == [2, 3]
    mask = pack["attention_mask"].mask_mod
    assert not mask(0, 0, torch.tensor(6), torch.tensor(2))
    assert mask(0, 0, torch.tensor(6), torch.tensor(4))
    idle = packing.collate([], "cpu", FLEX_FA4, preselect_labels=True, pad_to=8)
    assert idle["input_ids"].shape == (1, 8) and not idle["loss_targets"].numel()


def test_deterministic_packed_backward_order_matches_pytorch():
    from torch.nn.attention.flex_attention import create_block_mask

    from genealogy_artifacts.attention import packed_block_mask

    boundaries = [0, 149, 273]
    starts = torch.repeat_interleave(torch.tensor([0, 149]), torch.tensor([149, 124]))
    # The Flex builder evaluates out-of-range lanes in the final partial tile.
    starts = torch.nn.functional.pad(starts, (0, 384 - 273), value=273)

    def allow(b, h, q, k):
        return (k <= q) & (k >= starts[q])

    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        mask = packed_block_mask(boundaries, "cpu", (128, 128))
        expected = create_block_mask(
            allow,
            1,
            1,
            273,
            273,
            device="cpu",
            BLOCK_SIZE=128,
            compute_dq_write_order=True,
        )
        assert mask.dq_kv_order_spt == expected.dq_kv_order_spt
        for field, counts in [
            ("dq_write_order", "q_num_blocks"),
            ("dq_write_order_full", "full_q_num_blocks"),
        ]:
            found = getattr(mask, field)
            wanted = getattr(expected, field)
            valid = torch.arange(found.shape[-1]) < getattr(mask, counts).unsqueeze(-1)
            torch.testing.assert_close(found[valid], wanted[valid])
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)


def test_static_rms_mean_matches_native_forward_and_backward():
    x = torch.linspace(-7, 4, 3855).view(15, 257).requires_grad_()
    grad = torch.linspace(-3, 2, 15).view(15, 1)
    reference = x.mean(dim=-1, keepdim=True)
    expected = torch.autograd.grad(reference, x, grad)[0]
    candidate = _last_dim_mean(x)
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(candidate, x, grad)[0], expected, rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_static_loss_replays_new_weights_labels_and_masked_targets():
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    from genealogy_artifacts.static_sft_loss import static_sft_loss

    torch.manual_seed(1234)
    x = torch.randn(100, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(384, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(384, (100,), device="cuda")
    compiled = torch.compile(
        static_sft_loss,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": True, "emulate_precision_casts": True},
    )
    for step in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            w.add_(0.01)
            x.mul_(0.97)
            targets[step::4] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = liger_fused_linear_cross_entropy(
                x, w, targets, reduction="sum", chunk_mem_const=1
            )
            grads = torch.autograd.grad(ref * 0.0078, (x, w))
            loss = compiled(x, w, targets, 1)
            actual = torch.autograd.grad(loss * 0.0078, (x, w))
        torch.testing.assert_close(loss, ref, rtol=0, atol=0)
        for found, expected in zip(actual, grads, strict=True):
            torch.testing.assert_close(found, expected, rtol=0, atol=0)
        del loss, ref, grads, actual


def test_packed_apertus_rotary_preserves_attention_and_parameters(monkeypatch):
    from copy import deepcopy
    from types import MethodType

    from transformers.models.apertus1p5 import modeling_apertus1p5 as family
    from transformers.models.apertus1p5.configuration_apertus1p5 import (
        Apertus1p5TextConfig,
    )

    from genealogy_artifacts import posttrain_updates as updates

    cfg = Apertus1p5TextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(78)
        original = family.Apertus1p5TextAttention(cfg, 0).double()
        wrapped = deepcopy(original)
        wrapped.forward = MethodType(
            updates.apertus_attention_with_compiled_rotary, wrapped
        )
        monkeypatch.setattr(
            updates, "compiled_apertus_rotary", lambda: family.apply_rotary_pos_emb
        )
        x = torch.randn(1, 8, 64, dtype=torch.float64, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        angles = torch.randn(1, 8, 8, dtype=torch.float64).repeat(1, 1, 2)
        positions = (angles.cos(), angles.sin())
        mask = torch.full((1, 1, 8, 8), -torch.inf, dtype=x.dtype).triu(1)
        a = original(x, positions, mask)[0]
        b = wrapped(y, positions, mask)[0]
        torch.testing.assert_close(a, b)
        grad = torch.randn_like(a)
        left = torch.autograd.grad(a, (x, *original.parameters()), grad)
        right = torch.autograd.grad(b, (y, *wrapped.parameters()), grad)
        for actual, expected in zip(right, left, strict=True):
            torch.testing.assert_close(actual, expected)
