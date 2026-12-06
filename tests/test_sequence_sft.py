"""Exercise packed Llama sequence sharding with real autograd collectives on CPU."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    flash_attention_mask,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from genealogy_artifacts import attention
from genealogy_artifacts.fused_loss import patch_fused_loss
from genealogy_artifacts.packing import collate
from genealogy_artifacts.posttrain_updates import prepare_sequence_llama


def check_shared_kv_and_sinks(rank, ranks):
    torch.manual_seed(99)
    heads, local, dim = 16, 3, 8
    n = ranks * local
    indices = torch.arange(n)
    mask = (indices[:, None] >= indices) & (indices[:, None] - indices < 5)
    mask &= (indices[:, None] < 7) == (indices < 7)

    def dense(q, k, v, mask, scale, gqa, return_lse):
        if gqa:
            k = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
            v = v.repeat_interleave(q.size(1) // v.size(1), dim=1)
        scores = (q @ k.transpose(-1, -2) * scale).masked_fill(~mask, -torch.inf)
        values = scores.softmax(-1) @ v
        return (
            (values, SimpleNamespace(lse=scores.logsumexp(-1)))
            if return_lse
            else values
        )

    for kv, sink in ((1, False), (2, True)):
        q, k, v = [
            torch.randn(1, h, n, dim, requires_grad=True) for h in (heads, kv, kv)
        ]
        s = torch.randn(heads, requires_grad=True) if sink else None
        take = slice(rank * local, (rank + 1) * local)
        local_qkv = [
            t[:, :, take].detach().contiguous().requires_grad_() for t in (q, k, v)
        ]
        local_s = s.detach().clone().requires_grad_() if sink else None
        with patch.object(attention, "compiled_fa4", return_value=dense):
            actual = attention.sequence_fa4(
                *local_qkv, mask, 0.5, dist.group.WORLD, sinks=local_s
            )
        kr, vr = [t.repeat_interleave(heads // kv, dim=1) for t in (k, v)]
        scores = (q @ kr.transpose(-1, -2) * 0.5).masked_fill(~mask, -torch.inf)
        if sink:
            scores = torch.cat(
                (scores, s.view(1, heads, 1, 1).expand(1, heads, n, 1)), dim=-1
            )
        expected = (scores.softmax(-1)[..., :n] @ vr).transpose(1, 2)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        actual.backward(grad[:, take].contiguous())
        torch.testing.assert_close(actual, expected[:, take], atol=2e-6, rtol=2e-5)
        for shard, full in zip(local_qkv, (q, k, v), strict=True):
            torch.testing.assert_close(
                shard.grad, full.grad[:, :, take], atol=3e-6, rtol=2e-5
            )
        if sink:
            dist.all_reduce(local_s.grad)
            torch.testing.assert_close(local_s.grad, s.grad, atol=2e-6, rtol=2e-5)


def check_rank(rank, ranks, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=ranks,
        timeout=timedelta(seconds=90),
    )
    try:
        torch.manual_seed(5)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=128,
                intermediate_size=160,
                num_hidden_layers=1,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=4,
                attn_implementation="sdpa",
            )
        )
        sharded = deepcopy(model)

        def dense(q, k, v, mask, scale, gqa, lse):
            assert not lse
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
            )

        def parallel(module, q, k, v, attention_mask, *, sequence_group, scaling, **kw):
            return attention.sequence_fa4(
                q, k, v, attention_mask, scaling, sequence_group
            ), None

        ALL_ATTENTION_FUNCTIONS.register("cpu_ulysses", parallel)
        ALL_MASK_ATTENTION_FUNCTIONS.register("cpu_ulysses", flash_attention_mask)
        sharded.set_attn_implementation("cpu_ulysses")

        def rms(x, weight, eps, *, in_place):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight

        with (
            patch("liger_kernel.transformers.functional.liger_rms_norm", rms),
            patch(
                "liger_kernel.transformers.functional.liger_swiglu",
                lambda gate, up: F.silu(gate) * up,
            ),
        ):
            prepare_sequence_llama(sharded, ranks, pack_target=16)

        def cross_entropy(weight, hidden, targets, *, bias):
            return F.cross_entropy(
                F.linear(hidden, weight, bias), targets, reduction="sum"
            )

        for net in (model, sharded):
            patch_fused_loss(net, kernel=cross_entropy)
        rows = [
            {
                "input_ids": list(range(1, 14)),
                "labels": [-100] * 4 + [5] + [-100] * 7 + [13],
            },
            {
                "input_ids": list(range(20, 36)),
                "labels": [-100] * 5 + list(range(25, 36)),
            },
        ]
        reference = collate(rows, "cpu", "eager", preselect_labels=True)
        count = reference["loss_targets"].numel()
        baseline = model(**reference, num_items_in_batch=count).loss
        baseline.backward()
        batch = collate(
            rows,
            "cpu",
            "eager",
            preselect_labels=True,
            sequence_size=ranks,
            sequence_rank=rank,
        )
        assert batch["input_ids"].shape == (1, 4)
        with patch.object(attention, "compiled_fa4", return_value=dense):
            loss = sharded(
                **batch, sequence_group=dist.group.WORLD, num_items_in_batch=count
            ).loss
            (loss * ranks).backward()
        total = loss.detach().clone()
        dist.all_reduce(total)
        torch.testing.assert_close(total, baseline.detach(), atol=2e-6, rtol=2e-6)
        for a, b in zip(model.parameters(), sharded.parameters(), strict=True):
            dist.all_reduce(b.grad)
            b.grad.div_(ranks)
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
        for net in (model, sharded):
            torch.optim.AdamW(net.parameters(), lr=1e-5).step()
        for a, b in zip(model.parameters(), sharded.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)
        check_shared_kv_and_sinks(rank, ranks)
    finally:
        dist.destroy_process_group()


def test_sequence_parallel_llama_matches_single_rank(tmp_path):
    torch.multiprocessing.spawn(
        check_rank,
        args=(8, (tmp_path / "store").as_uri()),
        nprocs=8,
    )
