import json
from copy import deepcopy

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from genealogy_artifacts.attention import (
    FLEX_FA4,
    fa4_runtime,
    flex_fa4_forward,
    packed_block_mask,
)
from genealogy_artifacts.packing import collate, synthetic_packs


@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("block_size", [(128, 128), (256, 128)])
@pytest.mark.parametrize("lengths", [[1], [3, 2, 129, 1, 134], [513, 128, 511]])
def test_block_mask_keeps_exact_causal_document_pairs(lengths, block_size, window):
    lens = torch.tensor(lengths)
    docs = torch.repeat_interleave(torch.arange(len(lens)), lens)
    total = len(docs)
    tokens = torch.arange(total)
    expected = (docs[:, None] == docs[None, :]) & (tokens[:, None] >= tokens)
    if window is not None:
        expected &= tokens[None, :] > tokens[:, None] - window
    mask = packed_block_mask(
        [0, *lens.cumsum(0).tolist()], "cpu", block_size, window=window
    )

    def tiles(count, indices):
        out = torch.zeros(indices.shape[-2:], dtype=torch.bool)
        for i, n in enumerate(count[0, 0]):
            out[i, indices[0, 0, i, :n].long()] = True
        return out

    q_tile, k_tile = block_size
    partial = tiles(mask.kv_num_blocks, mask.kv_indices)
    full = tiles(mask.full_kv_num_blocks, mask.full_kv_indices)
    torch.testing.assert_close(partial, tiles(mask.q_num_blocks, mask.q_indices).T)
    torch.testing.assert_close(
        full, tiles(mask.full_q_num_blocks, mask.full_q_indices).T
    )
    assert not (partial & full).any()
    q, k = tokens[:, None], tokens[None, :]
    actual = full[q // q_tile, k // k_tile] | (
        partial[q // q_tile, k // k_tile] & mask.mask_mod(0, 0, q, k)
    )
    torch.testing.assert_close(actual, expected)


def test_synthetic_long_target_has_32768_labels_and_a_prompt():
    data = synthetic_packs(3, 42, 131072, "long-target", 65536)
    for indices in data.packs:
        rows = [data.rows[i] for i in indices]
        first = rows[0]
        assert len(first["input_ids"]) == 33280
        assert (first["labels"][:512] == -100).all()
        assert (first["labels"][512:] == first["input_ids"][512:]).all()
        assert first["supervised_tokens"] == 32768
        assert sum(len(row["input_ids"]) for row in rows) == 65536


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 CUDA grouped GEMMs")
@pytest.mark.parametrize("fused_weights", [False, True])
def test_gemma_global_tiled_backward_matches_independent_documents(fused_weights):
    from genealogy_artifacts.gemma_global_attention import packed_global_bmm_backward

    device = torch.device("cuda")
    lengths = (1029, 17)
    bounds = (0, lengths[0], sum(lengths))
    heads, kv_heads, width = 4, 2, 512
    generator = torch.Generator(device=device).manual_seed(1730)

    def sample(n):
        return torch.randn(
            1,
            n,
            bounds[-1],
            width,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )

    q = (sample(heads) * width**-0.5).requires_grad_()
    k, v = (sample(kv_heads).requires_grad_() for _ in range(2))
    dy = sample(heads) * width**-0.5
    mask = packed_block_mask(bounds, device, (128, 128))
    packed = packed_global_bmm_backward(q, k, v, mask, 1.0, fused_weights=fused_weights)
    actual = torch.autograd.grad(packed, (q, k, v), dy)
    separate = []
    for left, right in zip(bounds[:-1], bounds[1:], strict=True):
        keys, values = (
            x[:, :, left:right].float().repeat_interleave(heads // kv_heads, dim=1)
            for x in (k, v)
        )
        scores = q[:, :, left:right].float() @ keys.transpose(-1, -2)
        causal = torch.ones(
            right - left, right - left, dtype=torch.bool, device=device
        ).tril()
        separate.append(scores.masked_fill(~causal, -torch.inf).softmax(-1) @ values)
    reference = torch.cat(separate, dim=2)
    expected = torch.autograd.grad(reference, (q, k, v), dy.float())
    torch.testing.assert_close(packed.float(), reference, atol=0.025, rtol=0.025)
    for observed, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, target, atol=0.012, rtol=0.04)


@pytest.mark.parametrize("preselect", [False, True])
def test_collate_keeps_positions_and_assistant_labels(monkeypatch, preselect):
    monkeypatch.setattr(
        "genealogy_artifacts.packing.fa4_runtime",
        lambda device: {"block_size": [128, 128]},
    )
    data = synthetic_packs(1, 42, 320, "mixed", 768)
    batches = [
        collate(data.rows, "cpu", attention, preselect_labels=preselect)
        for attention in (FLEX_FA4, "eager")
    ]
    fields = (
        ("input_ids", "position_ids", "loss_hidden_positions", "loss_targets")
        if preselect
        else ("input_ids", "position_ids", "labels")
    )
    for key in fields:
        torch.testing.assert_close(batches[0][key], batches[1][key])
    boundaries = torch.tensor(
        [
            0,
            *torch.tensor([len(row["input_ids"]) for row in data.rows])
            .cumsum(0)
            .tolist(),
        ]
    )
    assert batches[0]["position_ids"][0, boundaries[:-1]].count_nonzero().item() == 0
    if preselect:
        count = sum(row["supervised_tokens"] for row in data.rows)
        assert batches[0]["loss_targets"].numel() == count


def test_explicit_fa4_rejects_cpu():
    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        fa4_runtime(torch.device("cpu"))


def test_empty_pack_keeps_zero_qk_gradients_for_gqa():
    q = torch.randn(1, 4, 1, 128, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 1, 128, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 1, 128, dtype=torch.bfloat16, requires_grad=True)
    output, _ = flex_fa4_forward(None, q, k, v, None, empty_pack=True)
    torch.testing.assert_close(output, v.repeat_interleave(2, dim=1).transpose(1, 2))
    (output.sum() * 0).backward()
    for tensor in (q, k, v):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


def require_fa4():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (
        9,
        10,
    ):
        pytest.skip("requires Hopper or datacenter Blackwell")
    return torch.device("cuda", torch.cuda.current_device())


def test_fa4_gqa_against_unpacked_eager_with_checkpoint_and_trace(tmp_path):
    device = require_fa4()
    torch.manual_seed(42)
    lengths = [17, 126, 258, 21]
    total = sum(lengths)
    args = tuple(
        torch.randn(1, heads, total, 128, device=device, dtype=torch.bfloat16)
        for heads in (8, 2, 2)
    )
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    mask = packed_block_mask(starts, device, tuple(fa4_runtime(device)["block_size"]))

    def explicit_eager(q, k, v):
        outputs = []
        for qs, ks, vs in zip(
            q.split(lengths, dim=2),
            k.split(lengths, dim=2),
            v.split(lengths, dim=2),
            strict=True,
        ):
            ks = ks.repeat_interleave(4, dim=1)
            vs = vs.repeat_interleave(4, dim=1)
            scores = (qs @ ks.transpose(-2, -1)).float() * (128**-0.5)
            causal = torch.ones_like(scores, dtype=torch.bool).tril()
            outputs.append(
                scores.masked_fill(~causal, -torch.inf).softmax(-1) @ vs.float()
            )
        return torch.cat(outputs, dim=2).transpose(1, 2)

    def fa4(q, k, v):
        return flex_fa4_forward(None, q, k, v, mask, scaling=128**-0.5)[0]

    upstream = torch.randn(1, total, 8, 128, device=device, dtype=torch.bfloat16)

    def run(fn):
        inputs = tuple(t.detach().requires_grad_() for t in args)
        result = fn(*inputs)
        result.backward(upstream.to(result.dtype))
        return result.detach().float(), tuple(x.grad.float() for x in inputs)

    expected, expected_grad = run(explicit_eager)
    actual, actual_grad = run(fa4)
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
    for plain, ref in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(plain, ref, atol=0.06, rtol=0.04)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profiler:
        recomputed, recomputed_grad = run(
            lambda *inputs: checkpoint(fa4, *inputs, use_reentrant=False)
        )
    trace = tmp_path / "fa4-trace.json"
    profiler.export_chrome_trace(str(trace))
    kernel_names = {
        item["name"].lower()
        for item in json.loads(trace.read_text())["traceEvents"]
        if item.get("cat") == "kernel"
    }
    for direction in ("forward", "backward"):
        assert any(
            "flash" in name
            and direction in name
            and ("cutlass" in name or "cute" in name)
            for name in kernel_names
        ), sorted(kernel_names)
    torch.testing.assert_close(recomputed, actual, atol=0.004, rtol=0.004)
    for lhs, rhs in zip(recomputed_grad, actual_grad, strict=True):
        torch.testing.assert_close(lhs, rhs, atol=0.016, rtol=0.016)
    print(
        "FA4 max attention and grad errors against eager:",
        (actual - expected).abs().max().item(),
        [float((a - b).abs().max()) for a, b in zip(actual_grad, expected_grad)],
    )
    print(
        "FA4 max recomputation gradient differences:",
        [float((a - b).abs().max()) for a, b in zip(recomputed_grad, actual_grad)],
    )


def test_fa4_apertus_loss_adamw_and_resume_with_partial_batch(tmp_path):
    from transformers import Apertus1p5TextConfig, Apertus1p5TextForCausalLM

    from genealogy_artifacts.attention import register_packed_attention
    from genealogy_artifacts.qualification import packed_parity

    device = require_fa4()
    torch.manual_seed(42)
    register_packed_attention(FLEX_FA4)
    config = Apertus1p5TextConfig(
        vocab_size=320,
        hidden_size=256,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        use_cache=False,
    )
    base = Apertus1p5TextForCausalLM(config).to(device, dtype=torch.bfloat16)
    data = synthetic_packs(1, 42, 320, "mixed", 768)
    base.set_attn_implementation(FLEX_FA4)
    packed_parity(base, data.rows, FLEX_FA4, device, 32, False, True)
    states = {}
    losses = {}
    saved = tmp_path / "state.pt"

    def adam_step(model, masters, optimizer):
        for master, parameter in zip(masters, model.parameters(), strict=True):
            master.grad = parameter.grad.float()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for parameter, master in zip(model.parameters(), masters, strict=True):
                parameter.copy_(master)

    for backend in ("eager", FLEX_FA4):
        model = deepcopy(base).train()
        model.set_attn_implementation(backend)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        masters = [p.detach().float().requires_grad_() for p in model.parameters()]
        optimizer = torch.optim.AdamW(masters, lr=2e-5)
        losses[backend] = []
        for index, examples in enumerate((data.rows[:-1], data.rows[-1:])):
            model.zero_grad(set_to_none=True)
            denominator = sum(row["supervised_tokens"] for row in examples)
            for rows in (examples[:2], examples[2:]):
                # The empty accumulation slot represents an exhausted rank.
                batch = collate(rows, device, backend)
                loss = model(**batch, num_items_in_batch=denominator).loss
                losses[backend].append(loss.detach().float())
                loss.backward()
            adam_step(model, masters, optimizer)
            if index == 0 and backend == FLEX_FA4:
                torch.save((model.state_dict(), masters, optimizer.state_dict()), saved)
            states[backend] = {
                name: master.detach() - base.get_parameter(name).detach().float()
                for name, master in zip(
                    dict(model.named_parameters()), masters, strict=True
                )
            }
    torch.testing.assert_close(
        torch.stack(losses[FLEX_FA4]),
        torch.stack(losses["eager"]),
        atol=0.015,
        rtol=0.015,
    )
    max_update_rmse = 0.0
    for name, update in states[FLEX_FA4].items():
        reference = states["eager"][name]
        error = (update - reference).square().mean().sqrt()
        scale = reference.square().mean().sqrt()
        assert error <= 3e-6 + 0.08 * scale, (name, error.item(), scale.item())
        max_update_rmse = max(max_update_rmse, error.item())
    print(f"FA4 vs eager maximum AdamW update RMSE: {max_update_rmse:g}")

    weights, saved_masters, moments = torch.load(saved, map_location=device)
    model.load_state_dict(weights)
    with torch.no_grad():
        for master, restored in zip(masters, saved_masters, strict=True):
            master.copy_(restored)
    optimizer.load_state_dict(moments)
    model.zero_grad(set_to_none=True)
    row = data.rows[-1]
    for rows in ([row], []):
        model(
            **collate(rows, device, FLEX_FA4),
            num_items_in_batch=row["supervised_tokens"],
        ).loss.backward()
    adam_step(model, masters, optimizer)
    max_resume_diff = 0.0
    for name, master in zip(dict(model.named_parameters()), masters, strict=True):
        update = master.detach() - base.get_parameter(name).detach().float()
        diff = (update - states[FLEX_FA4][name]).abs().max().item()
        max_resume_diff = max(max_resume_diff, diff)
        torch.testing.assert_close(update, states[FLEX_FA4][name], atol=2e-6, rtol=0)
    print(f"FA4 checkpoint resume max weight difference: {max_resume_diff:g}")


@pytest.mark.parametrize(
    "model_type,experts", [("llama", None), ("gpt_oss", 32), ("gpt_oss", 128)]
)
def test_posttrain_sft_uses_fa4_and_matches_unpacked(model_type, experts):
    from types import SimpleNamespace

    from transformers import AutoModelForCausalLM, GptOssConfig, LlamaConfig

    from genealogy_artifacts.posttrain_updates import (
        sft_attention,
        sft_nll,
        token_logps,
        update_sft,
    )

    device = require_fa4()
    torch.manual_seed(37)
    shared = dict(
        vocab_size=320,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=64,
        num_key_value_heads=8,
        use_cache=False,
    )
    config = (
        LlamaConfig(**shared, head_dim=128)
        if model_type == "llama"
        else GptOssConfig(
            **shared,
            head_dim=64,
            sliding_window=128,
            num_local_experts=experts,
            num_experts_per_tok=4,
            layer_types=["full_attention", "sliding_attention"],
        )
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model = model.to(device, dtype=torch.bfloat16).train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    data = synthetic_packs(1, 42, 320, "mixed", 768)
    rows = [
        SimpleNamespace(key=r["request_id"], tokens=r["input_ids"], labels=r["labels"])
        for r in data.rows
    ]
    tokenizer = SimpleNamespace(pad_token_id=0)
    reference = deepcopy(model)
    count = sum(row["supervised_tokens"] for row in data.rows)
    expected = torch.cat(
        [
            -token_logps(
                reference, [row.tokens], [[int(x) != -100 for x in row.labels]], 0
            )
            for row in rows
        ]
    )
    (expected.sum() / count).backward()
    with sft_attention(model):
        assert model.config._attn_implementation == FLEX_FA4
        actual = sft_nll(model, tokenizer, rows)
        (actual.sum() / count).backward()
        assert sft_nll(model, tokenizer, [], dummy_token=1).numel() == 0
    assert model.config._attn_implementation == "eager"
    torch.testing.assert_close(actual, expected, atol=0.035, rtol=0.015)
    for (name, param), ref in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(
            param.grad.float(),
            ref.grad.float(),
            atol=0.005,
            rtol=0.10,
            msg=lambda msg: f"{name}: {msg}",
        )
        if name.endswith(".sinks"):
            assert param.grad.count_nonzero().item() > 0
    model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    stats = update_sft(
        model,
        tokenizer,
        {"context": 768, "micro_batch_size": len(rows), "max_grad_norm": 1.0},
        [("tiny", row) for row in rows],
        optimizer,
        list(model.parameters()),
    )
    assert stats["loss"] == pytest.approx(expected.mean().item(), abs=0.02)
    assert stats["sources"]["tiny"]["target_tokens"] == count


@pytest.mark.parametrize("unified", [False, True])
def test_gemma_geometry_requires_causal_text(unified):
    from types import SimpleNamespace

    from transformers import Gemma4TextConfig, Gemma4UnifiedTextConfig

    from genealogy_artifacts.posttrain_updates import (
        packed_sft_batch,
        packed_sft_window,
    )

    family = Gemma4UnifiedTextConfig if unified else Gemma4TextConfig
    config = family(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        head_dim=256,
        global_head_dim=512,
    )
    assert packed_sft_window(config) == config.sliding_window
    config._attn_implementation = "flex_fa4"
    config.max_position_embeddings = 32
    model = SimpleNamespace(config=config, _packed_sliding_tile=(128, 64))
    with pytest.raises(ValueError, match="32-position limit"):
        packed_sft_batch(model, [SimpleNamespace(tokens=range(33))], 0)
    config.use_bidirectional_attention = "all"
    with pytest.raises(ValueError, match="Unsupported packed Gemma"):
        packed_sft_window(config)


@pytest.mark.parametrize("unified", [True, False], ids=["12B-geometry", "31B-geometry"])
def test_gemma_packed_training_against_separate_examples(unified):
    from types import SimpleNamespace

    from transformers import (
        AutoModelForCausalLM,
        Gemma4TextConfig,
        Gemma4UnifiedTextConfig,
    )

    from genealogy_artifacts.posttrain_updates import (
        packed_sft_batch,
        sft_attention,
        sft_loss_sum,
    )

    device = require_fa4()
    torch.manual_seed(815)
    family = Gemma4UnifiedTextConfig if unified else Gemma4TextConfig
    config = family(
        vocab_size=512,
        hidden_size=96,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=16 if unified else 32,
        num_key_value_heads=8 if unified else 16,
        num_global_key_value_heads=1 if unified else 4,
        num_kv_shared_layers=0,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        hidden_size_per_layer_input=0,
        sliding_window=55,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=0.75,
    )
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device)
    # Gemma's reference eagerly rounds QK to BF16 before softmax. Keep the
    # untrained fixture's scores in the nonsaturated regime on both head widths.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.fill_(layer.self_attn.head_dim**-0.5)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    reference = deepcopy(model)
    rows = []
    separate = []
    losses = []
    for length in (141, 86):
        ids = torch.randint(4, 512, (1, length), device=device)
        labels = ids[0].clone()
        labels[: length // 3] = -100
        rows.append(SimpleNamespace(tokens=ids[0].tolist(), labels=labels.tolist()))
        logits = reference(ids, use_cache=False).logits
        separate.append(logits.detach())
        losses.append(
            torch.nn.functional.cross_entropy(
                logits[0, :-1].float(),
                labels[1:],
                reduction="sum",
            )
        )
    count = sum(label != -100 for row in rows for label in row.labels)
    expected = sum(losses) / count
    expected.backward()
    with sft_attention(model, fused_loss=True):
        batch = packed_sft_batch(model, rows, 0)
        batch.pop("loss_targets")
        batch.pop("loss_hidden_positions")
        with torch.no_grad():
            packed = model(**batch, use_cache=False).logits
        torch.testing.assert_close(
            packed, torch.cat(separate, dim=1), atol=0.028, rtol=0.05
        )
        loss = sft_loss_sum(model, None, rows) / count
        torch.testing.assert_close(loss, expected, atol=0.012, rtol=0.002)
        loss.backward()
    max_grad_error = 0.0
    for (name, param), ref in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        max_grad_error = max(
            max_grad_error, (param.grad.float() - ref.grad.float()).abs().max().item()
        )
        torch.testing.assert_close(
            param.grad.float(),
            ref.grad.float(),
            atol=0.0015,
            rtol=0.10,
            msg=lambda msg: f"{name}: {msg}",
        )
    print(
        json.dumps(
            {
                "gemma_geometry": "12B" if unified else "31B",
                "logit_max_abs": (packed.float() - torch.cat(separate, dim=1).float())
                .abs()
                .max()
                .item(),
                "loss_abs": (loss.detach() - expected.detach()).abs().item(),
                "gradient_max_abs": max_grad_error,
                "parameter_tensors": len(list(model.parameters())),
            }
        )
    )
