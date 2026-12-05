from types import SimpleNamespace

import pytest
import torch
from transformers import (
    Apertus1p5TextConfig,
    AutoModelForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedTextConfig,
    GptOssConfig,
    LlamaConfig,
)

from genealogy_artifacts.posttrain_data import Task
from genealogy_artifacts.posttrain_rollouts import Trajectory, padded, sample
from genealogy_artifacts.posttrain_updates import group_advantages, rl_objective
from genealogy_artifacts.posttrain_zero3 import rl_plan


def test_scoring_round_trace_waits_for_completed_events_and_preserves_engine():
    from scripts.benchmark_envscaler import scoring_round_trace

    class Event:
        def __init__(self, index):
            self.index = index

        def query(self):
            return self.index < finished[0]

        def elapsed_time(self, other):
            assert other.query()
            return 5 * (other.index - self.index)

    finished, events, observations = [0], [], []

    def record():
        event = Event(len(events))
        events.append(event)
        return event

    engine = SimpleNamespace(
        set_gradient_accumulation_boundary=lambda value: value,
        backward=lambda value, scale_wrt_gas: value,
    )
    original = engine.backward
    with scoring_round_trace(
        engine, [103], 2, lambda _event, **row: observations.append(row), record
    ):
        for i in range(4):
            assert engine.set_gradient_accumulation_boundary(i % 2 == 1) == (i % 2 == 1)
            assert engine.backward(17, scale_wrt_gas=False) == 17
        assert not observations
        finished[0] = 7
    assert engine.backward is original
    assert [row["transcript_positions"] for row in observations] == [103, 0, 103]
    assert [row["pass_index"] for row in observations] == [0, 0, 1]
    assert all(row["compute_stream_seconds"] == 0.005 for row in observations)


FAMILIES = [
    Apertus1p5TextConfig,
    Gemma4UnifiedTextConfig,
    Gemma4TextConfig,
    LlamaConfig,
    GptOssConfig,
]
TOKENIZER = SimpleNamespace(pad_token_id=0, eos_token_id=2)


@pytest.mark.parametrize("family", [Gemma4UnifiedTextConfig, Gemma4TextConfig])
def test_empty_cpu_scoring_rank_traverses_trainable_parameters(family):
    from genealogy_artifacts.posttrain_updates import sft_nll

    model = student(family)
    result = sft_nll(model, TOKENIZER, [], dummy_token=1)
    assert result.shape == (0,)
    result.sum().backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) == 0


@pytest.mark.parametrize("family", [Gemma4UnifiedTextConfig, Gemma4TextConfig])
def test_action_bounded_scoring_preserves_gemma_adam(family):
    from copy import deepcopy

    from genealogy_artifacts.posttrain_updates import rl_minibatches

    stage = dict(
        logprob_backend="packed",
        temperature=0.8,
        clip_ratio=0.2,
        context=16,
        score_pack_tokens=32,
        score_best_fit=True,
        micro_batch_size=4,
        agent_micro_batch_size=4,
    )
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(2)]
    reference = student(family)
    models = [reference, deepcopy(reference)]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-5) for m in models]
    for step in range(3):
        rows = []
        for i in range(16):
            n = 4 + (3 * i + step) % 9
            mask = [False] + [j % 3 != 0 for j in range(1, n)]
            row = Trajectory(
                tasks[i // 8],
                [(j + i + step) % 55 + 1 for j in range(n)],
                mask,
                reward=0 if i < 8 else (i % 8) / 7,
            )
            rows.append(row)
        denom = sum(sum(t.mask) for t in rows)
        weighted = [
            (t, a)
            for t, a in zip(
                rows, group_advantages([r.reward for r in rows], 8), strict=True
            )
            if a
        ]
        outputs = []
        for model, opt, spec in zip(
            models, optimizers, (stage, dict(stage, score_pack_actions=8)), strict=True
        ):
            packs = rl_minibatches(weighted, spec)
            traces = {}
            loss = 0.0
            opt.zero_grad()
            for pack in packs:
                obj, old = rl_objective(model, TOKENIZER, spec, pack, None)
                for (r, _), values in zip(
                    pack, old.split([sum(r.mask) for r, _ in pack]), strict=True
                ):
                    traces[r.tokens[0]] = values
                (obj / denom).backward()
                loss += float(obj.detach()) / denom
            grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.06, error_if_nonfinite=True
            )
            opt.step()
            outputs.append((traces, loss, grads, norm, len(packs)))
        a, b = outputs
        assert b[-1] > a[-1]
        torch.testing.assert_close(a[:-1], b[:-1], rtol=1e-4, atol=3e-6)
        for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=3e-6)
            torch.testing.assert_close(
                optimizers[0].state[p], optimizers[1].state[q], rtol=1e-4, atol=3e-6
            )


def student(family, device="cpu"):
    args = dict(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16384,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=2,
        head_dim=16,
    )
    if family in (Gemma4TextConfig, Gemma4UnifiedTextConfig):
        args.update(
            head_dim=256,
            global_head_dim=512,
            num_global_key_value_heads=1,
            num_kv_shared_layers=0,
            hidden_size_per_layer_input=0,
            attention_k_eq_v=True,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
            final_logit_softcapping=0.3,
        )
    if family == GptOssConfig:
        args.update(num_local_experts=4, num_experts_per_tok=1)
    torch.manual_seed(31)
    model = AutoModelForCausalLM.from_config(
        family(**args),
        attn_implementation="eager" if family == GptOssConfig else "sdpa",
    )
    return model.eval().to(device)


def _native_abort_rank(rank, rendezvous):
    import time

    import torch.distributed as dist

    from genealogy_artifacts.posttrain_zero3 import Mesh

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = Mesh()

        def fail_or_wait(check):
            if rank == 0:
                raise ValueError("native qualification failure")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                check()
                time.sleep(0.01)
            raise AssertionError("Peer decoder missed the failure signal")

        for _ in range(2):
            with pytest.raises(RuntimeError) as exc:
                mesh.live_rollouts(fail_or_wait)
            assert "native qualification failure" in str(exc.value)
            assert "Another rank failed" in str(exc.value)
            assert mesh.live_rollouts(lambda check: (check(), rank)[1]) == rank
    finally:
        dist.destroy_process_group()


def test_native_failure_stops_other_ranks_and_clears_between_updates(tmp_path):
    torch.multiprocessing.spawn(
        _native_abort_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


@torch.no_grad()
def _expert_replica_rank(rank, rendezvous):
    import os

    import torch.distributed as dist
    from transformers.integrations.moe import grouped_mm_experts_forward
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    from genealogy_artifacts.posttrain_expert_rollout import (
        expert_partitions,
        expert_views,
    )
    from genealogy_artifacts.posttrain_zero3 import Mesh

    os.environ.update(LOCAL_WORLD_SIZE="2", LOCAL_RANK=str(rank % 2))
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        mesh = Mesh()
        replica, group = mesh.native_tensor_group(2)
        for count in (32, 128):
            torch.manual_seed(count)
            config = GptOssConfig(
                hidden_size=64,
                intermediate_size=64,
                num_local_experts=count,
                num_experts_per_tok=4,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=32,
            )
            model = GptOssForCausalLM(config).to(torch.bfloat16)
            experts = model.model.layers[0].mlp.experts
            params = list(experts.parameters(recurse=False))
            for param in params:
                param.normal_(std=0.08)
            pointers = [p.data_ptr() for p in params]
            for version in (1, 2):
                for param in params:
                    param.add_(1 / 256)
                    param.ds_shape, param.ds_numel = param.shape, param.numel()
                    param.ds_tensor = param.flatten().chunk(4)[rank].clone()
                modules, _, first = expert_partitions(
                    model, replica.local_rank, 2, trainer_world=4
                )
                expected = [p.chunk(2)[replica.local_rank].clone() for p in params]
                # Different inputs expose accidental full-world reductions.
                torch.manual_seed(91 + rank // 2 + version)
                x = torch.randn(21, 64).bfloat16()
                scores, ids = torch.randn(21, count).topk(4)
                scores = scores.softmax(-1).bfloat16()
                reference = grouped_mm_experts_forward(experts, x, ids, scores)
                with expert_views(
                    modules, first, group=group, replica_size=2, device=x.device
                ):
                    for p, shard in zip(params, expected, strict=True):
                        torch.testing.assert_close(p, shard, atol=0, rtol=0)
                    torch.testing.assert_close(
                        experts(x, ids, scores), reference, atol=0, rtol=0
                    )
                assert [p.data_ptr() for p in params] == pointers
    finally:
        dist.destroy_process_group()


def test_host_local_expert_replicas_refresh_live_shards_and_reduce_independent_routes(
    tmp_path,
):
    torch.multiprocessing.spawn(
        _expert_replica_rank,
        args=((tmp_path / "expert-rendezvous").as_uri(),),
        nprocs=4,
    )


@pytest.mark.parametrize("width", [4, 8, 12])
@pytest.mark.parametrize("indices", [None, [2, 0, 2, 1]])
def test_graph_prefill_copies_contiguous_ring_segments(width, indices):
    from genealogy_artifacts.posttrain_graph_decode import DecodeCache

    n = min(4, width)
    source = torch.arange(3 * 2 * n * 4).reshape(3, 2, n, 4)
    layer = SimpleNamespace(
        is_initialized=True, keys=source, values=-source, sliding_window=5
    )
    past = SimpleNamespace(layers=[layer])
    rows = torch.tensor(indices) if indices is not None else None
    cache = DecodeCache(past, len(indices) if indices else 3, 16, torch.device("cpu"))
    cache.fill(past, rows, width)
    slots = torch.arange(width - n, width).remainder(5)
    for dest, original in zip(cache.layers[0], (layer.keys, layer.values), strict=True):
        expected = torch.zeros_like(dest)
        expected.index_copy_(2, slots, original if rows is None else original[rows])
        torch.testing.assert_close(dest, expected, rtol=0, atol=0)


@pytest.mark.parametrize("family", FAMILIES)
def test_shared_prefill_preserves_generation_contract(family):
    model = student(family)
    model.generation_config.suppress_tokens = [11, 19]
    prompts = [[3, 5, 6, 7, 8], [3, 5, 6, 7, 8], [4, 8], [4, 8]]
    for temperature in [0, 0.8]:
        results = []
        for shared in [False, True]:
            torch.manual_seed(42)
            results.append(
                sample(
                    model,
                    TOKENIZER,
                    prompts,
                    5,
                    temperature,
                    synced_gpus=False,
                    share_prefill=shared,
                )
            )
        assert results[0] == results[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("family", FAMILIES[:-1])
@torch.no_grad()
def test_graph_teacher_forced_logits_across_ring_wraps(family):
    from genealogy_artifacts.posttrain_graph_decode import DecodeGraph

    model = student(family, "cuda")
    # Explicit fp32 isolates mask, position and KV layout correctness from BF16
    # reduction differences between attention kernels at different cache lengths.
    unique = [[3, 7, 6, 9, 8, 17, 13], [4, 7, 5]]
    ids, mask = padded(unique, 0, model.device, left=True)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    past = model(
        input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=True
    ).past_key_values
    graph = DecodeGraph(model, past, 4, 64)
    rows = torch.tensor([0, 1, 0, 1], device=model.device)
    sequences = [unique[i].copy() for i in (0, 1, 0, 1)]
    for _ in range(2):
        graph.cache.fill(past, rows, ids.size(1))
        graph.starts.copy_((ids.size(1) - mask.sum(1))[rows, None])
        for step in range(8):
            values = [5 + step, 25 - step, 12 + step, 33 - step]
            for seq, token in zip(sequences, values, strict=True):
                seq.append(token)
            current, valid = padded(sequences, 0, model.device, left=True)
            expected = model(
                input_ids=current,
                position_ids=(valid.cumsum(-1) - 1).clamp(min=0),
                attention_mask=valid,
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1]
            actual = graph.replay(
                torch.tensor(values, device=model.device), ids.size(1) + step
            )
            torch.testing.assert_close(actual, expected, rtol=5e-4, atol=3e-5)
        sequences = [unique[i].copy() for i in (0, 1, 0, 1)]


@pytest.mark.parametrize(
    "backend",
    [
        "replicated_envscaler",
        "tensor_parallel_envscaler",
        "expert_parallel_envscaler",
        "vllm_envscaler",
    ],
)
def test_grpo_group_order_global_denominator_and_balanced_scoring(backend):
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(2)]
    rewards = [0, 1, 0, 1, 1, 1, 1, 1]
    items = [
        Trajectory(tasks[i // 4], [3] * (i + 2), [False] + [True] * (i + 1), reward=r)
        for i, r in enumerate(rewards)
    ]
    spec = dict(
        samples_per_prompt=4,
        micro_batch_size=2,
        agent_micro_batch_size=2,
        logprob_backend="selected",
        rollout_backend=backend,
    )
    (tokens, counts, _, _), shards = rl_plan([("rl", t) for t in tasks], items, spec, 4)
    assert tokens == sum(sum(i.mask) for i in items)
    assert counts["rl"]["mixed_reward_groups"] == 1
    assert [len(s) for s in shards] == [1, 1, 1, 1]
    normalized = group_advantages(rewards, 4)
    assert sorted(
        (len(row.tokens), float(a))
        for shard in shards
        for group in shard
        for row, a in group
    ) == sorted(
        (len(row.tokens), float(a))
        for row, a in zip(items, normalized, strict=True)
        if a
    )


def test_gemma_packed_scoring_distributes_existing_packs_by_synchronous_round():
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(5)]
    lengths = (16, 11, 16, 5, 15, 6, 15, 2, 13, 2, 12, 8, 11, 5, 8, 3, 8, 1, 5, 2)
    items = [
        Trajectory(tasks[i // 4], [i] * n, [False] + [True] * (n - 1), reward=i % 2)
        for i, n in enumerate(lengths)
    ]
    spec = dict(
        samples_per_prompt=4,
        micro_batch_size=3,
        agent_micro_batch_size=3,
        logprob_backend="packed",
        context=16,
        score_pack_tokens=20,
    )
    batch = [("rl", task) for task in tasks]
    metrics, original = rl_plan(
        batch, items, dict(spec, rollout_backend="replicated_envscaler"), 4
    )
    result, optimized = rl_plan(
        batch, items, dict(spec, rollout_backend="tensor_parallel_envscaler"), 4
    )
    assert result == metrics

    def signatures(shards):
        return sorted(
            tuple((t.tokens[0], a) for t, a in pack) for rank in shards for pack in rank
        )

    assert signatures(original) == signatures(optimized)
    sizes = [
        sum(len(t.tokens) for t, _ in pack)
        for round_idx in range(max(map(len, optimized)))
        for rank in optimized
        for pack in rank[round_idx : round_idx + 1]
    ]
    assert sizes == sorted(sizes, reverse=True)
    assert max(map(len, optimized)) - min(map(len, optimized)) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Compiled BF16 policy scorer")
@pytest.mark.parametrize(
    "family", [Gemma4TextConfig, Gemma4UnifiedTextConfig, GptOssConfig, LlamaConfig]
)
def test_compiled_policy_loss_preserves_clipped_gradients(family):
    model = student(family, "cuda").to(torch.bfloat16)
    task = Task("sample", [])
    rows = [
        (Trajectory(task, [1, 4, 5, 6, 7], [False, True, False, True, True]), 0.7),
        (Trajectory(task, [1, 8, 3], [False, True, True]), -0.6),
    ]
    spec = dict(logprob_backend="selected", temperature=0.8, clip_ratio=0.2)
    _, previous = rl_objective(model, TOKENIZER, spec, rows, None)
    old = previous + previous.new_tensor([0.4, 0.0, -0.1, -0.4, 0.1])

    def gradients():
        model.zero_grad(set_to_none=True)
        loss, _ = rl_objective(model, TOKENIZER, spec, rows, old)
        loss.backward()
        return loss.detach(), {
            k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
        }

    expected, reference = gradients()
    spec["compile_policy_loss"] = True
    actual, optimized = gradients()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert optimized.keys() == reference.keys()
    for name in reference:
        torch.testing.assert_close(
            optimized[name], reference[name], rtol=0.01, atol=1e-6
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_rl_policy_scoring_reference(family):
    model = student(family)
    items = [
        (
            Trajectory(
                Task("a", []), [3, 7, 9, 8, 21], [False, True, False, True, True]
            ),
            0.7,
        ),
        (Trajectory(Task("b", []), [2, 6, 17], [False, False, True]), -0.4),
    ]
    results = []
    for backend in ["selected", "packed"]:
        model.zero_grad()
        spec = {"temperature": 0.8, "clip_ratio": 0.2, "logprob_backend": backend}
        _, current = rl_objective(model, TOKENIZER, spec, items, None)
        old = current + torch.tensor([0.4, -0.5, 0.15, -0.04])
        loss, _ = rl_objective(model, TOKENIZER, spec, items, old)
        loss.backward()
        results.append(
            (current, loss.detach(), model.get_output_embeddings().weight.grad.clone())
        )
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-6)


@torch.no_grad()
def test_ordered_prefix_batch_shares_kv_and_preserves_parent_on_append():
    from genealogy_artifacts.posttrain_prefill import (
        PromptPrefill,
        selected_prefix_cache,
    )

    model = student(Gemma4TextConfig)
    prompts = [(12, 13, 14, 15, 16, 17), (18, 19, 20, 21)]
    parent, _ = PromptPrefill()(model, prompts, 0)
    child = selected_prefix_cache(
        model.config, {0: (parent, [0, 1], [0, 1])}, [6, 4], 6, model.device
    )
    for original, shared in zip(parent.layers, child.layers, strict=True):
        if original.is_initialized:
            assert original.keys.data_ptr() == shared.keys.data_ptr()
            assert original.values.data_ptr() == shared.values.data_ptr()
    snapshots = [(layer.keys.clone(), layer.values.clone()) for layer in parent.layers]
    model(
        input_ids=torch.tensor([[22], [23]]),
        position_ids=torch.tensor([[6], [4]]),
        attention_mask=torch.tensor([[1] * 7, [0, 0, 1, 1, 1, 1, 1]]),
        past_key_values=child,
        use_cache=True,
    )
    for layer, (keys, values) in zip(parent.layers, snapshots, strict=True):
        torch.testing.assert_close(layer.keys, keys)
        torch.testing.assert_close(layer.values, values)


@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_uniform_suffix_keeps_compact_kv_for_unequal_parents(family):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    history = PromptPrefill(chunk_tokens=3)
    parents = [(11, 18, 26), (12, 17, 19, 21, 23, 25)]
    history(model, parents, 0)
    prompts = [p + tuple(range(30, 40)) for p in reversed(parents)]
    cached, logits = history(model, prompts, 0)
    fresh, reference = PromptPrefill()(model, prompts, 0)
    torch.testing.assert_close(logits, reference, atol=3e-5, rtol=1e-4)
    assert history.reused_tokens == 9
    for layer, expected in zip(cached.layers, fresh.layers, strict=True):
        if layer.is_initialized:
            for buf, ref in (
                (layer.keys, expected.keys),
                (layer.values, expected.values),
            ):
                assert buf.untyped_storage().nbytes() == buf.nbytes
                for i, row in enumerate(prompts):
                    n = min(len(row), buf.size(2))
                    torch.testing.assert_close(
                        buf[i, :, -n:], ref[i, :, -n:], atol=4e-5, rtol=1e-4
                    )


@pytest.mark.parametrize("family", FAMILIES[:-1])
@pytest.mark.parametrize("chunk_tokens", [4, 512])
@torch.no_grad()
def test_incremental_turn_prefill_matches_fresh_left_padded_reference(
    family, chunk_tokens
):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    history = PromptPrefill(chunk_tokens=chunk_tokens)
    prompts = [(3, 7, 6, 9, 8, 17, 13), (4, 7, 5)]
    _, fresh_logits = history(model, prompts, 0)
    _, expected = PromptPrefill()(model, prompts, 0)
    torch.testing.assert_close(fresh_logits, expected, atol=3e-5, rtol=1e-4)
    # Shuffled and repeated parents, unequal suffix lengths, and window crossings.
    prefixes = [
        prompts[1] + (9, 10),
        prompts[0] + (12, 11, 7),
        prompts[0] + (12, 8, 4, 6, 9, 2, 5, 7),
    ]
    for turns in [prefixes, [prefixes[2] + (21, 7, 4), prefixes[0] + (19,)]]:
        past, logits = history(model, turns, 0)
        reference, expected = PromptPrefill()(model, turns, 0)
        assert history.reused_tokens > 0
        torch.testing.assert_close(logits, expected, atol=3e-5, rtol=1e-4)
        for a, b in zip(past.layers, reference.layers, strict=True):
            if a.is_initialized:
                for i, row in enumerate(turns):
                    n = min(a.keys.size(2), len(row))
                    torch.testing.assert_close(
                        a.keys[i, :, -n:], b.keys[i, :, -n:], atol=4e-5, rtol=1e-4
                    )
                    torch.testing.assert_close(
                        a.values[i, :, -n:], b.values[i, :, -n:], atol=4e-5, rtol=1e-4
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA decode")
@pytest.mark.parametrize("dim,kv", [(128, 2), (256, 4), (512, 1)])
def test_split_decode_masked_grouped_heads_and_fp8_storage(dim, kv):
    from genealogy_artifacts.posttrain_decode_kernel import quantize_kv, split_decode
    from genealogy_artifacts.posttrain_graph_decode import (
        grouped_decode_attention,
    )

    torch.manual_seed(8)
    q = torch.randn((3, 8, 1, dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((3, kv, 193, dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    mask = (
        torch.arange(193, device="cuda")[None, :]
        < torch.tensor([0, 71, 188], device="cuda")[:, None]
    )[:, None, None, :]
    for fp8 in [False, True]:
        keys, ks = quantize_kv(k) if fp8 else (k, None)
        vals, vs = quantize_kv(v) if fp8 else (v, None)
        kref = (keys.float() * ks).bfloat16() if fp8 else keys
        vref = (vals.float() * vs).bfloat16() if fp8 else vals
        expected = grouped_decode_attention(
            None, q, kref, vref, mask, scaling=dim**-0.5
        )[0]
        y = split_decode(q, keys, vals, mask, dim**-0.5, (ks, vs) if fp8 else None)
        torch.testing.assert_close(y, expected, rtol=0.018, atol=0.0025)
        assert not y[0].any()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Hopper / datacenter Blackwell",
)
@pytest.mark.parametrize("family", FAMILIES[:3])
def test_native_cuda_packed_grpo_update_matches_separate_examples(family):
    from genealogy_artifacts.posttrain_updates import sft_attention

    model = student(family, "cuda").bfloat16()
    tasks = [
        (
            Trajectory(
                Task("x", []),
                [3, 5, 8, 7, 4, 2],
                [False, False, True, True, False, True],
            ),
            0.9,
        ),
        (Trajectory(Task("y", []), [2, 4, 9, 6], [False, True, False, True]), -0.4),
    ]
    spec = {"temperature": 0.8, "clip_ratio": 0.2, "logprob_backend": "selected"}
    _, old = rl_objective(model, TOKENIZER, spec, tasks, None)
    old = old + torch.tensor([0.4, -0.55, 0.1, 0.08, -0.04], device="cuda")
    ref, _ = rl_objective(model, TOKENIZER, spec, tasks, old)
    ref.backward()
    expected = model.get_output_embeddings().weight.grad.clone()
    model.zero_grad(set_to_none=True)
    with sft_attention(model):
        value, _ = rl_objective(
            model, TOKENIZER, {**spec, "logprob_backend": "packed"}, tasks, old
        )
        value.backward()
    torch.testing.assert_close(value, ref, rtol=0.02, atol=0.015)
    torch.testing.assert_close(
        model.get_output_embeddings().weight.grad, expected, rtol=0.06, atol=0.025
    )


def test_parallel_envscaler_closes_each_session_after_peer_failure():
    from threading import Lock

    from genealogy_artifacts.posttrain_rollouts import rollout

    started, closed = [], []
    lock = Lock()

    class Adapter:
        stops = [2]

        def initial(self, task, _tokenizer, _client, stack, seed):
            with lock:
                started.append((task.key, seed))
            stack.callback(closed.append, task.key)
            if task.key == "2":
                raise ValueError("native reset failed")
            return Trajectory(task, [1], [False])

        def advance(self, *args):
            raise AssertionError("generation must not start after a failed reset")

    spec = {
        "max_new_tokens": 2,
        "context": 32,
        "rollout_backend": "replicated_envscaler",
        "rollout_batch_size": 8,
        "agent_rollout_batch_size": 8,
    }
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(4)]
    with pytest.raises(ValueError, match="native reset failed"):
        rollout(
            SimpleNamespace(eval=lambda: None),
            TOKENIZER,
            tasks,
            spec,
            temperature=0.8,
            seed=13,
            group_size=3,
            episode_offset=2,
            adapter=Adapter(),
        )
    assert sorted(started) == [("0", 13), ("1", 14), ("2", 14), ("3", 14)]
    assert sorted(closed) == ["0", "1", "2", "3"]


def test_checkpoint_writer_preserves_previous_publication_on_io_error(tmp_path):
    import threading

    from genealogy_artifacts.posttrain_async_checkpoint import (
        CheckpointWrites,
        SnapshotEngine,
    )

    mesh = SimpleNamespace(all=lambda function: function())
    pointer = tmp_path / "latest"
    pointer.write_text("initial")
    fail = threading.Event()
    snapshot = SnapshotEngine(SimpleNamespace(save=torch.save))
    original = torch.arange(5.0)
    snapshot.save({"a": original, "alias": original}, tmp_path / "part.pt")
    original.add_(20)
    writes = CheckpointWrites(mesh)
    try:

        def write():
            assert fail.wait(5)
            snapshot.write()
            raise OSError("simulated storage failure")

        def publish(_, control):
            pointer.write_text("new")

        writes.submit(write, publish)
        writes.submit(lambda: None, publish)
        assert pointer.read_text() == "initial"
        fail.set()
        with pytest.raises(OSError, match="simulated storage failure"):
            writes.finish()
    finally:
        fail.set()
        writes.close()
    state = torch.load(tmp_path / "part.pt")
    assert state["a"] is state["alias"]
    torch.testing.assert_close(state["a"], torch.arange(5.0))
    assert pointer.read_text() == "initial"


def test_size_weighted_rl_targets_preserve_campaign_budget():
    from scripts.benchmark_envscaler import COHORT, cohort_targets

    targets = cohort_targets()
    assert targets["gemma-12b"] == pytest.approx(1.5 * targets["apertus-8b"])
    assert targets["gemma-31b"] == pytest.approx(31 / 8 * targets["apertus-8b"])
    projected_cost = sum(
        64 * runs * targets[model] * hourly / 3600
        for model, (_, _, runs, hourly) in COHORT.items()
    )
    assert projected_cost == pytest.approx(4000)
    assert projected_cost * 0.8 == pytest.approx(3200)
    assert sum(runs for _, _, runs, _ in COHORT.values()) == 17
    old = cohort_targets(exclude_120b=True)
    assert "gpt-oss-120b" not in old
    assert 0.8 * old["gemma-31b"] == pytest.approx(847.145388088303)
    assert targets["gpt-oss-120b"] == pytest.approx(7.5 * targets["apertus-8b"])


@pytest.mark.parametrize("generation_fails", [False, True])
def test_pipelined_tools_run_during_generation_and_drain_on_failure(generation_fails):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from genealogy_artifacts.posttrain_rollouts import pipelined_turn

    sampler = SimpleNamespace(on_response=None)
    started, release, finished = Event(), Event(), Event()
    handled = []

    def advance(pair):
        index, response = pair
        if index == 1:
            started.set()
            assert release.wait(5)
            finished.set()
        handled.append((index, response))
        return index == 1

    responses = [([9], True), ([3, 2], False)]

    def generate():
        sampler.on_response(1, responses[1])
        assert started.wait(5)
        release.set()
        if generation_fails:
            raise ValueError("decoder failed")
        return responses

    timings = {"environment_phase_seconds": 0.0}
    with ThreadPoolExecutor(2) as pool:
        if generation_fails:
            with pytest.raises(ValueError, match="decoder failed"):
                pipelined_turn(sampler, generate, [0, 1], advance, pool, timings)
            assert handled == [(1, responses[1])]
        else:
            done = pipelined_turn(sampler, generate, [0, 1], advance, pool, timings)
            assert done == [False, True]
            assert sorted(handled) == list(enumerate(responses))
            assert timings["early_tool_dispatches"] == 1
    assert sampler.on_response is None and finished.is_set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_graph_streams_exact_eos_rows_before_longer_rows(monkeypatch):
    from genealogy_artifacts import posttrain_graph_decode as decode
    from genealogy_artifacts.posttrain_rollouts import padded, trim_responses

    model = student(Apertus1p5TextConfig, device="cuda")
    prompts = [[4, 7], [3, 5], [4, 7], [3, 5]]
    checkpoints = []

    def controlled(model, tokenizer, prompts, cap, temperature, **kwargs):
        ids, _ = padded(prompts, 0, model.device, left=True)
        width = ids.size(1)

        def processor(sequence, scores):
            step = sequence.size(1) - width
            choice = torch.tensor(
                [2 if step == 3 else 7, 2 if step == 24 else 6, 8, 5], device=ids.device
            )
            return torch.full_like(scores, -torch.inf).scatter_(1, choice[:, None], 0.0)

        cfg = SimpleNamespace(pad_token_id=0, max_length=width + cap, do_sample=False)
        sequences = kwargs["custom_generate"](
            model, ids, processor, lambda seq, _: seq[:, -1].eq(2), cfg
        )
        return trim_responses(sequences[:, width:].tolist(), [2])

    monkeypatch.setattr(decode, "sample", controlled)
    expected = decode.GraphSampler([2])(model, TOKENIZER, prompts, 40, 0)
    sampler = decode.GraphSampler([2], pipeline_tools=True)
    sampler.on_response = lambda index, response: checkpoints.append((index, response))
    actual = sampler(model, TOKENIZER, prompts, 40, 0)
    assert actual == expected
    assert checkpoints == [(0, expected[0]), (1, expected[1])]
    assert expected[2][1] and expected[3][1]


def test_gathered_rollout_restores_only_zero_hooks_even_on_error(monkeypatch):
    from contextlib import nullcontext

    deepspeed = pytest.importorskip("deepspeed")
    from genealogy_artifacts.posttrain_zero3 import gathered_rollout

    model = torch.nn.Linear(2, 1)
    invoked = []
    timer = model.register_forward_pre_hook(
        lambda *_: invoked.append("timer"), with_kwargs=True
    )
    epilogue = model.register_forward_hook(lambda *_: invoked.append("epilogue"))
    root = model.register_forward_pre_hook(lambda *_: invoked.append("coordinator"))
    user = model.register_forward_pre_hook(lambda *_: invoked.append("user"))
    fetch = model.register_forward_pre_hook(lambda *_: invoked.append("fetch"))
    release = model.register_forward_hook(lambda *_: invoked.append("release"))
    offload = SimpleNamespace(
        fwd_pre_hook=root, forward_hooks=[fetch], backward_hooks=[release]
    )
    engine = SimpleNamespace(
        module=model,
        optimizer=SimpleNamespace(parameter_offload=offload),
        module_forward_pre_hook=timer,
        module_forward_post_hook=epilogue,
    )
    monkeypatch.setattr(
        deepspeed.zero, "GatheredParameters", lambda params: nullcontext()
    )
    with pytest.raises(ValueError, match="tool error"), gathered_rollout(engine):
        model(torch.zeros(1, 2))
        assert invoked == ["user"]
        raise ValueError("tool error")
    invoked.clear()
    model(torch.zeros(1, 2))
    assert invoked == ["timer", "coordinator", "user", "fetch", "epilogue", "release"]
    for handle in (timer, root, user, fetch, epilogue, release):
        handle.remove()


def test_replicated_native_worker_identity_and_sticky_episode_routing(monkeypatch):
    from genealogy_artifacts import posttrain_rollouts
    from genealogy_artifacts.posttrain_zero3 import task_on_replica
    from genealogy_artifacts.recipe import identity

    urls = ["http://127.0.0.1:18869", "http://127.0.0.1:18870"]
    info = {"image": "immutable-image", "bundle": "immutable-bundle"}
    observed = {url: info for url in urls}
    source = dict(
        kind="envscaler",
        url=urls[0],
        replica_urls=urls[1:],
        worker_sha256=identity(info),
    )
    monkeypatch.setattr(
        posttrain_rollouts,
        "request_worker",
        lambda client, agent, method: observed[agent["url"]],
    )
    assert posttrain_rollouts.environment_contracts({"rl": source}) == observed
    task = Task("task", [], agent=source)
    assert [task_on_replica(task, rank).agent["url"] for rank in range(4)] == urls * 2
    assert task.agent["url"] == urls[0]
    single = Task("single", [], agent={"url": urls[0]})
    assert task_on_replica(single, 1) is single
    observed[urls[1]] = {"image": "different"}
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        posttrain_rollouts.environment_contracts({"rl": source})


def test_sparse_native_suppression_preserves_scores_order_and_sampling_rng():
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        SuppressTokensLogitsProcessor,
        TemperatureLogitsWarper,
    )

    from genealogy_artifacts.posttrain_graph_decode import prepare_logits_processors

    native = LogitsProcessorList(
        [
            TemperatureLogitsWarper(0.8),
            SuppressTokensLogitsProcessor([-1, 2, 2, 10, 100]),
        ]
    )
    x = torch.randn(4, 64)
    ids = torch.tensor([[1], [2], [3], [4]])
    optimized = prepare_logits_processors(native, x)
    torch.testing.assert_close(optimized(ids, x), native(ids, x), rtol=0, atol=0)
    for processors in (native, optimized):
        torch.manual_seed(19)
        draws = torch.multinomial(processors(ids, x).softmax(-1), 1)
        if processors is native:
            expected = draws
        else:
            assert torch.equal(draws, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 graph replay")
@pytest.mark.parametrize("family", (Gemma4TextConfig, Gemma4UnifiedTextConfig))
@torch.no_grad()
def test_bf16_sliding_split_replay_preserves_native_gemma_logits(family):
    from genealogy_artifacts.posttrain_graph_decode import DecodeGraph

    model = student(family, "cuda").to(torch.bfloat16)
    prompts = [[3, 7, 9, 6, 5], [4, 12, 6]]
    ids, mask = padded(prompts, 0, model.device, left=True)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    past = model(
        input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=True
    ).past_key_values
    graph = DecodeGraph(model, past, 2, 32, split_sliding=True)
    graph.cache.fill(past, torch.arange(2, device=model.device), ids.size(1))
    graph.starts.copy_((ids.size(1) - mask.sum(1))[:, None])
    for i in range(6):
        next_ids = [21 + i, 12 - i]
        for prompt, token in zip(prompts, next_ids, strict=True):
            prompt.append(token)
        _, valid = padded(prompts, 0, model.device, left=True)
        tokens = torch.tensor(next_ids, device=model.device)
        # Use the native incremental rollout as the BF16 reference. A full
        # transcript forward uses different GEMM shapes even with native SDPA.
        native = model(
            input_ids=tokens[:, None],
            attention_mask=valid,
            position_ids=(valid.sum(-1) - 1)[:, None],
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = native.past_key_values
        ref = native.logits[:, -1]
        result = graph.replay(tokens, ids.size(1) + i)
        torch.testing.assert_close(result, ref, rtol=0.03, atol=0.006)


def test_pipelined_http_connections_stay_on_one_thread_and_close_after_executor(
    monkeypatch,
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from threading import Barrier, get_ident

    from genealogy_artifacts import posttrain_rollouts as rollouts

    created = []
    issued = []
    closed = []
    barrier = Barrier(2)

    class Connection:
        def __init__(self):
            self.thread = get_ident()
            created.append(self)

        def post(self, url, **kwargs):
            assert get_ident() == self.thread and self.trust_env is False
            issued.append((self, kwargs["json"]["session"]))

        def close(self):
            closed.append(self)

    monkeypatch.setattr(rollouts.requests, "Session", Connection)
    with ExitStack() as lifetime:
        clients = rollouts.WorkerConnections(lifetime)
        with ThreadPoolExecutor(2) as workers:

            def send(index):
                barrier.wait(5)
                clients.post("loopback", json={"session": index})

            for wave in ((0, 1), (2, 3)):
                list(workers.map(send, wave))
            assert not closed
    assert len(created) == 2 and set(closed) == set(created)
    assert sorted(session for _, session in issued) == list(range(4))


@pytest.mark.parametrize("shard_size", [None, 1, 2, 4])
def test_episode_shards_preserve_global_seeds_and_trajectory_order(shard_size):
    from genealogy_artifacts.posttrain_rollouts import rollout
    from genealogy_artifacts.posttrain_zero3 import episode_shards

    width = 4
    count = 12
    partitions = episode_shards(count, 3, shard_size)
    assert sorted(i for ids in partitions for i in ids) == list(range(count))
    global_rows = [None] * count

    class Adapter:
        stops = [2]

        def initial(self, task, tokenizer, client, stack, seed):
            return Trajectory(task, [seed, int(task.key)], [False, False])

        def advance(self, item, *args):
            return True

    for indices in partitions:
        tasks = [
            Task(str(i // width), [], agent={"kind": "envscaler"}) for i in indices
        ]
        rows = rollout(
            SimpleNamespace(eval=lambda: None),
            TOKENIZER,
            tasks,
            {
                "context": 128,
                "max_new_tokens": 4,
                "rollout_batch_size": 8,
                "agent_rollout_batch_size": 8,
                "rollout_backend": "replicated_envscaler",
            },
            temperature=0.8,
            seed=7,
            group_size=width,
            episode_indices=indices,
            adapter=Adapter(),
            sampler=lambda model, tokenizer, prompts, cap, temp: [([2], False)]
            * len(prompts),
        )
        for i, row in zip(indices, rows, strict=True):
            global_rows[i] = row.tokens
    assert global_rows == [[7 + i // width, i // width] for i in range(count)]


@pytest.mark.parametrize(
    "free_gib,idle_gib,released_gib,copies,flushes",
    [(64, 8, 0, 0, 0), (24, 1, 0, 2, 0), (24, 8, 8, 0, 1), (24, 8, 1, 2, 1)],
)
def test_prefix_kv_parks_only_under_device_memory_pressure(
    monkeypatch, free_gib, idle_gib, released_gib, copies, flushes
):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    observed = []
    releases = []
    tensor = SimpleNamespace(nbytes=9 * 2**29, cpu=lambda: observed.append("copy"))
    cache = PromptPrefill()
    cache.past = SimpleNamespace(
        layers=[SimpleNamespace(is_initialized=True, keys=tensor, values=tensor)]
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device: ((free_gib + released_gib * len(releases)) * 2**30, 140 * 2**30),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: idle_gib * 2**30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: releases.append(True))
    parked = cache.park(torch.device("cuda"))
    assert len(observed) == copies
    assert len(releases) == flushes
    assert parked == (9 * 2**30 if copies else 0)


def test_prefix_kv_parks_only_enough_layers_to_restore_driver_headroom(monkeypatch):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    gib = 2**30
    allocator = {"free": 49 * gib, "idle": 0}

    def move_to_cpu():
        allocator["idle"] += 3 * gib
        return SimpleNamespace(device=torch.device("cpu"), nbytes=3 * gib)

    def release():
        allocator["free"] += allocator["idle"]
        allocator["idle"] = 0

    tensor = SimpleNamespace(
        device=torch.device("cuda"), nbytes=3 * gib, cpu=move_to_cpu
    )
    layers = [
        SimpleNamespace(is_initialized=True, keys=tensor, values=tensor)
        for _ in range(3)
    ]
    history = PromptPrefill(batches=2)
    history.past = SimpleNamespace(layers=layers)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (allocator["free"], 140 * gib)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: allocator["idle"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", release)
    assert history.park(torch.device("cuda")) == 6 * gib
    assert [layer.keys.device.type for layer in layers] == ["cpu", "cuda", "cuda"]
    assert allocator["free"] >= 3 * 18 * gib
    assert history.park(torch.device("cuda")) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed CPU/CUDA prefix KV")
@torch.no_grad()
def test_gemma_prefix_kv_resumes_reordered_rows_from_mixed_devices():
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(Gemma4TextConfig).cuda()
    history = PromptPrefill(batches=2)
    first = [(3, 8, 2), (17, 23, 8, 19, 5)]
    second = [(21, 7, 4), (9, 11, 6, 22)]
    for prompts in (first, second):
        cache, _ = history(model, prompts, 0)
        layer = cache.layers[0]
        layer.keys, layer.values = layer.keys.cpu(), layer.values.cpu()
    merged = [second[1] + (14,), first[1] + (18, 24), second[0] + (13, 16)]
    actual, logits = history(model, merged, 0)
    expected, reference = PromptPrefill()(model, merged, 0)
    assert history.reused_tokens == 12
    torch.testing.assert_close(logits, reference, rtol=1e-4, atol=3e-5)
    for layer, ref in zip(actual.layers, expected.layers, strict=True):
        if layer.is_initialized:
            for row, prompt in enumerate(merged):
                width = min(len(prompt), layer.keys.size(2))
                torch.testing.assert_close(
                    layer.keys[row, :, -width:], ref.keys[row, :, -width:]
                )
                torch.testing.assert_close(
                    layer.values[row, :, -width:], ref.values[row, :, -width:]
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native Gemma CUDA rollout")
@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_independent_gemma_prefill_oom_retries_before_sampling(family, monkeypatch):
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family, "cuda").to(torch.bfloat16)
    model.generation_config.suppress_tokens = [2]
    prompts = [[3, 5, 7, 9], [4, 6, 8]]
    sampler = GraphSampler([2], prefix_batches=2)
    sampler(model, TOKENIZER, prompts, 3, 0)
    stale = sampler.history
    prompts = [p + [11, 13] for p in prompts]
    torch.manual_seed(123)
    reference = GraphSampler([2], prefill_chunk_tokens=128)(
        model, TOKENIZER, prompts, 5, 0.8
    )
    call = PromptPrefill.__call__

    def fail_stale(history, *args):
        if history is stale:
            # The request exceeds the entire physical card. The CUDA allocator
            # raises its real exception without consuming another job's VRAM.
            total = torch.cuda.get_device_properties(model.device).total_memory
            torch.empty(total + 2**20, dtype=torch.uint8, device=model.device)
            raise AssertionError("Expected the CUDA allocator to reject this request")
        return call(history, *args)

    monkeypatch.setattr(PromptPrefill, "__call__", fail_stale)
    torch.manual_seed(123)
    assert sampler(model, TOKENIZER, prompts, 5, 0.8) == reference
    assert sampler.metrics["prefill_memory_retries"] == 1
    assert sampler.history.chunk_tokens == 128
    assert sampler.history.batches == 2
    sampler.history = stale
    sampler.synchronize_draws = lambda tokens: None
    with pytest.raises(torch.OutOfMemoryError):
        sampler(model, TOKENIZER, prompts, 5, 0.8)
    assert sampler.metrics["prefill_memory_retries"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 decode attention")
def test_gpt_oss_decode_sinks_add_zero_value_mass_per_query_head():
    from genealogy_artifacts.posttrain_decode_kernel import split_decode

    torch.manual_seed(91)
    query = torch.randn((3, 8, 1, 64), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((3, 2, 321, 64), device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    mask = (
        torch.arange(321, device="cuda")[None, :]
        < torch.tensor([0, 187, 321], device="cuda")[:, None]
    )[:, None, None, :]
    sinks = torch.linspace(-8, 8, 8, device="cuda", dtype=torch.bfloat16)
    scores = (
        query.float() @ key.repeat_interleave(4, 1).float().transpose(-2, -1)
    ) * 0.125
    scores = scores.masked_fill(~mask, -torch.inf)
    extra = sinks.float()[None, :, None, None].expand(3, -1, -1, -1)
    expected = (
        torch.cat((scores, extra), -1).softmax(-1)[..., :-1]
        @ value.repeat_interleave(4, 1).float()
    ).transpose(1, 2)
    actual = split_decode(query, key, value, mask, 0.125, sinks=sinks)
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.0025)
    assert actual[0].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 MoE CUDA graph")
@torch.no_grad()
def test_gpt_oss_grouped_experts_replay_preserves_sinks_and_sliding_window():
    from genealogy_artifacts.posttrain_graph_decode import DecodeGraph
    from genealogy_artifacts.posttrain_weights import construct_sharded_model

    cfg = student(GptOssConfig).config
    cfg.num_experts_per_tok = 2
    cfg.sliding_window = 4
    cfg.layer_types = ["sliding_attention", "full_attention"]
    model = construct_sharded_model(cfg).eval().cuda()
    for layer in model.model.layers:
        layer.self_attn.sinks.copy_(
            torch.linspace(-3, 3, cfg.num_attention_heads, device="cuda")
        )
    inputs = torch.tensor([[3, 7, 9, 6, 5], [0, 0, 4, 12, 6]], device="cuda")
    valid = inputs.ne(0).long()
    past = model(
        input_ids=inputs,
        position_ids=(valid.cumsum(-1) - 1).clamp_min(0),
        attention_mask=valid,
        use_cache=True,
        logits_to_keep=1,
    ).past_key_values
    graph = DecodeGraph(model, past, 2, 32)
    graph.cache.fill(past, torch.arange(2, device="cuda"), inputs.size(1))
    graph.starts.copy_((inputs.size(1) - valid.sum(1))[:, None])
    for i in range(8):
        ids = torch.tensor([9 + i, 22 - i], device="cuda")
        valid = torch.cat((valid, torch.ones_like(valid[:, :1])), 1)
        expected = model(
            input_ids=ids[:, None],
            position_ids=(valid.sum(1) - 1)[:, None],
            attention_mask=valid,
            use_cache=True,
            past_key_values=past,
            logits_to_keep=1,
        )
        past = expected.past_key_values
        actual = graph.replay(ids, inputs.size(1) + i)
        torch.testing.assert_close(
            actual, expected.logits[:, -1], atol=0.006, rtol=0.03
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 routed projection")
@torch.no_grad()
def test_graph_experts_change_routes_on_replay_with_empty_and_multitile_groups():
    from transformers.integrations.moe import grouped_mm_experts_forward
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    from genealogy_artifacts.posttrain_decode_experts import graph_experts

    torch.manual_seed(41)
    config = GptOssConfig(hidden_size=64, intermediate_size=96, num_local_experts=5)
    experts = GptOssExperts(config).to(device="cuda", dtype=torch.bfloat16)
    for param in experts.parameters():
        param.normal_(std=0.05)
    hidden = torch.randn(37, 64, device="cuda", dtype=torch.bfloat16)
    scores, indices = torch.randn(37, 5, device="cuda", dtype=torch.bfloat16).topk(2)
    scores = scores.softmax(-1)
    graph_experts(experts, hidden, indices, scores)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = graph_experts(experts, hidden, indices, scores)
    for active in (2, 5):
        values, ids = torch.randn(37, active, device="cuda", dtype=scores.dtype).topk(2)
        indices.copy_(ids)
        scores.copy_(values.softmax(-1))
        graph.replay()
        native = grouped_mm_experts_forward(experts, hidden, indices, scores)
        torch.testing.assert_close(out, native, atol=0.002, rtol=0.025)


def test_longer_policy_scoring_packs_preserve_episode_context_and_order():
    from genealogy_artifacts.posttrain_updates import rl_minibatches

    def pair(index, length):
        task = Task(str(index), [], agent={"kind": "envscaler"})
        return Trajectory(task, [1] * length, [True] * length), 0.5

    rows = [pair(i, length) for i, length in enumerate((9, 7, 11, 14, 9))]
    spec = {
        "logprob_backend": "packed",
        "context": 16,
        "micro_batch_size": 4,
        "agent_micro_batch_size": 4,
        "score_pack_tokens": 32,
    }
    assert rl_minibatches(rows, spec) == [rows[:3], rows[3:]]
    with pytest.raises(ValueError, match="exceeds configured context"):
        rl_minibatches([pair(5, 17)], spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph to native cache")
@pytest.mark.parametrize("family", FAMILIES[:3])
@torch.no_grad()
def test_prompt_lookup_recovers_unpadded_full_and_wrapped_sliding_cache(family):
    from genealogy_artifacts.posttrain_graph_decode import DecodeGraph

    model = student(family, "cuda")
    prompts = [[4, 7, 5, 11, 8, 6, 10, 19, 5], [5, 9, 3]]
    ids, mask = padded(prompts, 0, "cuda", left=True)
    native = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        use_cache=True,
    ).past_key_values
    graph = DecodeGraph(model, native, 2, 64)
    graph.cache.fill(native, torch.arange(2, device="cuda"), ids.size(1))
    graph.starts.copy_((ids.size(1) - mask.sum(1))[:, None])
    for slot in range(ids.size(1), ids.size(1) + 9):
        tokens = torch.tensor([slot, slot + 3], device="cuda")
        graph.replay(tokens, slot)
        prompts[1].append(slot + 3)
    end = ids.size(1) + 9
    past = graph.cache.native_row(model.config, 1, 6, end)
    new = torch.tensor([[12, 15, 3, 11]], device="cuda")
    resumed = model(
        input_ids=new,
        attention_mask=torch.ones(
            1, len(prompts[1]) + 4, device="cuda", dtype=torch.long
        ),
        past_key_values=past,
        use_cache=True,
    ).logits
    sequence = torch.cat((torch.tensor([prompts[1]], device="cuda"), new), dim=1)
    ref = model(input_ids=sequence, use_cache=False).logits[:, -4:]
    torch.testing.assert_close(resumed, ref, rtol=6e-4, atol=4e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native prompt verification")
@torch.no_grad()
def test_prompt_lookup_tail_verifies_tokens_and_preserves_the_generation_cap():
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler

    model = student(Gemma4UnifiedTextConfig, "cuda").to(torch.bfloat16)
    model.generation_config.suppress_tokens = [
        i for i in range(model.config.vocab_size) if i != 7
    ]
    sampler = GraphSampler([2], lookup_tokens=8)
    out = sampler(model, TOKENIZER, [[7] * 100], 224, 0.8)
    assert out == [([7] * 224, True)]
    assert sampler.metrics["prompt_lookup_responses"] == 1
    assert sampler.metrics["prompt_lookup_tokens"] == 96


def test_gemma_tool_envelope_submits_exactly_one_native_action(monkeypatch):
    from genealogy_artifacts import posttrain_rollouts as roll

    pieces = {
        11: "<|tool_call>",
        12: "<tool_call|>",
        13: "call:check{limit:3}",
        14: "explanation",
        2: "<turn|>",
    }
    action = {"name": "check", "arguments": {"limit": 3}}
    tokenizer = SimpleNamespace(
        response_template={"type": "object"},
        convert_tokens_to_ids=lambda names: [11, 12],
        decode=lambda ids, skip_special_tokens: "".join(
            pieces[i] for i in ids if not skip_special_tokens or i not in (11, 12, 2)
        ),
        parse_response=lambda raw, prefix: {
            "tool_calls": [{"type": "function", "function": action}]
        },
    )
    parser = roll.GemmaToolAction(tokenizer)
    calls = []

    def step(client, source, method, *, session, action):
        calls.append((session, action))
        return {"done": True, "reward": 0.75}

    monkeypatch.setattr(roll, "request_worker", step)
    task = Task("native", [], agent={"max_turns": 1})
    for tokens, accepted in (
        ([11, 13, 12, 2], True),
        ([11, 13, 2], False),
        ([11, 13, 12, 11, 13, 12, 2], False),
        ([14, 11, 13, 12, 2], False),
    ):
        item = Trajectory(task, [3], [False], session="one")
        assert roll.stop_or_advance(
            item, tokenizer, None, tokens, False, 1, 64, [2], native_parser=parser
        )
        assert item.native_envelope_actions == int(accepted)
        assert item.invalid_actions == int(not accepted)
        assert item.reward == (0.75 if accepted else 0.0)
    assert calls == [("one", action)]


def test_native_tool_observation_uses_released_role_and_preserves_prefix(monkeypatch):
    from genealogy_artifacts import posttrain_rollouts as roll

    tokenizer = SimpleNamespace(
        response_template={"type": "object"},
        convert_tokens_to_ids=lambda names: [11, 12] if isinstance(names, list) else 50,
        encode=lambda text, add_special_tokens: [21, 22, 23],
        decode=lambda ids, skip_special_tokens: "".join(map(str, ids)),
    )

    def render(tok, messages, *, generate):
        assert tok is tokenizer and generate
        assert messages[-1] == {"role": "tool", "name": "check", "content": "2122"}
        assert messages[-2]["tool_calls"][0]["function"]["name"] == "check"
        return [5, 11, 19, 12, 50, 71, 72]

    monkeypatch.setattr(roll, "chat_ids", render)
    parser = roll.GemmaToolAction(tokenizer, native_feedback=True)
    assert parser.observation("check", "result", 2, 50) == [71, 72]
    assert parser.observation("check", "result", 2, 12) == [50, 71, 72]


@pytest.mark.parametrize("slice_to_shortest", [False, True])
def test_interleaved_response_slices_keep_native_actions_masks_and_turn_limits(
    slice_to_shortest,
):
    from transformers import GenerationConfig

    from genealogy_artifacts.posttrain_data import Task
    from genealogy_artifacts.posttrain_rollouts import Trajectory, rollout

    def run(quantum):
        calls, closes, waves = [], [], []
        tasks = [Task(str(i), [], agent={"max_turns": 2}) for i in range(4)]

        def initial(task, tokenizer, client, stack, seed):
            stack.callback(closes.append, task.key)
            return Trajectory(task, [20 + int(task.key)], [False])

        def advance(item, tokenizer, client, ids, truncated, turn, context, stops):
            calls.append((item.task.key, turn, tuple(ids), truncated))
            item.tokens.extend(ids)
            item.mask.extend([True] * len(ids))
            if turn == 2 or len(item.tokens) + 1 >= context:
                item.reward = float(ids[-1] == 2)
                return True
            item.tokens.append(9)
            item.mask.append(False)
            return False

        def sampler(model, tokenizer, prompts, cap, temperature):
            waves.append(tuple(row[0] for row in prompts))
            results = []
            for index, prompt in enumerate(prompts):
                task = prompt[0] - 20
                begin = 1 + max(
                    (i for i, token in enumerate(prompt) if token == 9), default=0
                )
                generated = len(prompt) - begin
                response = [7] * ([16, 2, 11, 4][task] if 9 not in prompt else 4) + [2]
                part = response[generated : generated + cap]
                result = (part, part[-1] != 2)
                if sampler.on_response and not result[1]:
                    sampler.on_response(index, result)
                results.append(result)
            return results

        sampler.pipeline_tools = True
        sampler.on_response = None
        spec = dict(
            max_new_tokens=12,
            context=18,
            rollout_backend="replicated_envscaler",
            rollout_batch_size=2,
            agent_rollout_batch_size=2,
            rollout_session_batch_size=4,
        )
        if quantum:
            spec["rollout_response_quantum"] = quantum
            spec["rollout_slice_to_shortest"] = slice_to_shortest
        result = rollout(
            SimpleNamespace(eval=lambda: None, generation_config=GenerationConfig()),
            None,
            tasks,
            spec,
            temperature=0.8,
            seed=13,
            adapter=SimpleNamespace(initial=initial, advance=advance, stops=[2]),
            sampler=sampler,
        )
        return (
            [(r.tokens, r.mask, r.reward) for r in result],
            sorted(calls),
            sorted(closes),
            waves,
        )

    expected = run(None)
    sliced = run(4)
    assert expected[:3] == sliced[:3]
    assert len(sliced[1]) == 8 and sliced[2] == ["0", "1", "2", "3"]
    assert any(capped and len(action) == 12 for _, _, action, capped in sliced[1])
    assert any(capped and len(action) < 12 for _, _, action, capped in sliced[1])
    assert sliced[3] != expected[3]


def test_shortest_slice_batches_a_terminal_row_with_longer_native_responses():
    from concurrent.futures import ThreadPoolExecutor

    from genealogy_artifacts.posttrain_rollouts import interleave_responses

    items = [
        Trajectory(Task(str(i), []), [i + 1] * n, [False] * n)
        for i, n in enumerate((15, 10, 8))
    ]
    waves, actions = [], {}

    def generate(prompts, cap):
        waves.append(([p[0] for p in prompts], cap))
        assert all(len(p) + cap <= 16 for p in prompts)
        return [([7] * cap, True) for _ in prompts]

    def advance(item, tokens, capped, turn):
        assert capped and turn == 1 and item.task.key not in actions
        actions[item.task.key] = list(tokens)
        return True

    with ThreadPoolExecutor(3) as pool:
        interleave_responses(
            items,
            SimpleNamespace(),
            generate,
            advance,
            pool,
            None,
            quantum=4,
            width=3,
            context=16,
            max_tokens=4,
            slice_to_shortest=True,
        )
    assert waves == [([1, 2, 3], 1), ([2, 3], 3)]
    assert actions == {"0": [7], "1": [7] * 4, "2": [7] * 4}


@pytest.mark.parametrize("fail", [False, True])
def test_sliced_decode_overlaps_the_next_wave_with_a_blocked_native_reply(fail):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from genealogy_artifacts.posttrain_rollouts import interleave_responses

    sampler = SimpleNamespace(on_response=None)
    waiting, release, finished = Event(), Event(), Event()
    items = [Trajectory(None, [n], [False]) for n in (1, 2)]
    calls = []

    def advance(item, tokens, capped, turn):
        assert not capped and tokens == [3] and turn == 1
        calls.append(item.tokens[0])
        if item is items[0]:
            waiting.set()
            assert release.wait(5)
            finished.set()
        return True

    def generate(prompts, cap):
        response = ([3], False)
        if prompts == [[2]]:
            assert waiting.wait(5)
            release.set()
            if fail:
                raise ValueError("second decode failed")
        sampler.on_response(0, response)
        return [response]

    with ThreadPoolExecutor(2) as pool:
        args = (items, sampler, generate, advance, pool, None)
        options = dict(quantum=3, width=1, context=16, max_tokens=8)
        if fail:
            with pytest.raises(ValueError, match="second decode failed"):
                interleave_responses(*args, **options)
        else:
            interleave_responses(*args, **options)
    assert finished.is_set() and sampler.on_response is None
    assert sorted(calls) == ([1] if fail else [1, 2])


def test_response_slicing_rejects_length_dependent_generation():
    from transformers import GenerationConfig

    from genealogy_artifacts.posttrain_rollouts import check_response_quantum

    config = GenerationConfig(eos_token_id=[2, 4], suppress_tokens=[7])
    check_response_quantum(SimpleNamespace(generation_config=config))
    config.forced_eos_token_id = 2
    with pytest.raises(ValueError, match="forced_eos_token_id"):
        check_response_quantum(SimpleNamespace(generation_config=config))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Gemma graph response slicing"
)
@torch.no_grad()
def test_gemma_sliced_graph_verifies_policy_continuations_after_other_tool_turns():
    from concurrent.futures import ThreadPoolExecutor

    from genealogy_artifacts.posttrain_graph_decode import GraphSampler
    from genealogy_artifacts.posttrain_rollouts import Trajectory, interleave_responses

    model = student(Gemma4UnifiedTextConfig, "cuda").to(torch.bfloat16)
    model.generation_config.suppress_tokens = [
        i for i in range(model.config.vocab_size) if i != 7
    ]
    sampler = GraphSampler([2], pipeline_tools=True)
    items = [Trajectory(None, [4] * n, [False] * n) for n in (5, 10, 15)]
    submitted = []

    def advance(item, ids, capped, turn):
        assert capped and turn == 1
        submitted.append((len(item.tokens), ids))
        return True

    with ThreadPoolExecutor(2) as pool:
        interleave_responses(
            items,
            sampler,
            lambda prompts, cap: sampler(model, TOKENIZER, prompts, cap, 0.8),
            advance,
            pool,
            None,
            quantum=4,
            width=2,
            context=21,
            max_tokens=12,
        )
    assert sorted(submitted) == [(5, [7] * 12), (10, [7] * 11), (15, [7] * 6)]


@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_batched_verification_matches_native_greedy_after_rejected_drafts(family):
    from transformers.generation.logits_process import LogitsProcessorList

    from genealogy_artifacts.posttrain_lookup import verify_tail

    model = student(family)
    ids = torch.tensor([[4, 7, 19, 21] * 9])
    # Keep the recent range in a sliding layer, then reject candidates sampled
    # from other places in the transcript. Compare each subsequent live token.
    seen = ids
    for _ in range(14):
        token = (
            model(input_ids=seen, use_cache=False)
            .logits[:, -1]
            .argmax(-1, keepdim=True)
        )
        seen = torch.cat((seen, token), dim=1)
    cache = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
    tail, stats = verify_tail(
        model, ids, cache, 14, 8, LogitsProcessorList(), [], sample=False
    )
    assert tail.tolist() == seen[:, ids.size(1) :].tolist()
    assert stats["prompt_lookup_forwards"] > 0
    assert stats["prompt_lookup_proposed"] > stats["prompt_lookup_accepted"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemma verified graph tail")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("rows", [1, 3])
@torch.no_grad()
def test_batched_prompt_lookup_accepts_only_sampled_tokens_and_obeys_cap(family, rows):
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler
    from genealogy_artifacts.posttrain_weights import construct_sharded_model

    model = construct_sharded_model(student(family).config).eval().cuda()
    model.generation_config.suppress_tokens = [
        i for i in range(model.config.vocab_size) if i != 7
    ]
    sampler = GraphSampler(
        [2],
        lookup_tokens=32,
        lookup_backend="batched",
        lookup_rows=rows,
    )
    with torch.device("cuda"):
        generated = sampler(
            model, TOKENIZER, [[7] * (140 + i) for i in range(rows)], 225, 0.8
        )
    assert generated == [([7] * 225, True)] * rows
    assert sampler.metrics["prompt_lookup_tokens"] == 97 * rows
    assert sampler.metrics["prompt_lookup_multirow_waves"] == int(rows > 1)
    assert (
        sampler.metrics["prompt_lookup_proposed"]
        == sampler.metrics["prompt_lookup_accepted"]
    )
    assert sampler.metrics["prompt_lookup_forwards"] == 3 * rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph response slices")
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_resumed_repeated_slices_verify_from_the_first_new_token(family):
    from concurrent.futures import ThreadPoolExecutor

    from genealogy_artifacts.posttrain_graph_decode import GraphSampler
    from genealogy_artifacts.posttrain_rollouts import interleave_responses
    from genealogy_artifacts.posttrain_weights import construct_sharded_model

    model = construct_sharded_model(student(family).config).eval().cuda()
    model.generation_config.suppress_tokens = [i for i in range(64) if i != 7]
    sampler = GraphSampler(
        [2], lookup_tokens=32, lookup_backend="batched", lookup_rows=2
    )
    items = [Trajectory(None, [4, 5], [False, False]) for _ in range(2)]
    submitted = []

    def advance(item, ids, capped, turn):
        assert capped and turn == 1
        submitted.append(ids)
        return True

    with ThreadPoolExecutor(2) as pool:
        interleave_responses(
            items,
            sampler,
            lambda p, c: sampler(model, TOKENIZER, p, c, 0.8),
            advance,
            pool,
            None,
            quantum=144,
            width=2,
            context=1024,
            max_tokens=225,
        )
    assert submitted == [[7] * 225] * 2
    assert sampler.metrics["prompt_lookup_resumed_rows"] == 2
    assert sampler.metrics["prompt_lookup_tokens"] == 80 * 2
    assert not sampler.resuming_lookup


def test_verified_tail_respects_compacted_rows_and_requires_every_live_match():
    from genealogy_artifacts.posttrain_graph_decode import repeated_live_prefixes

    sequences = torch.arange(6 * 160).reshape(6, 160)
    sequences[4, 5:] = 8
    sequences[1, 9:] = 16
    graph = SimpleNamespace(starts=torch.tensor([[5], [0], [9], [5]]))
    live = torch.tensor([4, 2, 1])
    active = torch.tensor([False, True, False, False, True, False])
    allowed = repeated_live_prefixes(graph, sequences, live, active, 159)
    assert [(c, r, s) for c, r, s, _ in allowed] == [(0, 4, 5), (2, 1, 9)]
    active[2] = True
    assert repeated_live_prefixes(graph, sequences, live, active, 159) == []


@torch.no_grad()
def test_batched_prompt_verification_stops_on_an_undrafted_eos():
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        SuppressTokensLogitsProcessor,
    )

    from genealogy_artifacts.posttrain_graph_decode import SparseSuppression
    from genealogy_artifacts.posttrain_lookup import verify_tail

    model = student(Gemma4TextConfig)
    ids = torch.tensor([[7] * 32])
    past = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
    suppress = SuppressTokensLogitsProcessor(
        [i for i in range(model.config.vocab_size) if i != 2], device=model.device
    )
    proc = LogitsProcessorList(
        [SparseSuppression(suppress, model.config.vocab_size, model.device)]
    )
    out, stats = verify_tail(model, ids, past, 19, 8, proc, [2], sample=True)
    assert out.tolist() == [[2]]
    assert stats == {
        "prompt_lookup_forwards": 1,
        "prompt_lookup_proposed": 8,
        "prompt_lookup_accepted": 0,
    }


@pytest.mark.parametrize("family", FAMILIES[:-1])
@torch.no_grad()
def test_interleaved_prefix_cache_combines_parents_from_two_waves(family):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    history = PromptPrefill(batches=2)
    a = [(3, 8, 2), (17, 23, 8, 19, 5, 13, 11)]
    b = [(12, 11, 15, 18), (4, 18, 25, 37, 12)]
    history(model, a, 0)
    history(model, b, 0)
    assert history.reused_tokens == 0
    merged = [a[0] + (21, 7, 4, 6), b[1] + (33,), a[1] + (10, 25), b[1] + (12, 13)]
    result, logits = history(model, merged, 0)
    assert history.reused_tokens == 3 + 5 + 7 + 5
    fresh, reference = PromptPrefill()(model, merged, 0)
    torch.testing.assert_close(logits, reference, atol=3e-5, rtol=1e-4)
    for layer, ref in zip(result.layers, fresh.layers, strict=True):
        if not layer.is_initialized:
            continue
        for row, prompt in enumerate(merged):
            n = min(len(prompt), layer.keys.size(2))
            for x, y in ((layer.keys, ref.keys), (layer.values, ref.values)):
                torch.testing.assert_close(
                    x[row, :, -n:], y[row, :, -n:], atol=3e-5, rtol=1e-4
                )
    # The oldest wave has been evicted. Its unmatched prefix gets a fresh prefill.
    _, logits = history(model, [a[0] + (29,)], 0)
    _, reference = PromptPrefill()(model, [a[0] + (29,)], 0)
    assert history.reused_tokens == 0
    torch.testing.assert_close(logits, reference)


@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_gemma_suffix_projects_one_terminal_hidden_state_per_row(family):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    parent = (4, 7, 9)
    prompts = [parent + (19,) * n for n in (517, 3, 513, 12)]
    history = PromptPrefill()
    history(model, [parent], 0)
    projected = []
    handle = model.lm_head.register_forward_pre_hook(
        lambda _, inputs: projected.append(tuple(inputs[0].shape))
    )
    try:
        _, logits = history(model, prompts, 0)
    finally:
        handle.remove()
    assert projected == [(len(prompts), model.config.hidden_size)]
    for row, prompt in enumerate(prompts):
        reference = model(input_ids=torch.tensor([prompt]), logits_to_keep=1).logits
        torch.testing.assert_close(logits[row], reference[0, -1], atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_prefill_reuses_a_cached_row_next_to_a_fresh_episode(family):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    history = PromptPrefill(batches=2)
    parent = tuple(range(3, 18))
    history(model, [parent, (33, 31, 29)], 0)
    prompts = [(4, 3, 2), parent + (8, 9), parent + (11,)]
    actual, logits = history(model, prompts, 0)
    expected, reference = PromptPrefill()(model, prompts, 0)
    assert history.reused_tokens == 2 * len(parent)
    torch.testing.assert_close(logits, reference, atol=3e-5, rtol=1e-4)
    for row, prompt in enumerate(prompts):
        for cached, fresh in zip(actual.layers, expected.layers, strict=True):
            if cached.is_initialized:
                n = min(len(prompt), cached.keys.size(2))
                for field in ("keys", "values"):
                    torch.testing.assert_close(
                        getattr(cached, field)[row, :, -n:],
                        getattr(fresh, field)[row, :, -n:],
                        atol=3e-5,
                        rtol=1e-4,
                    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph reuse across waves"
)
@pytest.mark.parametrize("family", [Gemma4UnifiedTextConfig, Gemma4TextConfig])
@torch.no_grad()
def test_decode_reuses_shared_graph_storage_across_changing_wave_widths(
    family, monkeypatch
):
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler

    model = student(family, "cuda").to(torch.bfloat16)
    model.generation_config.suppress_tokens = [2]
    sampler = GraphSampler([2])
    base = [[7, 6, 12, 4], [8, 5], [9, 12, 11], [10, 4, 9, 8, 5]]
    for count, offset in [(4, 1), (2, 4), (4, 9), (2, 11)]:
        prompts = [[t + offset for t in seq] for seq in base[:count]]
        assert sampler(model, TOKENIZER, prompts, 9, 0) == GraphSampler([2])(
            model, TOKENIZER, prompts, 9, 0
        )
    assert sampler.metrics["decode_graph_captures"] == 2
    assert sampler.shape == (4, 1024)
    for primary, smaller in zip(
        sampler.graph.cache.layers, sampler.smaller[2].cache.layers, strict=True
    ):
        if primary:
            assert all(a.data_ptr() == b.data_ptr() for a, b in zip(primary, smaller))
    reference = GraphSampler([2])(model, TOKENIZER, base[:2], 9, 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 1))
    assert sampler(model, TOKENIZER, base[:2], 9, 0) == reference
    assert sampler.shape == (2, 1024) and not sampler.smaller


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Gemma rollout")
@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_terminal_singleton_keeps_concurrent_gemma_prefixes(family):
    from genealogy_artifacts.posttrain_graph_decode import GraphSampler

    model = student(family, "cuda").to(torch.bfloat16)
    model.generation_config.suppress_tokens = [2]
    original, candidate = GraphSampler([2]), GraphSampler([2], rollout_context=32)
    parents = [[4, 15, 8, 6, 5], [9, 7, 10]]
    for prompts, cap in [(parents, 3), ([parents[0] + [8] * 25], 2), ([[7] * 29], 3)]:
        assert candidate(model, TOKENIZER, prompts, cap, 0) == original(
            model, TOKENIZER, prompts, cap, 0
        )
    assert candidate.metrics["terminal_singleton_cache_bypasses"] == 2
    assert candidate.history.prompts == list(map(tuple, parents))
    before = candidate.metrics["prefix_tokens_reused"]
    resumed = [parents[1] + [12, 8, 4], parents[0] + [5]]
    assert candidate(model, TOKENIZER, resumed, 3, 0) == original(
        model, TOKENIZER, resumed, 3, 0
    )
    assert candidate.metrics["prefix_tokens_reused"] - before == sum(map(len, parents))
    candidate(model, TOKENIZER, [[4, 5, 6]], 2, 0)
    assert candidate.history.prompts == [(4, 5, 6)]


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_split_prefill_preserves_row_order_kv_and_following_turn(family):
    from genealogy_artifacts.posttrain_prefill import PromptPrefill

    model = student(family)
    history = PromptPrefill(batches=2, bucket_prefill=True)
    parent = (7, 9) * 8
    history(model, [parent], 0)
    prompts = [
        parent + (14,),
        (6,) * 173,
        parent + (12, 9),
        parent + (7, 9, 8),
        parent + (5,),
        parent + (16, 19),
    ]
    for turn in range(2):
        cache, actual = history(model, prompts, 0)
        ids, mask = padded(prompts, 0, model.device, left=True)
        ref = model(
            input_ids=ids,
            position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
            attention_mask=mask,
            use_cache=True,
            logits_to_keep=1,
        )
        torch.testing.assert_close(actual, ref.logits[:, -1], atol=4e-5, rtol=2e-4)
        for got, expected in zip(cache.layers, ref.past_key_values.layers, strict=True):
            if got.is_initialized:
                for row, prompt in enumerate(prompts):
                    keep = min(len(prompt), got.keys.size(2))
                    for field in ("keys", "values"):
                        torch.testing.assert_close(
                            getattr(got, field)[row, :, -keep:],
                            getattr(expected, field)[row, :, -keep:],
                            atol=4e-5,
                            rtol=2e-4,
                        )
        if turn == 0:
            assert history.split_wave and history.padded_tokens == 173 + 5 * 3
            assert history.reused_tokens == 5 * len(parent)
        else:
            assert not history.split_wave and history.padded_tokens == len(prompts)
        prompts = [p + (i + 3,) for i, p in enumerate(prompts)]


def test_live_receipts_require_consecutive_published_updates(tmp_path):
    from scripts.benchmark_envscaler import observed_steps, write_receipt

    write_receipt(tmp_path / "step-001.json", {"step": 1})
    (tmp_path / "step-002.pending").write_text("{")
    assert observed_steps(tmp_path, 3) == 1
    write_receipt(tmp_path / "step-003.json", {"step": 3})
    with pytest.raises(ValueError, match="contiguous"):
        observed_steps(tmp_path, 3)
    write_receipt(tmp_path / "step-002.json", {"step": 2})
    assert observed_steps(tmp_path, 3) == 3
    write_receipt(tmp_path / "qualification-stopped.json", {"step": 2})
    with pytest.raises(ValueError, match="early-stop"):
        observed_steps(tmp_path, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 expert partitions")
@pytest.mark.parametrize("world", [2, 4])
@torch.no_grad()
def test_expert_shards_restore_every_route_and_live_parameter(world):
    from transformers.integrations.moe import grouped_mm_experts_forward

    from genealogy_artifacts.posttrain_decode_experts import routed_outputs
    from genealogy_artifacts.posttrain_expert_rollout import (
        expert_partitions,
        expert_views,
        prefill_routes,
    )
    from genealogy_artifacts.posttrain_weights import construct_sharded_model

    config = student(GptOssConfig).config
    config.num_local_experts = 8
    config.num_experts_per_tok = 4
    model = construct_sharded_model(config).cuda()
    experts = model.model.layers[0].mlp.experts
    for param in experts.parameters():
        param.normal_(std=0.06)
    hidden = torch.randn(37, 64, device="cuda", dtype=torch.bfloat16)
    scores, ids = torch.randn(37, 8, device="cuda", dtype=torch.bfloat16).topk(4)
    # Exercise first and last expert, noncontiguous owners and repeated routes.
    ids[:19] = torch.tensor([0, 7, 2, 1], device="cuda")
    scores = scores.softmax(-1)
    full = routed_outputs(experts, hidden, ids, scores)
    native = grouped_mm_experts_forward(experts, hidden, ids, scores)
    parts = []
    for rank in range(world):
        for layer in model.model.layers:
            for param in layer.mlp.experts.parameters():
                param.ds_numel = param.numel()
                param.ds_shape = param.shape
                param.ds_tensor = param.chunk(world)[rank].contiguous().view(-1)
        modules, shared, first = expert_partitions(model, rank, world)
        assert {id(p) for p in shared} == {
            id(p) for name, p in model.named_parameters() if ".mlp.experts." not in name
        }
        originals = [
            (p, p.data_ptr(), p.shape) for _, views in modules for p, _ in views
        ]
        with pytest.raises(RuntimeError, match="restore on exit"):
            with expert_views(modules, first):
                actual = routed_outputs(experts, hidden, ids, scores, first)
                owned = (ids >= first) & (
                    ids < first + config.num_local_experts // world
                )
                torch.testing.assert_close(actual[owned], full[owned], rtol=0, atol=0)
                assert torch.count_nonzero(actual[~owned]) == 0
                prefill = prefill_routes(experts, hidden, ids, scores, first)
                torch.testing.assert_close(prefill, actual, atol=0.002, rtol=0.025)
                assert torch.count_nonzero(prefill[~owned]) == 0
                empty = prefill_routes(
                    experts, hidden, torch.full_like(ids, 9), scores, first
                )
                assert torch.count_nonzero(empty) == 0
                parts.append(actual)
                raise RuntimeError("restore on exit")
        assert "forward" not in vars(experts)
        assert all(
            p.data_ptr() == ptr and p.shape == shape for p, ptr, shape in originals
        )
    restored = torch.stack(parts).sum(0)
    torch.testing.assert_close(restored, full, atol=0, rtol=0)
    torch.testing.assert_close(restored.sum(1), native, atol=0.002, rtol=0.025)


def test_long_padded_append_retains_exact_final_sliding_windows():
    from genealogy_artifacts.posttrain_prefill import AppendCache

    cache = AppendCache(
        Gemma4TextConfig(
            num_hidden_layers=2,
            sliding_window=7,
            layer_types=["sliding_attention", "full_attention"],
        )
    )
    prefix, lengths = 9, [19, 1, 8]
    complete = torch.arange(3 * 2 * 25 * 4).reshape(3, 2, 25, 4)
    seed = complete[:, :, :6]
    cache.sliding[0] = ([seed], [-seed])
    cache.retain_final_windows(prefix, lengths, prefix + max(lengths))
    assert 0 not in cache.sliding
    windows = cache.final_windows[0]
    for start in range(6, 25, 4):
        part = complete[:, :, start : start + 4]
        cache.store_chunk(windows, part, -part, prefix - 6 + start)
    k, v, offset = windows
    assert offset == prefix - 6 and k.size(2) == v.size(2) == 6
    for i, length in enumerate(lengths):
        expected = complete[i, :, length : length + 6]
        torch.testing.assert_close(k[i], expected, rtol=0, atol=0)
        torch.testing.assert_close(v[i], -expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Gemma suffix prefill")
@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_gemma_long_suffix_windows_match_previous_batched_kv(family, monkeypatch):
    from genealogy_artifacts.posttrain_prefill import AppendCache, PromptPrefill

    model = student(family, "cuda").to(torch.bfloat16)
    base = [tuple(3 + i % 51 for i in range(n)) for n in (55, 96, 71)]
    prompts = [
        row + tuple(4 + i % 48 for i in range(n))
        for row, n in zip(base, (591, 3, 132), strict=True)
    ]

    def prefill():
        history = PromptPrefill()
        history(model, base, 0)
        return history(model, prompts, 0)

    actual, actual_logits = prefill()
    with monkeypatch.context() as patch:
        patch.setattr(AppendCache, "retain_final_windows", lambda *args: None)
        reference, reference_logits = prefill()
    torch.testing.assert_close(actual_logits, reference_logits, rtol=0, atol=0)
    for layer, expected in zip(actual.layers, reference.layers, strict=True):
        torch.testing.assert_close(layer.keys, expected.keys, rtol=0, atol=0)
        torch.testing.assert_close(layer.values, expected.values, rtol=0, atol=0)
        assert layer.get_seq_length() == expected.get_seq_length()
    assert not actual.final_windows and not actual.window_slices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Gemma GeGLU kernel")
@torch.no_grad()
def test_gemma_fused_geglu_keeps_native_intermediate_bf16_rounding():
    from genealogy_artifacts.posttrain_decode_kernel import bf16_geglu, bf16_gelu_table

    device = torch.device("cuda")
    bits = torch.arange(65536, device=device, dtype=torch.int32)
    gate = bits.to(torch.int16).view(torch.bfloat16)
    multiplier = (bits % 41 - 20).to(torch.bfloat16) / 7
    expected = torch.nn.functional.gelu(gate, approximate="tanh") * multiplier
    actual = bf16_geglu(gate, multiplier, bf16_gelu_table(device))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 fused Gemma rollout")
@pytest.mark.parametrize("width", [256, 512, 5376])
def test_fused_gemma_norm_matches_pinned_reduction_and_scale(width):
    from genealogy_artifacts.posttrain_decode_kernel import bf16_gemma_rms

    generator = torch.Generator(device="cuda").manual_seed(width)
    values = torch.randn(4, 3, width, generator=generator, device="cuda").bfloat16()
    learned = torch.randn(width, generator=generator, device="cuda").bfloat16()
    for inputs in (values, values.transpose(0, 1)):
        state = inputs.float()
        normalized = state * torch.pow(
            state.square().mean(-1, keepdim=True) + 1e-6, -0.5
        )
        for weight in (None, learned):
            expected = normalized if weight is None else normalized * weight.float()
            actual = bf16_gemma_rms(inputs, weight, 1e-6)
            torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 fused Gemma rollout")
@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
@torch.no_grad()
def test_gemma_fused_rollout_preserves_model_and_restores_training_forwards(family):
    from genealogy_artifacts.posttrain_graph_decode import gemma_rollout_pointwise

    model = student(family, "cuda").bfloat16()
    modules = list(model.base_model.modules())
    forwards = [m.forward for m in modules]
    params = [p.data_ptr() for p in model.parameters()]
    ids = torch.tensor([[9, 16, 5, 7, 11], [4, 5, 21, 16, 11]], device=model.device)
    expected = model(ids, use_cache=True)
    with gemma_rollout_pointwise(model):
        actual = model(ids, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
        for layer, ref in zip(
            actual.past_key_values.layers, expected.past_key_values.layers, strict=True
        ):
            for field in ("keys", "values"):
                torch.testing.assert_close(
                    getattr(layer, field), getattr(ref, field), atol=0, rtol=0
                )
    assert [m.forward for m in modules] == forwards
    assert [p.data_ptr() for p in model.parameters()] == params
    torch.testing.assert_close(model(ids).logits, expected.logits, rtol=0, atol=0)


@pytest.mark.parametrize("reset_fails", [False, True])
def test_refill_reuses_one_slot_while_another_native_episode_waits(reset_fails):
    from threading import Event, Lock

    from transformers import GenerationConfig

    from genealogy_artifacts.posttrain_rollouts import rollout

    admitted = Event()
    lock = Lock()
    live = set()
    opened, closed = {}, []
    tasks = [Task(str(i), [], agent={"kind": "envscaler"}) for i in range(4)]

    def close(key):
        with lock:
            live.remove(key)
            closed.append(key)

    def initial(task, _tokenizer, _client, stack, seed):
        with lock:
            assert task.key not in opened and len(live) < 2
            opened[task.key] = seed
            live.add(task.key)
        stack.callback(close, task.key)
        if task.key == "2":
            assert "1" in closed
            admitted.set()
            if reset_fails:
                raise ValueError("replacement reset failed")
        return Trajectory(task, [20 + int(task.key)], [False])

    def advance(item, _tokenizer, _client, tokens, capped, turn, *_):
        if item.task.key == "0":
            assert admitted.wait(5)
        assert turn == 1 and not capped
        item.tokens.extend(tokens)
        item.mask.extend([True] * len(tokens))
        item.reward = int(item.task.key) % 2
        return True

    def sample(_model, _tokenizer, prompts, _cap, _temp):
        return [([2], False) for _ in prompts]

    sample.pipeline_tools = True
    spec = dict(
        context=32,
        max_new_tokens=8,
        rollout_backend="replicated_envscaler",
        rollout_batch_size=2,
        agent_rollout_batch_size=2,
        rollout_session_batch_size=2,
        rollout_response_quantum=4,
        rollout_refill_sessions=True,
    )
    kwargs = dict(
        temperature=0.8,
        seed=13,
        group_size=2,
        episode_indices=[6, 3, 2, 7],
        sampler=sample,
        adapter=SimpleNamespace(initial=initial, advance=advance, stops=[2]),
    )
    model = SimpleNamespace(eval=lambda: None, generation_config=GenerationConfig())
    if reset_fails:
        with pytest.raises(ValueError, match="replacement reset failed"):
            rollout(model, None, tasks, spec, **kwargs)
    else:
        result = rollout(model, None, tasks, spec, **kwargs)
        assert [(r.tokens, r.mask, r.reward) for r in result] == [
            ([20 + i, 2], [False, True], i % 2) for i in range(4)
        ]
        assert opened == {"0": 16, "1": 14, "2": 14, "3": 16}
    assert not live and sorted(opened) == sorted(closed)


@pytest.mark.parametrize(
    ("tokens", "reason", "stop_reason", "expected"),
    [
        ([9, 2], "stop", 2, ([9, 2], False, 1)),
        ([9], "stop", 2, ([9, 2], False, 1)),
        ([9, 8], "length", None, ([9, 8], True, 1)),
        ([9], "stop", None, None),
        ([9], "length", None, None),
        ([2, 9], "length", None, None),
    ],
)
def test_colocated_rollout_preserves_native_eos_and_action_mask(
    monkeypatch, tokens, reason, stop_reason, expected
):
    from genealogy_artifacts import posttrain_vllm_rollout as backend

    def serve(client, url, path, *, json):
        assert json["prompt"] == [7, 11] and not json["add_special_tokens"]
        assert (
            json["temperature"] == 0.8 and json["top_k"] == -1 and json["top_p"] == 1.0
        )
        assert json["max_tokens"] == 2 and json["stop_token_ids"] == [2, 50]
        return {
            "choices": [
                {
                    "prompt_token_ids": [7, 11],
                    "token_ids": tokens,
                    "finish_reason": reason,
                    "stop_reason": stop_reason,
                }
            ],
            "usage": {"prompt_tokens_details": {"cached_tokens": 1}},
        }

    monkeypatch.setattr(backend, "request", serve)
    args = (None, "", [7, 11], 2, [2, 50], 0.8, 123)
    if expected is None:
        with pytest.raises(ValueError):
            backend.complete(*args)
    else:
        assert backend.complete(*args) == expected


@pytest.mark.parametrize("fails", [False, True])
def test_continuously_scheduled_native_episodes_own_sessions_and_keep_group_order(
    monkeypatch, fails
):
    from collections import Counter
    from threading import Lock

    from genealogy_artifacts import posttrain_vllm_rollout as backend

    calls, lock = [], Lock()
    agent = {
        "max_turns": 2,
        "url": "http://127.0.0.1:1",
        "replica_urls": ["http://127.0.0.1:2"],
    }
    batch = [(i, Task(str(i), [], None, agent=agent)) for i in (11, 15)]
    controller = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    monkeypatch.setattr(backend, "eos_ids", lambda model, tok: [2])
    monkeypatch.setattr(backend, "GemmaToolAction", lambda *args, **kwargs: None)

    def record(event, key, reset_seed, url):
        with lock:
            calls.append((event, key, reset_seed, url))

    def initial(task, tok, native, stack, reset_seed):
        record("reset", task.key, reset_seed, task.agent["url"])
        stack.callback(record, "close", task.key, reset_seed, task.agent["url"])
        return SimpleNamespace(task=task, tokens=[int(task.key)], reward=0.0)

    def draw(client, url, tokens, cap, stops, temperature, seed):
        if fails and tokens[0] == 15:
            raise RuntimeError("failed native inference")
        return [7, 2], False, 1

    def advance(
        item, tok, native, tokens, capped, turn, context, stops, *, native_parser
    ):
        item.tokens.extend(tokens)
        if turn == 2:
            item.reward = 0.5
            return True
        return False

    monkeypatch.setattr(backend, "initial_trajectory", initial)
    monkeypatch.setattr(backend, "complete", draw)
    monkeypatch.setattr(backend, "stop_or_advance", advance)
    spec = dict(
        samples_per_prompt=2,
        agent_rollout_batch_size=3,
        rollout_batch_size=3,
        max_new_tokens=16,
        context=32,
        temperature=0.8,
    )
    if fails:
        with pytest.raises(RuntimeError, match="failed native inference"):
            backend.concurrent_episodes(
                controller, batch, spec, 71, "http://127.0.0.1:80"
            )
    else:
        trajectories = backend.concurrent_episodes(
            controller, batch, spec, 71, "http://127.0.0.1:80"
        )
        assert [t.task.key for t in trajectories] == ["11", "11", "15", "15"]
        assert all(t.reward == 0.5 for t in trajectories)
        assert controller.replica_metrics[0]["prefill_tokens_computed"] == 8
        phase = controller.replica_metrics[0]
        assert 0 < phase["decode_wall_seconds"] <= phase["local_rollout_seconds"]
        assert phase["environment_phase_seconds"] == 0
        assert phase["overlapping_decode_environment_seconds"] == 0
    if not fails:
        calls.clear()
        full_draws = []

        def capture_draw(client, url, tokens, cap, stops, temperature, seed):
            full_draws.append((tokens[0], seed))
            return [7, 2], False, 1

        monkeypatch.setattr(backend, "complete", capture_draw)
        backend.concurrent_episodes(controller, batch, spec, 71, "loopback")
        expected = sorted(full_draws)
        full_draws.clear()
        calls.clear()
        for group_index, pair in enumerate(batch):
            backend.concurrent_episodes(
                controller, [pair], spec, 71, "loopback", first_group=group_index
            )
        assert sorted(full_draws) == expected
        full_draws.clear()
        calls.clear()
        for assigned in ([0, 2], [1, 3], []):
            items = backend.concurrent_episodes(
                controller, batch, spec, 71, "loopback", episode_indices=assigned
            )
            assert [t.task.key for t in items] == [
                batch[i // 2][1].key for i in assigned
            ]
            assert all(t.reward == 0.5 for t in items)
        assert sorted(full_draws) == expected
    opened = Counter((k, s, url) for event, k, s, url in calls if event == "reset")
    closed = Counter((k, s, url) for event, k, s, url in calls if event == "close")
    assert opened == closed
    assert all(
        (s, url)
        == ((71, agent["url"]) if k == "11" else (72, agent["replica_urls"][0]))
        for k, s, url in opened
    )


@pytest.mark.parametrize("family", [Gemma4TextConfig, Gemma4UnifiedTextConfig])
def test_live_reference_uses_one_forward_for_unequal_prefixes(family):
    from scripts.qualify_gemma_served_policy import batched_reference, reference

    model = student(family).train()
    prompts = [[4, 9], [3, 8, 10, 7, 11, 5], [19]]
    expected = reference(model, prompts)
    calls = []
    with model.register_forward_hook(lambda *_: calls.append(1)):
        actual = batched_reference(model, prompts)
    assert calls == [1] and model.training
    for (before_ids, before), (after_ids, after) in zip(expected, actual, strict=True):
        assert before_ids == after_ids
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-5)


def test_served_policy_check_rejects_stale_scores_with_identical_argmax(monkeypatch):
    from scripts.qualify_gemma_served_policy import compare, rollout

    logits = torch.arange(12, dtype=torch.float32)
    expected = logits.log_softmax(0)
    served = expected

    def reply(client, url, path, *, json):
        scores = {f"token_id:{i}": value.item() for i, value in enumerate(served)}
        return {
            "choices": [
                {
                    "prompt_token_ids": json["prompt"],
                    "token_ids": [served.argmax().item()],
                    "logprobs": {"top_logprobs": [scores]},
                }
            ]
        }

    monkeypatch.setattr(rollout, "request", reply)
    rows = [([6, 7], expected)]
    result = compare(None, "", rows, full_vocab=True)
    assert result["matching_argmax"] == 1
    assert result["checks"][0]["total_variation"] == 0
    served = (0.5 * logits).log_softmax(0)
    with pytest.raises(ValueError, match="Live policy reference failed"):
        compare(None, "", rows, full_vocab=True)


@pytest.mark.parametrize("temperature", [0.8, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_gemma_policy_nll_preserves_per_action_gradients(temperature, dtype):
    from genealogy_artifacts.posttrain_updates import _ChunkedPolicyNLL, _token_nll

    gen = torch.Generator().manual_seed(141)
    values = torch.randn(17, 123, dtype=dtype, generator=gen).requires_grad_(True)
    labels = torch.randint(123, (17,), generator=gen)
    weights = torch.randn(34, generator=gen)[::2]
    reference = _token_nll(values, labels, temperature)
    tiled = _ChunkedPolicyNLL.apply(values, labels, temperature, 4, _token_nll)
    (expected_grad,) = torch.autograd.grad(reference, values, weights)
    (actual_grad,) = torch.autograd.grad(tiled, values, weights)
    torch.testing.assert_close(tiled, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_paged_overlapping_request_wall():
    from genealogy_artifacts.posttrain_vllm_rollout import active_seconds

    native_http = [(2, 8), (3, 5), (10, 12)]
    decode_http = [(1, 4), (4, 7), (10, 14)]
    assert active_seconds(native_http) == 8
    assert active_seconds(decode_http) == 10
    assert active_seconds(native_http + decode_http) == 11
    assert active_seconds([]) == 0


def test_paged_native_response_and_failure_preserve_request_wall(monkeypatch):
    from threading import BoundedSemaphore
    from types import SimpleNamespace

    from genealogy_artifacts import posttrain_vllm_rollout as paged

    clock = iter([1.0, 3.0, 5.0, 8.0])
    monkeypatch.setattr(paged, "perf_counter", lambda: next(clock))
    sentinel = object()
    client = SimpleNamespace(post=lambda *args, **kwargs: sentinel)
    native = paged.NativeConnection(client, BoundedSemaphore(1))
    assert native.post("native-worker", json={}) is sentinel

    def failing_post(*args, **kwargs):
        raise RuntimeError("native worker failed")

    client.post = failing_post
    with pytest.raises(RuntimeError, match="native worker failed"):
        native.post("native-worker", json={})
    assert native.intervals == [(1.0, 3.0), (5.0, 8.0)]
