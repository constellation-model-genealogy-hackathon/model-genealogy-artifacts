"""CPU distributed regression cases for host-local serving and ZeRO custody."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from genealogy_artifacts import posttrain_vllm_rollout as paged
from genealogy_artifacts import posttrain_zero3 as zero
from genealogy_artifacts.posttrain_async_checkpoint import CheckpointWrites
from genealogy_artifacts.posttrain_data import Task
from genealogy_artifacts.posttrain_rollouts import Trajectory
from scripts.qualify_gemma_served_policy import probability_delta


def test_independent_sampling_and_tv_are_different_statistics():
    p = torch.tensor([0.5, 0.5] + [1e-10] * 6).log()
    row = probability_delta(p, p)
    assert row["sampling_tv"] == 0
    assert row["independent_reference_disagreement"] == pytest.approx(0.5)
    assert row["independent_cross_backend_disagreement"] == pytest.approx(0.5)


def test_served_policy_receipt_separates_reference_from_weight_transfer(monkeypatch):
    from scripts import qualify_gemma_served_policy as audit

    mesh = SimpleNamespace(all=lambda fn: fn())
    controller = SimpleNamespace(replica_metrics=[{}])
    clock = iter([10.0, 12.5, 19.0, 21.0, 22.5])
    monkeypatch.setattr(audit, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(audit, "reference", lambda model: ["reference"])
    monkeypatch.setattr(audit, "compare", lambda *args: {"checked_prefixes": 1})
    monkeypatch.setattr(paged, "push_live_weights", lambda *args: None)
    monkeypatch.setattr(paged, "concurrent_episodes", lambda *args: ["episode"])
    with audit.checked_weight_updates():
        paged.push_live_weights(mesh, None, None, "", 9)
        assert paged.concurrent_episodes(controller, [], {}, 9, "") == ["episode"]
    receipt = controller.replica_metrics[0]["policy_reference"]
    assert receipt["weight_version"] == "9"
    assert receipt["qualification_phase_seconds"] == {
        "trainer_reference_seconds": 2.5,
        "live_weight_transfer_seconds": 6.5,
        "served_reference_seconds": 1.5,
    }


def test_demand_driven_replicas_claim_whole_prompt_groups_and_require_exact_coverage():
    store = dist.HashStore()
    first, second = [], []
    a = paged.claim_prompt_groups(store, "policy-1", 3, 2, first)
    b = paged.claim_prompt_groups(store, "policy-1", 3, 2, second)
    assert next(a) == 0
    assert next(b) == 2
    assert list(b) == [3, 4, 5]
    assert list(a) == [1]
    assert first == [0, 1] and second == [2, 3, 4, 5]
    shards = [([2, 3, 4, 5], list("cdef"), {}), ([0, 1], list("ab"), {})]
    assert paged.ordered_episodes(shards, 6) == list("abcdef")
    with pytest.raises(ValueError, match="Missing"):
        paged.ordered_episodes(shards[:1], 6)
    with pytest.raises(ValueError, match="duplicate"):
        paged.ordered_episodes([*shards, shards[0]], 6)
    assert list(paged.claim_prompt_groups(store, "policy-2", 1, 2, [])) == [0, 1]


def test_demand_driven_sibling_pairs_keep_all_32_by_8_ids_and_group_rewards():
    store = dist.HashStore()
    assigned = [[] for _ in range(8)]
    queues = [
        paged.claim_prompt_groups(store, "paired", 32, 8, ids, shard_size=2)
        for ids in assigned
    ]
    # Different consumption rates allow siblings to land on different replicas.
    for i, queue in enumerate(queues):
        for _ in range(i + 1):
            next(queue)
    for queue in reversed(queues):
        list(queue)

    def result(i):
        return (i // 8, i % 8, float((i % 8) == ((i // 8) % 8)))

    records = [(ids, [result(i) for i in ids], {}) for ids in assigned]
    assert paged.ordered_episodes(records, 256) == [result(i) for i in range(256)]
    assert any(0 < len(set(ids) & set(range(8))) < 8 for ids in assigned)
    with pytest.raises(ValueError, match="divide"):
        list(paged.claim_prompt_groups(store, "invalid", 32, 8, [], shard_size=3))


def test_best_fit_reduces_synchronized_grpo_rounds_without_changing_targets():
    lengths = [12] * 8 + [8] * 8
    tasks = [Task(str(i), [], agent={"url": "local"}) for i in range(4)]
    batch = [("rl", task) for task in tasks]
    rows = [
        Trajectory(tasks[i // 4], [i] * n, [False] + [True] * (n - 1), reward=i % 2)
        for i, n in enumerate(lengths)
    ]
    spec = dict(
        samples_per_prompt=4,
        logprob_backend="packed",
        context=16,
        score_pack_tokens=20,
        micro_batch_size=2,
        agent_micro_batch_size=2,
        rollout_backend="vllm_envscaler",
    )
    expected, previous = zero.rl_plan(batch, rows, spec, 4)
    metrics, current = zero.rl_plan(batch, rows, dict(spec, score_best_fit=True), 4)
    assert expected == metrics

    def labels(shards):
        return sorted(
            (t.tokens[0], tuple(t.mask), a)
            for rank in shards
            for pack in rank
            for t, a in pack
        )

    assert labels(previous) == labels(current)
    assert max(map(len, previous)) == 3
    assert max(map(len, current)) == 2
    assert all(
        sum(len(t.tokens) for t, _ in pack) == 20 for rank in current for pack in rank
    )


class CheckpointEngine:
    def __init__(self, rank):
        self.rank = rank
        self.checkpoint_engine = SimpleNamespace(save=torch.save)
        self.step = 0

    def _get_ckpt_name(self, folder, tag):
        return str(Path(folder) / tag / f"model-{self.rank}.pt")

    def _get_zero_ckpt_name(self, folder, tag):
        return str(Path(folder) / tag / f"adam-{self.rank}.pt")

    def save_checkpoint(self, folder, tag, save_latest):
        (Path(folder) / tag).mkdir(parents=True, exist_ok=True)
        for key, name in (
            ("model", self._get_ckpt_name),
            ("adam", self._get_zero_ckpt_name),
        ):
            self.checkpoint_engine.save(
                {key: torch.tensor([self.rank, self.step])}, name(folder, tag)
            )
        return True

    checkpoint_mp_rank = 0
    loaded_checkpoint_dp_world_size = 4

    def zero_elastic_checkpoint(self):
        return False

    def _get_mp_rank_zero_checkpoint_names(
        self, folder, tag, mp_rank, world, bf16_mode
    ):
        return [str(Path(folder) / tag / f"adam-{i}.pt") for i in range(world)]

    def _get_all_zero_checkpoint_names(self, folder, tag, bf16_mode):
        raise AssertionError("Tried to stat remote files")


def exercise_hosts(rank, rendezvous, tmp):
    os.environ.update(LOCAL_WORLD_SIZE="2", LOCAL_RANK=str(rank % 2))
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        mesh = zero.Mesh(node_local_output=True)
        path = Path(tmp) / f"host-{rank // 2}"
        mesh.on_hosts(path.mkdir, exist_ok=True)
        mesh.verify_shared_output(Path(tmp))
        with pytest.raises(ValueError, match="visible and writable"):
            mesh.verify_shared_output(path)
        assert not list(path.glob(".zero3-*"))
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="gemma4_text"),
            generation_config=SimpleNamespace(),
        )
        controller = SimpleNamespace(mesh=mesh, model=model, tokenizer=None)
        tasks = [
            (i, Task(str(i), [], agent={"url": "http://127.0.0.1:1"})) for i in range(5)
        ]
        transfers, calls = [], []

        def push(replicas, model, client, url, version):
            local = replicas.host_gather(rank)
            if replicas.local_rank == 0:
                assert local == list(range(rank, rank + replicas.local_world))
                transfers.append((url, version))

        def request(client, url, route, **kwargs):
            calls.append(route)
            return {}

        def run(
            controller,
            batch,
            spec,
            seed,
            url,
            *,
            first_group,
            episode_indices,
            check_cancelled,
        ):
            check_cancelled()
            assert all(i == j for i, (j, _) in enumerate(batch, first_group))
            controller.replica_metrics = [
                {"episodes": len(episode_indices), "indices": list(episode_indices)}
            ]
            return [
                Trajectory(
                    batch[index // 2 - first_group][1],
                    [index // 2, index % 2],
                    [False, True],
                    reward=index % 2,
                )
                for index in episode_indices
            ]

        with (
            patch.object(paged, "push_live_weights", push),
            patch.object(paged, "request", request),
            patch.object(paged, "concurrent_episodes", run),
            patch.object(paged, "check_response_quantum"),
            patch("torch.cuda.empty_cache"),
        ):
            for width, shard_size, count in (
                (2, None, 5),
                (1, None, 5),
                (1, 1, 5),
                (2, 2, 5),
                (1, 1, 1),
            ):
                spec = dict(
                    rollout_action_format="gemma_native_dialogue",
                    rollout_vllm_url="http://127.0.0.1:9870",
                    rollout_vllm_tensor_parallel_size=width,
                    samples_per_prompt=2,
                )
                if shard_size is not None:
                    spec["rollout_group_shard_size"] = shard_size
                items = paged.paged_rollout(
                    controller, tasks[:count] if rank == 0 else None, spec, 50 + width
                )
                if rank == 0:
                    assert [t.tokens for t in items] == [
                        [i, j] for i in range(count) for j in range(2)
                    ]
                    assert len(controller.replica_metrics) == 4 // width
                    assert (
                        sum(m["episodes"] for m in controller.replica_metrics)
                        == count * 2
                    )
                    if shard_size == 1:
                        assert [m["indices"] for m in controller.replica_metrics] == [
                            list(range(replica, count * 2, 4 // width))
                            for replica in range(4 // width)
                        ]
                else:
                    assert items is None
                if rank % width == 0:
                    assert transfers[-1] == (
                        f"http://127.0.0.1:{9870 + (rank % 2) // width}",
                        50 + width,
                    )
                    assert calls[-1] == "/sleep"

        # Global ZeRO shards are contiguous rows. DP replicas on separate
        # hosts need the same local TP rows/columns at their next weight version.
        from genealogy_artifacts import posttrain_expert_rollout as native
        from genealogy_artifacts.posttrain_tensor_rollout import (
            replica_matrix_partition,
        )

        replica, tp_group = mesh.native_tensor_group(2)
        for version in (1, 2):
            full = (torch.arange(128).view(16, 8) + version).to(torch.bfloat16)
            local = full.chunk(4, dim=0)[rank].contiguous()
            for axis in (0, 1):
                actual = replica_matrix_partition(local, axis, rank, 4, 2)
                expected = full.chunk(2, dim=axis)[replica.local_rank]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if axis == 1:
                    inputs = torch.arange(8, dtype=torch.float32) + replica.host_index
                    result = inputs.chunk(2)[replica.local_rank] @ actual.float().t()
                    dist.all_reduce(result, group=tp_group)
                    torch.testing.assert_close(result, inputs @ full.float().t())

        def graph_wave(sampler, model, tokenizer, prompts, cap, temp):
            value = torch.tensor([rank if not replica.local_rank else -1])
            sampler.synchronize_draws(value)
            assert value.item() == rank - replica.local_rank
            assert cap == 3 and prompts == [[replica.host_index]]
            return []

        def native_rows(model, tokenizer, tasks, spec, **kwargs):
            sampler = kwargs["sampler"]
            if tasks:
                sampler(model, tokenizer, [[replica.host_index]], 3, 0)
            return [
                Trajectory(task, [index], [True], reward=index % 2)
                for index, task in zip(kwargs["episode_indices"], tasks, strict=True)
            ]

        controller.adapter = None
        model.eval = lambda: None
        with (
            patch.object(native, "eos_ids", return_value=[2]),
            patch.object(native.GraphSampler, "__call__", graph_wave),
            patch.object(native, "rollout", native_rows),
        ):
            for batch, samples in ((tasks, 2), (tasks[:1], 1)):
                spec = dict(
                    samples_per_prompt=samples,
                    temperature=0.8,
                    rollout_backend="tensor_parallel_envscaler",
                    rollout_tensor_parallel_size=2,
                    rollout_group_shard_size=1,
                )
                output = native.sharded_rollout(
                    controller, batch if rank == 0 else None, spec, 123
                )
                if rank == 0:
                    assert [row.tokens[0] for row in output] == list(
                        range(len(batch) * samples)
                    )
                    assert [row.task.key for row in output] == [
                        task.key for _, task in batch for _ in range(samples)
                    ]
                    assert sum(
                        r["episodes"] for r in controller.replica_metrics
                    ) == len(output)

        state = {"step": 1}
        engine = CheckpointEngine(rank)
        io = zero.Mesh(host_groups=False, node_local_output=True)
        writes = CheckpointWrites(io)
        try:
            with (
                patch.object(zero, "rng_state", lambda: {"rank": rank}),
                patch.object(zero, "memory_metrics", dict),
            ):
                for step in (1, 2):
                    engine.step = state["step"] = step
                    zero.save_checkpoint(
                        path, mesh, engine, state, entry={}, pending=writes
                    )
                    assert writes.finish()
                    committed = mesh.root(zero.read_json, path / "resume-zero3.json")
                    folder = mesh.shard_root(path) / "zero-shards"
                    tag = committed["tag"]
                    assert list(folder.iterdir()) == [folder / tag]
                    files = committed["checkpoint_files"]
                    assert len(files) == 12
                    assert {p.name for p in (folder / tag).iterdir()} == set(
                        committed["checkpoint_files_by_host"][mesh.host_index]
                    )
                    with zero.node_local_restore(engine, mesh, files):
                        paths = engine._get_all_zero_checkpoint_names(
                            str(folder), tag, True
                        )
                        assert torch.load(paths[rank], weights_only=True)[
                            "adam"
                        ].tolist() == [rank, step]
                    for f in zero.checkpoint_paths(engine, folder, tag, rank):
                        zero.verify_checkpoint_file(
                            f, files[f.name], verify_digest=True
                        )
        finally:
            writes.close()
    finally:
        dist.destroy_process_group()


def test_two_logical_hosts_rollout_checkpoint_and_rigid_restore(tmp_path):
    torch.multiprocessing.start_processes(
        exercise_hosts,
        args=((tmp_path / "rdzv").as_uri(), str(tmp_path)),
        nprocs=4,
        start_method="fork",
    )


def test_scoring_weight_cache_respects_byte_budget_and_releases_on_failure():
    model = torch.nn.Module()
    model.weights = torch.nn.ParameterList(
        torch.nn.Parameter(torch.zeros(n, dtype=dtype))
        for n, dtype in [
            (4, torch.bfloat16),
            (24, torch.bfloat16),
            (2, torch.float32),
            (2, torch.bfloat16),
        ]
    )
    for weight in model.weights:
        weight.ds_numel = weight.numel()
        weight.ds_active_sub_modules = set()
    releases = []
    offload = SimpleNamespace(partition_all_parameters=lambda: releases.append(True))
    engine = SimpleNamespace(
        module=model, optimizer=SimpleNamespace(parameter_offload=offload)
    )

    with pytest.raises(LookupError, match="injected"):
        with zero.cached_scoring_weights(engine, 12):
            assert [bool(w.ds_active_sub_modules) for w in model.weights] == [
                True,
                False,
                False,
                True,
            ]
            with pytest.raises(RuntimeError, match="already active"):
                with zero.cached_scoring_weights(engine, 12):
                    pass
            raise LookupError("injected scoring error")
    assert releases == [True]
    assert all(not w.ds_active_sub_modules for w in model.weights)

    with zero.cached_scoring_weights(engine, 1):
        assert all(not w.ds_active_sub_modules for w in model.weights)
    assert releases == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA weight staging")
def test_paged_weight_pipeline_overlaps_stage_and_waits_for_ack(monkeypatch):
    import base64
    import pickle
    from threading import Event

    from genealogy_artifacts.posttrain_weights import checkpoint_tensors

    model = (
        torch.nn.Sequential(*(torch.nn.Linear(48, 32, bias=False) for _ in range(5)))
        .cuda()
        .bfloat16()
    )
    model.tied = model[0]
    model.register_buffer(
        "tail", torch.tensor([7, 5, 3], dtype=torch.int32, device="cuda")
    )
    tensors = list(checkpoint_tensors(model))
    chunks = [
        [(names[0], p, p.shape, p.numel() * p.element_size())] for p, names in tensors
    ]
    monkeypatch.setattr(paged, "live_weight_chunks", lambda *_: chunks)
    buffers = {}

    def register(tensor):
        key = len(buffers)
        buffers[key] = tensor
        return None, key

    monkeypatch.setattr(paged, "reduce_tensor", register)
    staged, receiving = Event(), Event()
    count = 0

    def run(fn, *args):
        nonlocal count
        if fn.__name__ == "stage":
            count += 1
            if count == 2:
                assert receiving.wait(8)
        value = fn(*args)
        if fn.__name__ == "stage" and count == 2:
            staged.set()
        return value

    mesh = SimpleNamespace(
        all=run,
        local_rank=0,
        host_gather=lambda row: [row],
        on_hosts=lambda fn, *a, **k: fn(*a, **k),
    )
    received, finished = [], []

    def request(_, url, route, *, json=None):
        if route == "/update_weights":
            info = json["update_info"]
            (slot,) = pickle.loads(
                base64.b64decode(info["ipc_handles_pickled"])
            ).values()
            if not received:
                receiving.set()
                assert staged.wait(8)
            (name,) = info["names"]
            (size,) = info["tensor_sizes"]
            received.append((name, buffers[slot][:size].cpu().clone()))
        if route == "/finish_weight_update":
            finished.append(json["weight_version"])
        return {}

    monkeypatch.setattr(paged, "request", request)
    paged.push_live_weights(mesh, model, None, "local", 37, pipeline=True)
    assert finished == ["37"] and len(buffers) == len(chunks)
    assert len({buffer.data_ptr() for buffer in buffers.values()}) == 2
    assert len(received) == len(tensors) == 6
    for (name, data), (param, names) in zip(received, tensors, strict=True):
        assert name == names[0]
        torch.testing.assert_close(
            data, param.detach().flatten().view(torch.uint8).cpu(), atol=0, rtol=0
        )
