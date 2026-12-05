from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from genealogy_artifacts.grpo_reduction import (
    GradientHierarchy,
    HostGradientCache,
    owner_average,
)
from genealogy_artifacts.posttrain_recipe import validate_backend, validate_stage
from genealogy_artifacts.posttrain_zero3 import engine_config


def _compare_partitions(rank, tmp_dir):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=Path(tmp_dir, "rdzv").as_uri(), world_size=4, rank=rank
    )
    try:
        hierarchy = GradientHierarchy(2)
        for sizes in ([64], [0, 1, 5, 0, 41]):
            local = [
                torch.sin(torch.arange(size) * 0.125 + rank).bfloat16()
                for size in sizes
            ]
            if rank == 2:
                for tensor in local:
                    tensor.zero_()
            before = [tensor.clone() for tensor in local]
            reference = owner_average(local, dist.group.WORLD, max_wire_bytes=24)
            candidate = owner_average(
                local, dist.group.WORLD, max_wire_bytes=24, hierarchy=hierarchy
            )
            for expected, observed, source, original in zip(
                reference, candidate, local, before, strict=True
            ):
                torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-7)
                assert torch.equal(source, original)
        for width in (1, 3, 4):
            with pytest.raises(ValueError, match="multiple equal"):
                GradientHierarchy(width)
        for ranks in ([0, 1, 2, 3], [1, 3]):
            group = dist.new_group(ranks)
            if rank not in ranks:
                continue
            for sizes in ([48], [1, 0, 9, 27, 11]):
                tensors = [
                    torch.sin(torch.arange(n) + rank * 3.25).bfloat16() for n in sizes
                ]
                if rank == ranks[-1]:
                    for t in tensors:
                        t.zero_()
                preserved = [t.clone() for t in tensors]
                result = owner_average(tensors, group, max_wire_bytes=4 * len(ranks))
                for actual, local, original in zip(
                    result, tensors, preserved, strict=True
                ):
                    assert torch.equal(local, original)
                    assert actual.dtype == torch.float32
                    reference = original.float().div_(len(ranks))
                    if reference.numel():
                        dist.all_reduce(reference, group=group)
                    chunk = (local.numel() + len(ranks) - 1) // len(ranks)
                    start = ranks.index(rank) * chunk
                    expected = reference[start : start + chunk]
                    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            # One unpadded tensor, smaller than the subgroup on some trials, and
            # a ragged multi-stripe tensor. Rotate the zero-contribution lane.
            for size in (1, 23):
                p = SimpleNamespace(ds_numel=size, ds_id=0)
                n = len(ranks)
                width = (size + n - 1) // n
                p.partition_numel = lambda: width
                cache = HostGradientCache([p], size * 4, group, max_wire_bytes=4 * n)
                expected = torch.zeros(size)
                for iteration in range(3):
                    p.grad = (torch.arange(size) * (rank + 1) - iteration).bfloat16()
                    if rank == ranks[iteration % n]:
                        p.grad.zero_()
                    original = p.grad.clone()
                    expected += p.grad.float() / n
                    actual = cache.partition(p, final=iteration == 2)
                    assert torch.equal(original, p.grad)
                    if iteration < 2:
                        assert not actual.count_nonzero()
                        assert cache.stats["host_cache_pending_bytes"] == size * 4
                dist.all_reduce(expected, group=group)
                start = ranks.index(rank) * width
                torch.testing.assert_close(
                    actual, expected[start : start + width], atol=1e-6, rtol=1e-6
                )
                assert (
                    not cache.pending and cache.stats["host_cache_pending_bytes"] == 0
                )
                assert cache.stats["host_cache_remote_bytes"] == width * (n - 1) * 4
    finally:
        dist.destroy_process_group()


def test_bounded_owner_reduce_subgroups_ragged_partitions_and_idle_lanes(tmp_path):
    torch.multiprocessing.start_processes(
        _compare_partitions,
        args=(str(tmp_path),),
        nprocs=4,
        join=True,
        start_method="spawn",
    )


def test_reduction_recipe_keeps_the_approved_default():
    data = {"a": {"kind": "envscaler"}}
    spec = dict(
        kind="rl",
        name="grpo",
        context=512,
        mix={"a": 1.0},
        lr=1e-5,
        steps=3,
        batch_size=32,
        micro_batch_size=1,
    )
    assert "rl_gradient_reduction" not in validate_stage(spec, data)
    chosen = validate_stage(
        dict(spec, rl_gradient_reduction="bf16_exchange_fp32_sum"), data
    )
    cfg = engine_config(chosen, 8)
    assert cfg["communication_data_type"] == "bf16"
    assert cfg["data_types"]["grad_accum_dtype"] == "fp32"
    hierarchical = validate_stage(
        dict(spec, rl_gradient_reduction="hierarchical_bf16_exchange_fp32_sum"), data
    )
    assert engine_config(hierarchical, 16)["communication_data_type"] == "bf16"
    with pytest.raises(ValueError, match="Host gradient caching"):
        validate_stage(dict(hierarchical, rl_host_gradient_cache_bytes=1024), data)
    assert (
        validate_stage(
            dict(
                spec,
                rl_gradient_reduction="bf16_exchange_fp32_sum",
                rl_host_gradient_cache_bytes=1024,
            ),
            data,
        )["rl_host_gradient_cache_bytes"]
        == 1024
    )
    with pytest.raises(ValueError, match="requires BF16 exchange"):
        validate_stage(dict(spec, rl_host_gradient_cache_bytes=1024), data)
    with pytest.raises(ValueError, match="RL gradient reduction requires"):
        validate_backend(
            SimpleNamespace(
                stages=[chosen], weights_only=False, model={}, evaluations=[]
            ),
            "single",
        )
    with pytest.raises(ValueError, match="Unknown RL gradient reduction"):
        validate_stage(dict(spec, rl_gradient_reduction="bf16_sum"), data)
