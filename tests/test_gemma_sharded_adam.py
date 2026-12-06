"""Compare distributed Adam states, BF16 weights and clipping with replicated AdamW."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from genealogy_artifacts.gemma_tensor.adam import GemmaAdamW


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.mlp = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(
                layer.self_attn, name, nn.Linear(5, 7, bias=False, dtype=torch.bfloat16)
            )
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, nn.Linear(7, 9, bias=False, dtype=torch.bfloat16))
        self.base_model = nn.Module()
        self.base_model.layers = nn.ModuleList([layer])
        self.lm_head = nn.Linear(9, 15, bias=False, dtype=torch.bfloat16)
        self.norm_weight = nn.Parameter(torch.ones(11, dtype=torch.bfloat16))


@patch("torch.cuda.is_available", return_value=False)
def check_state(rank, root, size, replicas, _cuda_available):
    torch.set_num_threads(1)
    world = size * replicas
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/store", world_size=world, rank=rank
    )
    replica, shard = divmod(rank, size)
    mesh = SimpleNamespace(
        size=size, replicas=replicas, replica=replica, tensor_rank=shard
    )
    for i in range(replicas):
        group = dist.new_group(list(range(i * size, (i + 1) * size)))
        if i == replica:
            mesh.tensor_group = group
    for i in range(size):
        group = dist.new_group(list(range(i, world, size)))
        if i == shard:
            mesh.replica_group = group

    torch.manual_seed(32 + shard)
    actual_model = SmallModel()
    expected_model = SmallModel()
    expected_model.load_state_dict(actual_model.state_dict())
    actual = GemmaAdamW(
        actual_model, {actual_model.norm_weight}, mesh, "gpu", shard_optimizer=True
    )
    expected = GemmaAdamW(expected_model, {expected_model.norm_weight}, mesh, "gpu")
    params = list(
        zip(actual_model.parameters(), expected_model.parameters(), strict=True)
    )
    for step in range(3):
        # The final partial draw leaves all except replica zero empty.
        targets = (
            [3 + i * 5 for i in range(replicas)]
            if step != 2
            else [3] + [0] * (replicas - 1)
        )
        for i, (p, ref) in enumerate(params):
            gen = torch.Generator().manual_seed(6589 * step + 38 * rank + i)
            g = torch.randn(p.shape, dtype=torch.float32, generator=gen)
            g.mul_(32768 * targets[replica] / sum(targets))
            actual.gradients[p].copy_(g)
            expected.gradients[ref].copy_(g)
        ref = expected.step(32768, 0.003, 0.05, 0.8)
        got = actual.step(32768, 0.003, 0.05, 0.8)
        torch.testing.assert_close(
            got["grad_norm"], ref["grad_norm"], atol=1e-5, rtol=1e-6
        )
        assert got["query_master_max_delta"] > 0 and all(
            got["bf16_parameter_samples_changed"].values()
        )
        for p, reference in params:
            torch.testing.assert_close(p, reference, atol=0, rtol=0)
            bucket, offset = actual.sharded.owners[p]
            lo = max(offset, bucket.offset)
            hi = min(offset + p.numel(), bucket.offset + bucket.master.numel())
            if lo >= hi:
                continue
            master = expected.masters[reference]
            exp = expected.optimizer.state[master]
            obs = actual.sharded.optimizer.state[bucket.master]
            for a, b in (
                (bucket.master, master),
                (obs["exp_avg"], exp["exp_avg"]),
                (obs["exp_avg_sq"], exp["exp_avg_sq"]),
            ):
                torch.testing.assert_close(
                    a.flatten()[lo - bucket.offset : hi - bucket.offset],
                    b.flatten()[lo - offset : hi - offset],
                    atol=2e-8,
                    rtol=2e-6,
                )
    dist.destroy_process_group()


def run(root, size, replicas):
    # Import lazy parts of the CPU optimizer once before forking the workers.
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    mp.start_processes(
        check_state,
        args=(root, size, replicas),
        nprocs=size * replicas,
        start_method="fork",
    )


def test_replica_sharded_adam(tmp_path):
    run(tmp_path, 2, 2)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        run(Path(directory), 8, 4)
