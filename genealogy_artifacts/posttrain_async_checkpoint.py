"""Immutable CPU snapshots and ordered publication for mid-stage ZeRO checkpoints."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch


def cpu_snapshot(value, borrowed=frozenset(), seen=None):
    """Keep Python/DeepSpeed serialization types and isolate all live tensor leaves."""
    memo = {}

    def visit(item):
        if id(item) in memo:
            return
        if isinstance(item, torch.Tensor):
            if id(item) in borrowed:
                if item.device.type != "cpu":
                    raise ValueError("Only CPU optimizer state can be borrowed")
                memo[id(item)] = item.detach()
                seen.add(id(item))
            else:
                memo[id(item)] = item.detach().to("cpu", copy=True)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return deepcopy(value, memo)


class SnapshotEngine:
    """DeepSpeed prepares its normal rank-local checkpoint on the trainer thread."""

    def __init__(self, backend, optimizer=None):
        self.backend = backend
        self.borrowed = set()
        self.seen = set()
        if optimizer is not None:
            for master in optimizer.fp32_partitioned_groups_flat:
                self.borrowed.add(id(master))
                state = optimizer.optimizer.state.get(master, {})
                self.borrowed.update(
                    id(state[k]) for k in ("exp_avg", "exp_avg_sq") if k in state
                )
        self.files = []
        self.error = None

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def save(self, state_dict, path):
        # DeepSpeed still has rank collectives after save(). Report staging
        # failures together after its checkpoint epilogue has run on every rank.
        if self.error is None:
            try:
                self.files.append(
                    (cpu_snapshot(state_dict, self.borrowed, self.seen), path)
                )
            except Exception as error:
                self.error = error
                self.files.clear()

    def write(self):
        if self.seen != self.borrowed:
            raise ValueError(
                "Native checkpoint did not capture the expected CPU Adam state"
            )
        for state, path in self.files:
            self.backend.save(state, path)
        self.files.clear()


class CheckpointWrites:
    """Publish snapshots in order on a dedicated CPU-only collective group."""

    def __init__(self, io_mesh, *, borrow_optimizer=False):
        self.mesh = io_mesh
        self.borrow_optimizer = borrow_optimizer
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rl-checkpoint"
        )
        self.last = None

    def submit(self, write, publish):
        previous = self.last

        def run():
            if previous is not None:
                previous.result()
            files = self.mesh.all(write)
            publish(files, self.mesh)

        self.last = self.pool.submit(run)

    def before_update(self):
        # Rollout and tool execution read the policy. Wait before any trainer
        # mutation when the writer is reading live CPU masters and moments.
        if self.borrow_optimizer and self.last is not None:
            self.last.result()

    def finish(self):
        if self.last is None:
            return False
        self.last.result()
        self.last = None
        return True

    def close(self):
        self.pool.shutdown(wait=True)
