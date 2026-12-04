"""Immutable CPU snapshots and ordered publication for mid-stage ZeRO checkpoints."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch


def cpu_snapshot(value):
    """Keep Python/DeepSpeed serialization types and isolate all live tensor leaves."""
    memo = {}

    def visit(item):
        if id(item) in memo:
            return
        if isinstance(item, torch.Tensor):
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

    def __init__(self, backend):
        self.backend = backend
        self.files = []
        self.error = None

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def save(self, state_dict, path):
        # DeepSpeed still has rank collectives after save(). Report staging
        # failures together after its checkpoint epilogue has run on every rank.
        if self.error is None:
            try:
                self.files.append((cpu_snapshot(state_dict), path))
            except Exception as error:
                self.error = error
                self.files.clear()

    def write(self):
        for state, path in self.files:
            self.backend.save(state, path)
        self.files.clear()


class CheckpointWrites:
    """Publish snapshots in order on a dedicated CPU-only collective group."""

    def __init__(self, io_mesh):
        self.mesh = io_mesh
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

    def finish(self):
        if self.last is None:
            return False
        self.last.result()
        self.last = None
        return True

    def close(self):
        self.pool.shutdown(wait=True)
