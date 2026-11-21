"""File-backed state for ZeRO-3's CPU Adam subgroups."""

import mmap
import os
from tempfile import TemporaryFile

import torch


class FileBackedAdamMoments:
    def __init__(self, optimizer, directory, max_bytes=None):
        self.directory = directory
        self.max_bytes = max_bytes
        self.mappings = {}
        self.bytes = 0
        optimizer.register_step_pre_hook(self.prepare)
        optimizer.register_step_post_hook(self.release)

    def prepare(self, optimizer, _args, _kwargs):
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    self.map_if_fit(optimizer, param)

    def map_if_fit(self, optimizer, param):
        size = 2 * param.numel() * param.element_size()
        if param not in self.mappings and (
            self.max_bytes is None or self.bytes + size <= self.max_bytes
        ):
            self.map_parameter(optimizer.state[param], param, size)
            return True
        return False

    def map_restored(self, optimizer, subgroups):
        for param in subgroups:
            if optimizer.state.get(param) and self.map_if_fit(optimizer, param):
                self.mappings[param].madvise(mmap.MADV_DONTNEED)

    def map_parameter(self, state, param, size):
        if param.device.type != "cpu" or param.dtype != torch.bfloat16:
            raise ValueError("File-backed Adam moments require BF16 CPU parameters")
        with TemporaryFile(dir=self.directory) as backing:
            os.posix_fallocate(backing.fileno(), 0, size)
            region = mmap.mmap(backing.fileno(), size, access=mmap.ACCESS_WRITE)
        moments = torch.frombuffer(region, dtype=param.dtype).view(2, *param.shape)
        replacement = {}
        for key, tensor in zip(("exp_avg", "exp_avg_sq"), moments, strict=True):
            if state:
                previous = state[key]
                if previous.shape != tensor.shape or previous.dtype != tensor.dtype:
                    raise ValueError("Adam checkpoint moments differ from the layout")
                tensor.copy_(previous)
            replacement[key] = tensor
        state.setdefault("step", 0)
        state.update(replacement)
        self.mappings[param] = region
        self.bytes += size

    def release(self, optimizer, _args, _kwargs):
        for group in optimizer.param_groups:
            for param in group["params"]:
                region = self.mappings.get(param)
                if param.grad is not None and region is not None:
                    # Drop this process's page mappings. The shared file and
                    # Linux page cache retain the state for the next step.
                    region.madvise(mmap.MADV_DONTNEED)

    def close(self, optimizer):
        for param, region in self.mappings.items():
            state = optimizer.state[param]
            del state["exp_avg"], state["exp_avg_sq"]
            region.close()
        self.mappings.clear()
