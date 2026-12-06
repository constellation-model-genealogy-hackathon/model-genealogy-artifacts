"""Pipeline BF16 gradient downloads, an FP32 AdamW update and BF16 weight uploads."""

import ctypes

import torch

from .fused_cpu_adam import load_cpu_adam_library


class HostStep:
    def __init__(self, width, moment_dtype=torch.float32):
        self.library = load_cpu_adam_library("fused_cpu_adam")
        kernels = {
            torch.float32: self.library.pipeline_adam_fp32,
            torch.bfloat16: self.library.pipeline_adam_bf16_moments,
        }
        self.kernel = kernels[moment_dtype]
        self.kernel.restype = None
        self.kernel.argtypes = (
            [ctypes.c_size_t]
            + [ctypes.c_void_p] * 5
            + [ctypes.c_float] * 4
            + [ctypes.c_double] * 2
            + [ctypes.c_float, ctypes.c_int]
        )
        self.width = width
        self.incoming = torch.cuda.Stream()
        self.outgoing = torch.cuda.Stream()
        self.pages = [
            tuple(
                torch.empty(width, dtype=torch.bfloat16, pin_memory=True)
                for _ in range(2)
            )
            for _ in range(3)
        ]

    def update(
        self,
        parameters,
        masters,
        gradients,
        moments,
        *,
        clip,
        lr,
        decay,
        betas,
        eps,
        step,
    ):
        def chunks():
            for p, w, g, (m, v) in zip(
                parameters, masters, gradients, moments, strict=True
            ):
                flat = (t.view(-1) for t in (p, w, g.contiguous(), m, v))
                yield from zip(*(t.split(self.width) for t in flat), strict=True)

        blocks = iter(chunks())
        self.incoming.wait_stream(torch.cuda.current_stream())

        def download(slot):
            block = next(blocks, None)
            if block is None:
                return None
            grad = block[2]
            with torch.cuda.stream(self.incoming):
                self.pages[slot][0][: grad.numel()].copy_(grad, non_blocking=True)
                return block, self.incoming.record_event()

        beta1, beta2 = betas
        scalars = (
            clip,
            lr / (1 - beta1**step),
            (1 - beta2**step) ** -0.5,
            1 - lr * decay,
            beta1,
            beta2,
            eps,
            torch.get_num_threads(),
        )
        sends = [None] * len(self.pages)
        pending = [download(i) for i in range(len(self.pages))]
        slot = 0
        while pending[slot] is not None:
            (p, w, g, m, v), ready = pending[slot]
            ready.synchronize()
            if sends[slot] is not None:
                sends[slot].synchronize()
            source, target = self.pages[slot]
            self.kernel(
                w.numel(),
                source.data_ptr(),
                w.data_ptr(),
                m.data_ptr(),
                v.data_ptr(),
                target.data_ptr(),
                *scalars,
            )
            pending[slot] = download(slot)
            with torch.cuda.stream(self.outgoing):
                p.copy_(target[: w.numel()], non_blocking=True)
                sends[slot] = self.outgoing.record_event()
            slot = (slot + 1) % len(self.pages)
        torch.cuda.current_stream().wait_stream(self.outgoing)
