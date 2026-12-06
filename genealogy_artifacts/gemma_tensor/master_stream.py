"""Update pinned FP32 master weights and Adam moments in bounded GPU tiles."""

import torch


class StreamMasters:
    def __init__(self, pairs, chunk=4 * 1024**2):
        self.pairs = list(pairs)
        self.chunk = chunk
        device = self.pairs[0][0].device
        self.step_number = torch.zeros((), device=device, dtype=torch.float32)
        self.upload = torch.cuda.Stream(device)
        self.download = torch.cuda.Stream(device)
        self.slots = [
            tuple(
                torch.empty(chunk, device=device, dtype=torch.float32) for _ in range(3)
            )
            for _ in range(2)
        ]
        self.copied = [None, None]
        self.moments = {}
        self.host_master_bytes = sum(master.nbytes for _, master in self.pairs)

    @torch.no_grad()
    def step(self, accum, *, lr, weight_decay):
        compute = torch.cuda.current_stream(self.step_number.device)
        self.step_number.add_(1)
        serial = 0
        for param, master in self.pairs:
            assert (
                master.device.type == "cpu"
                and master.is_pinned()
                and accum[param].dtype == torch.float32
            )
            first = param not in self.moments
            if first:
                self.moments[param] = tuple(
                    torch.empty_like(master, pin_memory=True) for _ in range(2)
                )
            host = [v.view(-1) for v in (master, *self.moments[param])]
            grad = accum[param].view(-1)
            weights = param.view(-1)
            for start in range(0, param.numel(), self.chunk):
                stop = min(start + self.chunk, param.numel())
                slot = serial % len(self.slots)
                serial += 1
                tiles = [v[: stop - start] for v in self.slots[slot]]
                with torch.cuda.stream(self.upload):
                    if self.copied[slot] is not None:
                        self.upload.wait_event(self.copied[slot])
                    for i, (cpu, gpu) in enumerate(zip(host, tiles, strict=True)):
                        if first and i > 0:
                            gpu.zero_()
                        else:
                            gpu.copy_(cpu[start:stop], non_blocking=True)
                    ready = self.upload.record_event()
                compute.wait_event(ready)
                w, m, v = tiles
                torch._fused_adamw_(
                    [w],
                    [grad[start:stop]],
                    [m],
                    [v],
                    [],
                    [self.step_number],
                    lr=lr,
                    beta1=0.9,
                    beta2=0.999,
                    eps=1e-8,
                    weight_decay=weight_decay,
                    amsgrad=False,
                    maximize=False,
                )
                weights[start:stop].copy_(w)
                updated = compute.record_event()
                with torch.cuda.stream(self.download):
                    self.download.wait_event(updated)
                    for cpu, gpu in zip(host, tiles, strict=True):
                        cpu[start:stop].copy_(gpu, non_blocking=True)
                    self.copied[slot] = self.download.record_event()
        for completion in self.copied:
            if completion is not None:
                compute.wait_event(completion)
        # CPU master snapshots are read immediately by the optimizer-update receipt.
        self.download.synchronize()
