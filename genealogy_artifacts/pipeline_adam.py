"""Host- or GPU-resident FP32 AdamW for resident, disjoint pipeline stages."""

import torch
import torch.distributed as dist


class PipelineAdamW:
    def __init__(
        self,
        parameters,
        *,
        placement="cpu",
        betas=(0.9, 0.999),
        eps=1e-8,
        fused_host=False,
        moment_dtype=torch.float32,
    ):
        self.parameters = list(parameters)
        if placement not in ("cpu", "gpu"):
            raise ValueError("Pipeline AdamW placement must be cpu or gpu")
        device = (
            self.parameters[0].device if placement == "gpu" else torch.device("cpu")
        )
        if moment_dtype not in (torch.float32, torch.bfloat16) or (
            moment_dtype == torch.bfloat16 and not fused_host
        ):
            raise ValueError("BF16 moments require fused host AdamW")
        self.moment_dtype = moment_dtype
        self.betas, self.eps = betas, eps
        self.masters = [
            p.detach().to(device, dtype=torch.float32, copy=True)
            for p in self.parameters
        ]
        self.moments = []
        self.iteration = 0
        self.gradients = [None] * len(self.parameters)
        width = min(8 * 1024**2, max(p.numel() for p in self.parameters))
        self.host_step = None
        if fused_host:
            from .pipeline_host_step import HostStep

            if placement != "cpu" or any(
                not p.is_cuda or p.dtype != torch.bfloat16 or not p.is_contiguous()
                for p in self.parameters
            ):
                raise ValueError(
                    "Fused host AdamW needs contiguous BF16 CUDA parameters "
                    "with CPU optimizer placement"
                )
            self.host_step = HostStep(width, moment_dtype)
        self.transfer = torch.empty(
            0 if fused_host else width,
            dtype=torch.float32,
            device=device,
            pin_memory=device.type == "cpu" and self.parameters[0].is_cuda,
        )
        for index, parameter in enumerate(self.parameters):
            if not getattr(parameter, "_sft_direct_expert", False):
                parameter.register_post_accumulate_grad_hook(self._accumulator(index))

    def _accumulator(self, index):
        def accumulate(parameter):
            value = parameter.grad.detach()
            current = self.gradients[index]
            if current is None:
                self.gradients[index] = value
            else:
                current.add_(value)
            parameter.grad = None

        return accumulate

    def zero_grad(self):
        self.gradients = [None] * len(self.parameters)
        for index, parameter in enumerate(self.parameters):
            if getattr(parameter, "_sft_direct_expert", False):
                gradient = getattr(parameter, "_sft_expert_gradient", None)
                if gradient is None:
                    gradient = parameter._sft_expert_gradient = torch.zeros_like(
                        parameter
                    )
                else:
                    gradient.zero_()
                self.gradients[index] = gradient

    @torch.no_grad()
    def reset_from_weights(self):
        """Begin a fresh stage at the exact precision of the portable weights."""
        self.iteration = 0
        self.moments.clear()
        self.gradients = [None] * len(self.parameters)
        for parameter, master in zip(self.parameters, self.masters, strict=True):
            master.copy_(parameter)

    @torch.no_grad()
    def step(self, *, lr, weight_decay, max_grad_norm):
        if any(g is None for g in self.gradients):
            raise RuntimeError("A pipeline parameter did not receive a gradient")
        norms = torch._foreach_norm(self.gradients, 2, dtype=torch.float32)
        squares = torch.stack(norms).square().sum()
        dist.all_reduce(squares)
        norm = squares.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite pipeline gradient")
        clip = min(1.0, max_grad_norm / (norm.item() + 1e-6))
        if not self.moments:
            self.moments = [
                (
                    torch.zeros_like(w, dtype=self.moment_dtype),
                    torch.zeros_like(w, dtype=self.moment_dtype),
                )
                for w in self.masters
            ]
        self.iteration += 1
        if self.host_step is not None:
            self.host_step.update(
                self.parameters,
                self.masters,
                self.gradients,
                self.moments,
                clip=clip,
                lr=lr,
                decay=weight_decay,
                betas=self.betas,
                eps=self.eps,
                step=self.iteration,
            )
            return norm.item()
        iteration = torch.tensor(float(self.iteration), device=self.transfer.device)
        for parameter, master, grad, moments in zip(
            self.parameters, self.masters, self.gradients, self.moments, strict=True
        ):
            weight, gradient, first, second = (
                t.view(-1) for t in (master, grad, *moments)
            )
            output = parameter.view(-1)
            for offset in range(0, master.numel(), self.transfer.numel()):
                end = min(offset + self.transfer.numel(), master.numel())
                part = slice(offset, end)
                buffer = self.transfer[: end - offset]
                buffer.copy_(gradient[part]).mul_(clip)
                torch._fused_adamw_(
                    [weight[part]],
                    [buffer],
                    [first[part]],
                    [second[part]],
                    [],
                    [iteration],
                    lr=lr,
                    beta1=self.betas[0],
                    beta2=self.betas[1],
                    eps=self.eps,
                    weight_decay=weight_decay,
                    amsgrad=False,
                    maximize=False,
                )
                output[part].copy_(weight[part])
        return norm.item()
