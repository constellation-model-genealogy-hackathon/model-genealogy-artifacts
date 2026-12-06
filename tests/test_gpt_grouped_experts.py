from copy import deepcopy
from types import MethodType, SimpleNamespace

import pytest
import torch
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

from genealogy_artifacts.gpt_grouped_experts import grouped_experts


@pytest.mark.parametrize("active_experts", [4, 2])
def test_grouped_experts_match_released_output_and_gradients(active_experts):
    torch.manual_seed(44)
    config = SimpleNamespace(
        hidden_size=16,
        intermediate_size=32,
        num_local_experts=4,
        _experts_implementation="eager",
    )
    original = GptOssExperts(config)
    for param in original.parameters():
        torch.nn.init.uniform_(param, -0.3, 0.3)
    grouped = deepcopy(original)
    grouped.forward = MethodType(grouped_experts, grouped)
    hidden = torch.randn(17, 16)
    weights, indices = torch.randn(17, active_experts).topk(2)
    weights = weights.softmax(dim=-1)
    gradient = torch.randn_like(hidden)

    def run(module):
        x = hidden.clone().requires_grad_()
        gates = weights.clone().requires_grad_()
        output = module(x, indices, gates)
        grads = torch.autograd.grad(output, (x, gates, *module.parameters()), gradient)
        return (output, *grads)

    for actual, expected in zip(run(grouped), run(original), strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Routed QuACK training requires a Hopper or Blackwell GPU",
)
@pytest.mark.parametrize("tile", [None, "128x160"])
def test_quack_direct_expert_gradients_accumulate_across_ragged_batches(tile):
    from genealogy_artifacts.gpt_quack_experts import (
        execute,
        hopper_tile_config,
        register_gate,
    )

    if tile and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("The explicit 128x160 tile is Hopper-specific")

    generator = torch.Generator(device="cuda").manual_seed(9411)
    shape = SimpleNamespace(
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=4,
        _experts_implementation="eager",
    )
    reference = GptOssExperts(shape).to(device="cuda", dtype=torch.bfloat16)
    for parameter in reference.parameters():
        torch.nn.init.uniform_(parameter, -0.025, 0.025, generator=generator)
    fused = deepcopy(reference)
    fused._sft_gemm_config = hopper_tile_config(tile, torch.device("cuda"))
    register_gate()
    for weight in (fused.gate_up_proj, fused.down_proj):
        weight._sft_expert_gradient = torch.zeros_like(weight)
    for length in (137, 263):
        x = torch.randn(
            length, 256, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        gates, ids = torch.randn(length, 3, device=x.device, generator=generator).topk(
            2
        )
        gates = gates.softmax(-1).to(torch.bfloat16 if length == 263 else torch.float32)
        dy = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        xr, xf = (x.detach().clone().requires_grad_() for _ in range(2))
        sr, sf = (gates.detach().clone().requires_grad_() for _ in range(2))
        ref_output = reference(xr, ids, sr)
        actual = execute(fused, xf, ids, sf)
        ref_output.backward(dy)
        actual.backward(dy)
        pairs = [(actual, ref_output), (xf.grad, xr.grad), (sf.grad, sr.grad)]
        for name, parameter in fused.named_parameters():
            baseline = reference.get_parameter(name).grad
            gradient = getattr(parameter, "_sft_expert_gradient", parameter.grad)
            pairs.append((gradient, baseline))
            if name in ("gate_up_proj", "down_proj"):
                assert parameter.grad is None and gradient[-1].count_nonzero() == 0
        for value, expected in pairs:
            rel = (
                value.float() - expected.float()
            ).norm() / expected.float().norm().clamp_min(1e-9)
            assert rel < 0.035


def test_pipeline_expert_gradient_owner_clears_and_updates(monkeypatch):
    from genealogy_artifacts.pipeline_adam import PipelineAdamW

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda _: None)
    parameter = torch.nn.Parameter(torch.tensor([0.2, 0.3], dtype=torch.bfloat16))
    parameter._sft_direct_expert = True
    opt = PipelineAdamW([parameter])
    reference = torch.nn.Parameter(parameter.detach().float())
    ref_opt = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.01)
    for gradient in ([0.25, -0.5], [-0.5, 0.125]):
        opt.zero_grad()
        buffer = parameter._sft_expert_gradient
        assert opt.gradients[0] is buffer and not buffer.count_nonzero()
        buffer.add_(torch.tensor(gradient))
        reference.grad = buffer.float()
        opt.step(lr=0.01, weight_decay=0.01, max_grad_norm=1.0)
        ref_opt.step()
        torch.testing.assert_close(opt.masters[0], reference)
        torch.testing.assert_close(parameter, reference.bfloat16())
