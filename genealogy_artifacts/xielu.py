"""Activation modes for the pinned Apertus xIELU implementation."""

from functools import lru_cache, partial


@lru_cache(maxsize=1)
def compiled_xielu():
    import torch
    from transformers.activations import XIELUActivation

    return torch.compile(
        XIELUActivation._xielu_python,
        fullgraph=True,
        dynamic=True,
        options={"emulate_precision_casts": True},
    )


def assert_xielu(model, mode):
    active = [
        module for module in model.modules() if hasattr(module, "_xielu_cuda_obj")
    ]
    if not active:
        raise ValueError("Expected Apertus xIELU layers")
    if mode == "fused" and any(module._xielu_cuda_obj is None for module in active):
        raise ValueError("Fused xIELU requested but the CUDA extension did not load")
    if mode == "reference":
        for module in active:
            module._xielu_cuda_obj = None
    if mode == "compiled":
        for module in active:
            module.forward = partial(compiled_xielu(), module)
    return active
