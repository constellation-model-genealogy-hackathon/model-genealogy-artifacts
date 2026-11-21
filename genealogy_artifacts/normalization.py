"""Compile the pinned Apertus RMSNorm without changing its parameters."""

from functools import lru_cache, partial


@lru_cache(maxsize=1)
def compiled_rmsnorm():
    import torch
    from transformers.models.apertus1p5.modeling_apertus1p5 import (
        Apertus1p5TextRMSNorm,
    )

    return torch.compile(
        Apertus1p5TextRMSNorm.forward,
        fullgraph=True,
        dynamic=True,
        options={"emulate_precision_casts": True},
    )


def compiled_rmsnorm_forwards(model):
    from transformers.models.apertus1p5.modeling_apertus1p5 import (
        Apertus1p5TextRMSNorm,
    )

    modules = [
        module
        for module in model.modules()
        if isinstance(module, Apertus1p5TextRMSNorm)
    ]
    if not modules:
        raise ValueError("Expected Apertus text RMSNorm layers")
    for module in modules:
        yield module, partial(compiled_rmsnorm(), module)
