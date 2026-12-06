import gc
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from genealogy_artifacts.pipeline_activations import (
    ActivationBudget,
    SavedSlot,
    flatten_saved_tensor,
    restore_saved_tensor,
)


def test_saved_activation_round_trip_preserves_backward_layout():
    tokens, heads, width = 19, 16, 256
    storage = torch.arange(tokens * heads * width).remainder(251).to(torch.bfloat16)
    # FA4 backward reads a subset of heads from the interleaved projection.
    query = storage.as_strided(
        (1, 8, tokens, width), (2048, width, heads * width, 1), 3 * width
    )
    for saved in (
        query,
        query[:, :, 1::2, ::3],
        query[:, :1].expand(3, 8, -1, -1),
        storage[11:].unfold(0, 17, 9),
    ):
        flat, layout = flatten_saved_tensor(saved)
        restored = restore_saved_tensor(flat.clone(), layout)
        assert restored.shape == saved.shape
        assert restored.stride() == saved.stride()
        assert torch.equal(restored, saved)


def test_passthrough_releases_discarded_graphs_and_preserves_backward(monkeypatch):
    # CPU tensors take the normal passthrough branch. Only the slot's CUDA
    # stream and memory accounting need stand-ins.
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(model_type="llama")
    model.device = torch.device("cpu")
    slot = SavedSlot(ActivationBudget(model, host_limit=0, device_reserve=0))
    x = torch.linspace(-1, 1, 16, requires_grad=True)
    refs = []
    for _ in range(12):
        with slot.hooks(model, x.numel()):
            y = x.exp()  # ExpBackward saves its own output.
            refs.append(weakref.ref(y))
        del y
    gc.collect()
    assert all(ref() is None for ref in refs)

    with slot.hooks(model, x.numel()):
        loss = x.exp().sum()
    loss.backward()
    assert torch.equal(x.grad, x.detach().exp())
