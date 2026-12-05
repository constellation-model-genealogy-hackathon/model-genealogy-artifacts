from types import SimpleNamespace

import pytest
import torch

from genealogy_artifacts import posttrain_zero3 as zero


@pytest.mark.parametrize(
    ("free", "reclaimed", "family", "fits", "retry"),
    [
        (50, 0, "gpt_oss", True, False),
        (40, 10, "gpt_oss", True, True),
        (40, 1, "gpt_oss", False, True),
        (40, 10, "llama", False, False),
    ],
)
def test_gathered_rollout_requires_observed_free_bytes(
    monkeypatch, capsys, free, reclaimed, family, fits, retry
):
    from contextlib import nullcontext
    import json

    calls = []
    device = 3

    def read_gpu(idx):
        assert idx == device
        calls.append("read")
        return (free + (reclaimed if "empty" in calls else 0), 1000)

    p = SimpleNamespace(ds_numel=25, element_size=lambda: 2)
    engine = SimpleNamespace(
        module=SimpleNamespace(
            config=SimpleNamespace(model_type=family), parameters=lambda: [p]
        )
    )
    mesh = SimpleNamespace(all=lambda f: f(), rank=11)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "mem_get_info", read_gpu)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda idx: 500)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda idx: 100)
    monkeypatch.setattr(zero.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda idx: calls.append("sync")
        if idx == device
        else pytest.fail("wrong device"),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(
        zero, "gathered_rollout", lambda engine: nullcontext(calls.append("gather"))
    )
    enter = lambda: zero.rollout_weight_context(
        engine, mesh, {"rollout_backend": "replicated_envscaler"}
    )
    if fits:
        with enter():
            pass
    else:
        with pytest.raises(ValueError, match="Gathered rollout needs 50"):
            enter()
    expected = ["read", "gc", "sync", "empty", "read"] if retry else ["read"]
    assert calls == expected + (["gather"] if fits else [])
    event = capsys.readouterr().out
    if retry:
        receipt = json.loads(event)
        assert receipt["rank"] == 11 and receipt["device"] == device
        assert receipt["after"]["driver_free"] == free + reclaimed
    else:
        assert not event
