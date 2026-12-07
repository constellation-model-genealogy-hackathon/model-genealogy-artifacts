import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from genealogy_artifacts import transfer_checkpoints as transfer


def test_traverses_nested_collections_with_duplicate_models(monkeypatch):
    items = {
        "owner/root": [
            {"type": "collection", "slug": "owner/nested"},
            {"type": "model", "id": "owner/a"},
            {"type": "model", "id": "owner/b"},
        ],
        "owner/nested": [
            {"type": "collection", "slug": "owner/root"},
            {"type": "model", "id": "owner/a"},
            {"type": "dataset", "id": "owner/dataset"},
        ],
    }

    class Response:
        def __init__(self, slug):
            self.slug = slug

        def raise_for_status(self):
            pass

        def json(self):
            return {"slug": self.slug, "items": items[self.slug]}

    def fetch(url, **kwargs):
        return Response(url.split("/api/collections/")[1])

    def lookup(reference):
        return {"repo_id": reference, "revision": "pinned"}, {
            "config.json": 10,
            "model.safetensors": 50,
        }

    monkeypatch.setattr(transfer.requests, "get", fetch)
    monkeypatch.setattr(transfer, "source_info", lookup)
    roster = transfer.plan(["owner/root"], ["other=owner/c"], [])
    assert list(roster) == ["other", "a", "b"]
    assert {model["source"]["revision"] for model in roster.values()} == {"pinned"}


def test_prepare_weights_and_explicit_metadata(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    shard = source / "weights-00001.safetensors"
    save_file({"lm_head.weight": np.zeros(2, dtype=np.float16)}, shard)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "config.json").write_text('{"model_type": "llama"}')
    original = metadata / transfer.GENERATION_CONFIG
    original.write_text('{"do_sample": true, "eos_token_id": [8, 9]}')
    model = transfer.plan_model("local", str(source), str(metadata))
    root = tmp_path / "staged"
    models = {"local": model}

    transfer.prepare(root, models)
    transfer.prepare(root, models)
    prepared = transfer.checkpoint_directory(root, "local", model)
    assert (prepared / shard.name).resolve() == shard
    assert transfer.model_index(prepared)["weight_map"] == {
        "lm_head.weight": shard.name
    }
    assert json.loads((prepared / transfer.GENERATION_CONFIG).read_text()) == {
        "do_sample": False,
        "eos_token_id": [8, 9],
        "max_new_tokens": transfer.MAX_NEW_TOKENS,
    }
    assert json.loads(original.read_text())["do_sample"] is True


def test_weights_only_profile_requires_the_expected_inventory(monkeypatch):
    size = 141_107_498_968
    metadata = transfer.WEIGHTS_ONLY_PROFILES[(723, size)]
    inventory = {f"weights-{n:05}.safetensors": 1 for n in range(1, 724)}
    inventory["weights-00723.safetensors"] = size - 722

    def lookup(reference):
        if reference == metadata:
            return {"repo_id": "meta-llama/model", "revision": "pinned"}, {
                "config.json": 10
            }
        return {"repo_id": reference, "revision": "pinned"}, inventory

    monkeypatch.setattr(transfer, "source_info", lookup)
    assert transfer.plan_model("known", "owner/model", None)["metadata"][
        "revision"
    ] == ("pinned")
    inventory["weights-00723.safetensors"] -= 1
    with pytest.raises(ValueError, match="needs --metadata"):
        transfer.plan_model("unknown", "owner/model", None)
