import hashlib
import json
import re
from types import SimpleNamespace as NS

import httpx
import pytest
import torch
import yaml
from huggingface_hub.errors import RepositoryNotFoundError
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import GptOssConfig, LlamaConfig

from genealogy_artifacts import checkpoint_hub as hub
from genealogy_artifacts.checkpoint_payload import (
    clean_shard,
    export_shards,
    model_schema,
)
from genealogy_artifacts.posttrain_weights import (
    TensorWriter,
    checkpoint_tensors,
    construct_sharded_model,
)
from genealogy_artifacts.posttrain_zero3 import export_fingerprint
from genealogy_artifacts.recipe import read_json, write_json


class Hub:
    endpoint = "https://huggingface.co"

    def __init__(self):
        self.repos = {}
        self.promotions = []
        self.fail_after_commit = False
        self.inject_file = False
        self.bad_history = False
        self.allow_public_commit = False

    def create_repo(self, repo, *, private, exist_ok):
        assert private and not exist_ok and repo not in self.repos
        assert re.fullmatch(r"henryac/[a-f0-9]{32}", repo)
        self.repos[repo] = NS(
            private=True,
            files={},
            commits=[NS(commit_id="a" * 40, title="initial commit", message="")],
        )

    def repo_info(self, repo, *, files_metadata, token=None):
        assert files_metadata
        if repo not in self.repos:
            raise RepositoryNotFoundError(
                "missing",
                response=httpx.Response(
                    404, request=httpx.Request("GET", self.endpoint)
                ),
            )
        r = self.repos[repo]
        if token is False:
            assert not r.private
        files = [NS(rfilename=".gitattributes", blob_id="attrs", lfs=None)]
        for name, data in r.files.items():
            lfs = (
                NS(sha256=hashlib.sha256(data).hexdigest())
                if name.endswith(".safetensors")
                else None
            )
            files.append(NS(rfilename=name, lfs=lfs, blob_id=hub.git_blob(data)))
        return NS(
            sha=r.commits[0].commit_id,
            siblings=files,
            private=r.private,
            gated=False,
            card_data=None,
        )

    def list_repo_commits(self, repo):
        return self.repos[repo].commits

    def list_repo_refs(self, repo, *, include_pull_requests):
        assert include_pull_requests
        return NS(tags=[], pull_requests=[], converts=[], branches=[NS(name="main")])

    def create_commit(
        self, repo, *, operations, commit_message, commit_description, parent_commit
    ):
        r = self.repos[repo]
        assert (r.private or self.allow_public_commit) and parent_commit == r.commits[
            0
        ].commit_id
        assert (commit_message, commit_description) == ("Upload weights", "")
        for op in operations:
            with op.as_file() as stream:
                r.files[op.path_in_repo] = stream.read()
        if self.inject_file:
            r.files["answer-key.json"] = b"secret"
        commit = NS(
            commit_id="b" * 40,
            title=commit_message,
            message="canary" if self.bad_history else "",
        )
        r.commits.insert(0, commit)
        if self.fail_after_commit:
            self.fail_after_commit = False
            raise TimeoutError("lost Hub acknowledgement")

    def update_repo_settings(self, repo, *, private):
        assert not private
        self.promotions.append(repo)
        self.repos[repo].private = private

    def signed_out_head(self, url, *, token):
        assert token is False
        repo, name = re.fullmatch(
            r"https://huggingface.co/(henryac/\w+)/resolve/[a-f0-9]+/(.+)", url
        ).groups()
        assert not self.repos[repo].private
        return NS(etag=hashlib.sha256(self.repos[repo].files[name]).hexdigest())


def policy():
    return yaml.safe_load((hub.CONFIGS / "common.yaml").read_text())[
        "checkpoint_release"
    ]


@pytest.fixture
def payload(tmp_path):
    export = tmp_path / "private-teacher-stage"
    export.mkdir()
    writer = TensorWriter(export, 2)
    tensors = {
        "model.weight": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        "self_attn.sinks": torch.tensor([0.0625]),
    }
    for k, v in tensors.items():
        writer.add(k, v)
    writer.finish()
    index = read_json(export / "model.safetensors.index.json")["weight_map"]
    for key, value in tensors.items():
        save_file(
            {key: value}, export / index[key], metadata={"teacher": "SECRET-SPLIT"}
        )
    # Includes a syntactically valid safetensors file outside the model index.
    save_file({"optimizer": torch.ones(1)}, export / "secret.safetensors")
    for name in [
        "config.json",
        "README.md",
        "tokenizer.json",
        "export-provenance.json",
        "report.json",
        "optimizer.pt",
        "LICENSE",
    ]:
        (export / name).write_text("SECRET-SPLIT")
    schema = {"model.weight": ("BF16", [2]), "self_attn.sinks": ("F32", [1])}
    return export, schema


def test_identical_payload_and_license_private_public_retry(
    tmp_path, payload, monkeypatch
):
    api = Hub()
    monkeypatch.setattr(hub, "get_hf_file_metadata", api.signed_out_head)
    export, schema = payload
    registry = tmp_path / "registry"

    def send(key, family):
        return hub.publish(
            api,
            registry,
            tmp_path,
            "henryac",
            [key],
            "private-fingerprint",
            lambda: export_shards(export, schema),
            hub.public_release(policy(), family),
        )

    llama = send("SECRET-SPLIT-private-stage", "llama")
    api.fail_after_commit = True
    with pytest.raises(TimeoutError):
        send("SECRET-SPLIT-gpt-final", "gpt_oss")
    assert all(r.private for r in api.repos.values())
    public = send("SECRET-SPLIT-gpt-final", "gpt_oss")
    assert send("SECRET-SPLIT-gpt-final", "gpt_oss") == public
    assert send("SECRET-SPLIT-private-stage", "llama") == llama
    assert [llama["governing_license"], public["governing_license"]] == [
        "llama3.1",
        "apache-2.0",
    ]
    assert len(api.repos) == 2 and api.promotions == [public["repo"]]
    assert api.repos[llama["repo"]].private and not api.repos[public["repo"]].private
    uploaded = api.repos[llama["repo"]].files
    assert uploaded == api.repos[public["repo"]].files
    assert set(uploaded) == {
        "weights-00001.safetensors",
        "weights-00002.safetensors",
        "LICENSE",
    }
    assert (
        uploaded["LICENSE"] == hub.release_license()
        and b"Apache License" in uploaded["LICENSE"]
    )
    for name, expected in [
        ("weights-00001.safetensors", [1.0, 2.0]),
        ("weights-00002.safetensors", [0.0625]),
    ]:
        assert b"SECRET-SPLIT" not in uploaded[name]
        path = tmp_path / name
        path.write_bytes(uploaded[name])
        with safe_open(path, framework="pt") as f:
            assert (
                f.metadata() is None and f.get_tensor(f.keys()[0]).tolist() == expected
            )
    with pytest.raises(ValueError, match="differs from its private release record"):
        hub.publish(
            api,
            registry,
            tmp_path,
            "henryac",
            ["SECRET-SPLIT-private-stage"],
            "private-fingerprint",
            None,
            True,
        )
    assert api.repos[llama["repo"]].private
    for p in registry.glob("*.json"):
        assert p.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="differs from its private release record"):
        hub.publish(
            api,
            registry,
            tmp_path,
            "henryac",
            ["SECRET-SPLIT-gpt-final"],
            "changed",
            None,
            True,
        )


@pytest.mark.parametrize("attribute", ["inject_file", "bad_history"])
def test_dirty_remote_never_opens_visibility(tmp_path, payload, attribute):
    api = Hub()
    setattr(api, attribute, True)
    with pytest.raises(ValueError, match="Hub"):
        hub.publish(
            api,
            tmp_path / "registry",
            tmp_path,
            "henryac",
            ["private"],
            "fp",
            lambda: export_shards(*payload),
            True,
        )
    assert not api.promotions and all(r.private for r in api.repos.values())


def test_scoped_public_llama_atomic_retry(tmp_path, payload, monkeypatch):
    api = Hub()
    api.allow_public_commit = True
    api.fail_after_commit = True
    monkeypatch.setattr(hub, "get_hf_file_metadata", api.signed_out_head)
    policy_value = policy()
    grant = policy_value["temporary_public_llama_sft"]
    for execution in grant["execution_recipe_sha256"]:
        for stage in grant["stages"]:
            assert (
                hub.temporary_llama_release(policy_value, "llama", execution, stage)
                == grant["rename_by_utc"]
            )
        assert (
            hub.temporary_llama_release(policy_value, "llama", execution, "rl") is None
        )
        assert (
            hub.temporary_llama_release(
                policy_value, "gpt_oss", execution, "inkling-if"
            )
            is None
        )
    assert (
        hub.temporary_llama_release(
            policy_value, "llama", grant["recipe_sha256"], "inkling-if"
        )
        == grant["rename_by_utc"]
    )
    assert (
        hub.temporary_llama_release(policy_value, "llama", grant["recipe_sha256"], "rl")
        is None
    )
    assert (
        hub.temporary_llama_release(
            policy_value, "llama", "another-recipe", "inkling-if"
        )
        is None
    )
    kwargs = {"temporary_release_until": "2199-01-01T00:00:00+00:00"}
    args = (
        api,
        tmp_path / "ids",
        tmp_path,
        "henryac",
        ["private-stage"],
        "private-fp",
        lambda: export_shards(*payload),
        True,
    )
    with pytest.raises(TimeoutError):
        hub.publish(*args, **kwargs)
    result = hub.publish(*args, **kwargs)
    assert result["public"] and result["governing_license"] == "llama3.1"
    assert result["published_at"] and api.promotions == [result["repo"]]
    assert len(api.repos[result["repo"]].commits) == 2
    assert set(result["files"]) == {
        "LICENSE",
        "weights-00001.safetensors",
        "weights-00002.safetensors",
    }
    with pytest.raises(ValueError, match="window has ended"):
        hub.publish(
            *(*args[:4], ["expired-stage"], *args[5:]),
            temporary_release_until="2000-01-01T00:00:00+00:00",
        )
    assert len(api.promotions) == 1


def test_unexpected_tensors_paths_and_shapes(tmp_path, payload):
    export, schema = payload
    index = export / "model.safetensors.index.json"
    mapping = read_json(index)["weight_map"]
    selected = export / mapping["model.weight"]
    write_json(
        index, {"weight_map": {**mapping, "model.weight": "../elsewhere.safetensors"}}
    )
    with pytest.raises(ValueError, match="shard names"):
        export_shards(export, schema)
    write_json(index, {"weight_map": mapping})
    save_file({"model.weight": torch.zeros(2), "extra": torch.zeros(1)}, selected)
    with pytest.raises(ValueError, match="tensor names"):
        clean_shard(
            selected, tmp_path / "new", {"model.weight": schema["model.weight"]}
        )
    save_file({"model.weight": torch.zeros(2)}, selected)
    with pytest.raises(ValueError, match="dtype or shape"):
        clean_shard(
            selected, tmp_path / "new", {"model.weight": schema["model.weight"]}
        )
    selected.unlink()
    selected.symlink_to(export / "secret.safetensors")
    with pytest.raises(ValueError, match="regular"):
        export_shards(export, schema)


@pytest.mark.parametrize("family", ["llama", "gpt_oss"])
def test_native_export_schema_and_receipts(tmp_path, family):
    kwargs = dict(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    cfg = (
        LlamaConfig(**kwargs)
        if family == "llama"
        else GptOssConfig(**kwargs, num_local_experts=4, num_experts_per_tok=1)
    )
    base = tmp_path / "base"
    cfg.save_pretrained(base)
    schema = model_schema(base)
    stage = tmp_path / "sft"
    stage.mkdir()
    cfg.save_pretrained(stage)
    model = construct_sharded_model(cfg)
    ts = list(checkpoint_tensors(model))
    writer = TensorWriter(stage, len(ts))
    for tensor, names in ts:
        writer.add(names[0], tensor.detach())
    writer.finish()
    write_json(stage / "report.json", {"teacher": "SECRET-SPLIT"})
    fp = export_fingerprint(stage)
    write_json(
        stage / "export-provenance.json",
        dict(recipe="digest", tag="step", fingerprint=fp),
    )
    recipe = NS(
        digest="digest",
        model={"checkpoint": str(base)},
        stages=[{"name": "sft", "export_at": [2]}],
    )
    shards = hub.trained_shards(tmp_path, recipe, "sft", fp, lambda _: schema)
    assert len(shards) == len(ts)
    if family == "gpt_oss":
        assert any(k.endswith(".sinks") for k in schema)
    for i, (path, shape) in enumerate(shards.items()):
        clean_shard(path, tmp_path / f"weight-{i}", shape)
    write_json(stage / "report.json", {"tampered": True})
    with pytest.raises(ValueError, match="fingerprint"):
        hub.trained_shards(tmp_path, recipe, "sft", fp, lambda _: schema)
    midpoint = "intermediate-checkpoints/sft/step-000002"
    state = dict(
        contract={"recipe": "digest"},
        stage=0,
        exports={},
        report={"intermediate_exports": {midpoint: "mid"}},
    )
    assert hub.retained(recipe, state) == ({midpoint: "mid"}, False)
    state.update(stage=1, exports={"sft": fp})
    assert hub.retained(recipe, state) == ({midpoint: "mid", "sft": fp}, True)
    state["report"]["intermediate_exports"] = {}
    with pytest.raises(ValueError, match="Retained checkpoint paths"):
        hub.retained(recipe, state)


def test_llama_cannot_use_anonymous_public_path():
    p = policy()
    assert not hub.public_release(p, "llama")
    for k in p["families"].keys() - {"llama"}:
        assert hub.public_release(p, k)
    p["families"]["llama"] = "public_apache"
    with pytest.raises(ValueError, match="incompatible"):
        hub.public_release(p, "llama")


def test_pinned_control_and_partial_set(tmp_path, monkeypatch):
    api = Hub()
    monkeypatch.setattr(hub, "get_hf_file_metadata", api.signed_out_head)
    cfg = hub.CONFIGS / "gemma-4-12b-it.yaml"
    control = yaml.safe_load(cfg.read_text())["controls"][0]
    source = tmp_path / "model.safetensors"
    save_file(
        {"layer.weight": torch.tensor([0.5])},
        source,
        metadata={"split": "SECRET-SPLIT"},
    )
    f = NS(
        rfilename=source.name,
        lfs=NS(sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
    )
    monkeypatch.setattr(
        api,
        "model_info",
        lambda *a, **kw: NS(sha=control["revision"], siblings=[f]),
        raising=False,
    )
    args = NS(
        snapshot=tmp_path,
        registry=tmp_path / "registry",
        scratch=tmp_path,
        student=cfg,
        control=control["model_id"],
    )
    hub.control(args, policy(), api)
    repo = api.repos[api.promotions[0]]
    assert set(repo.files) == {"LICENSE", "weights-00001.safetensors"}
    assert b"SECRET-SPLIT" not in repo.files["weights-00001.safetensors"]
    f.rfilename = "model-00001-of-00002.safetensors"
    with pytest.raises(ValueError, match="missing one or more"):
        hub.control(args, policy(), api)


@pytest.mark.parametrize("kind", ["sft", "rl"])
def test_production_launcher_retries_only_the_observer(
    tmp_path, monkeypatch, capsys, kind
):
    from unittest.mock import MagicMock

    popen = MagicMock()
    popen.return_value.__enter__.return_value.wait.return_value = 1
    run = MagicMock()
    monkeypatch.setattr(hub.subprocess, "Popen", popen)
    monkeypatch.setattr(hub.subprocess, "run", run)
    monkeypatch.setattr(hub.time, "monotonic", iter([7.0, 67.0, 70.0]).__next__)
    monkeypatch.setattr(
        hub, "read_posttrain_recipe", lambda _: NS(stages=[{"kind": kind}])
    )
    args = NS(
        registry=tmp_path / "registry",
        scratch=tmp_path,
        recipe=tmp_path / "bound.yaml",
        run=tmp_path / "training",
        gpus=8,
        optimizer_placement="hybrid",
        resume=True,
        sft_cache=tmp_path / "cache",
    )
    hub.train(args)
    assert json.loads(capsys.readouterr().out) == {
        "event": "training_and_uploads_complete",
        "training_seconds": 60.0,
        "final_upload_tail_seconds": 3.0,
        "wall_seconds": 63.0,
    }
    observer = popen.call_args.args[0]
    assert observer[-1] == "--watch"
    assert len(run.call_args_list) == 2
    trainer, retry = [c.args[0] for c in run.call_args_list]
    assert (
        trainer[2] == "torch.distributed.run"
        and trainer[trainer.index("--nproc-per-node") + 1] == "8"
    )
    assert trainer[trainer.index("--backend") + 1] == "zero3" and "--resume" in trainer
    assert ("--stage-weights-only" in trainer) == (kind == "sft")
    assert trainer[trainer.index("--optimizer-placement") + 1] == "hybrid"
    assert trainer[trainer.index("--sft-cache") + 1] == str(args.sft_cache)
    assert retry == observer[:-1]
    assert trainer[trainer.index("--out") + 1] == observer[observer.index("--run") + 1]


def test_observer_publishes_on_each_committed_milestone(tmp_path, payload, monkeypatch):
    api = Hub()
    monkeypatch.setattr(hub, "get_hf_file_metadata", api.signed_out_head)
    base = tmp_path / "base"
    base.mkdir()
    write_json(base / "config.json", {"model_type": "gpt_oss"})
    native = NS(
        digest="private-digest",
        model={"checkpoint": str(base), "lora": None},
        stages=[{"name": "stage", "export_at": [2]}],
    )
    monkeypatch.setattr(hub, "read_posttrain_recipe", lambda _: native)
    monkeypatch.setattr(hub, "trained_shards", lambda *_: export_shards(*payload))
    args = NS(
        recipe=tmp_path / "native.yaml",
        run=tmp_path / "run",
        registry=tmp_path / "ids",
        scratch=tmp_path,
        watch=True,
    )
    args.run.mkdir()
    pointer = args.run / "resume-zero3.json"
    mid = "intermediate-checkpoints/stage/step-000002"
    state = {
        "contract": {
            "recipe": native.digest,
            "base": {"config.json": hub.checksum(base / "config.json")},
        },
        "exports": {},
        "report": {"intermediate_exports": {}},
        "stage": 0,
    }
    phases = []

    def advance(_seconds):
        phases.append(len(api.promotions))
        if len(phases) == 1:
            # Initial optimizer checkpoint, with no retained model.
            write_json(pointer, state)
        elif len(phases) == 2:
            state["report"]["intermediate_exports"][mid] = "fp-mid"
            write_json(pointer, state)
        elif len(phases) == 3:
            state.update(stage=1, exports={"stage": "fp-final"})
            write_json(pointer, state)
        else:
            pytest.fail("Observer did not exit after the final export")

    monkeypatch.setattr(hub.time, "sleep", advance)
    hub.watch(args, policy(), api)
    assert phases == [0, 0, 1]
    assert len(set(api.promotions)) == 2
    hub.watch(args, policy(), api)
    assert len(api.promotions) == 2
    state["contract"]["base"]["config.json"] = "changed"
    write_json(pointer, state)
    with pytest.raises(ValueError, match="Initializer configuration"):
        hub.watch(args, policy(), api)


def test_reuse_only_exact_validated_weight_headers(tmp_path):
    from genealogy_artifacts.checkpoint_payload import write_payload

    source = tmp_path / "internal-stage-name.safetensors"
    scratch = tmp_path / "staging"
    scratch.mkdir()
    value = torch.arange(24, dtype=torch.float32)
    save_file({"weight": value}, source)
    schema = {source: {"weight": ("F32", [24])}}
    assert write_payload(schema, scratch, reuse_validated=True) == [source]
    assert not list(scratch.iterdir())

    # The safetensors parser ignores this unrecognized tensor field.
    raw = source.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = raw[8 : 8 + length].rstrip()
    disguised = header.replace(b'"dtype"', b'"note":"SECRET","dtype"')
    disguised += b" " * (-len(disguised) % 8)
    source.write_bytes(
        len(disguised).to_bytes(8, "little") + disguised + raw[8 + length :]
    )
    paths = write_payload(schema, scratch, reuse_validated=True)
    assert paths == [scratch / "weights-00001.safetensors"]
    assert b"SECRET" not in paths[0].read_bytes()
    with safe_open(paths[0], framework="pt") as tensors:
        torch.testing.assert_close(tensors.get_tensor("weight"), value)
