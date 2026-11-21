import copy
import json
import os
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Apertus1p5Config,
    Apertus1p5TextConfig,
    Apertus1p5TextForCausalLM,
    Apertus1p5VisionTokenizerConfig,
    PreTrainedTokenizerFast,
)
from transformers.models.apertus1p5.modeling_apertus1p5 import (
    Apertus1p5ForConditionalGeneration,
)
from transformers.models.wavtokenizer.configuration_wavtokenizer import (
    WavTokenizerConfig,
)

from genealogy_artifacts.frozen import account, checked_dataset, freeze, frozen_rows
from genealogy_artifacts.models import (
    export_blind,
    extract_text,
    load_text,
    public_files,
    save_streamed_delivery_weights,
    source_parity,
)
from genealogy_artifacts.packing import packed_rows
from genealogy_artifacts.prompts import (
    adapt,
    family_split,
    manifest_metadata,
    read_manifest,
    request_row,
    write_manifest,
)
from genealogy_artifacts.qualification import (
    check_restart,
    packed_parity,
    verify_training_schedule,
)
from genealogy_artifacts.recipe import (
    checksum,
    identity,
    read_json,
    read_recipe,
    require_approval,
    review,
    write_json,
)
from genealogy_artifacts.responses import (
    claim,
    independent_response,
    lookup,
    response_store,
    save_response,
)
from genealogy_artifacts.tokenization import load_tokenizer
from genealogy_artifacts.training import run_training

RECIPE = Path(__file__).resolve().parents[1] / "configs" / "cohort-v1.yaml"


@pytest.fixture
def config():
    config, digest = read_recipe(RECIPE)
    config = copy.deepcopy(config)
    config.pop("shared_family_groups")
    config["student"]["tokenizer_revision"] = "fixture"
    config["student"].pop("tokenizer_sha256")
    config["recipes"] = {
        name: {
            "response_format": "final_only",
            "context": 12,
            "verification": "source_answer",
            "supervised_tokens": 17,
            "candidate_prompts": 12,
            "split": split,
            "matched": "fixture",
            "mix": [["math", teacher, 100]],
        }
        for name, split, teacher in [
            ("dev", "development", "independent"),
            ("dev-teacher", "development", "mistral"),
            ("dev-reuse", "development", "mistral"),
            ("held", "held_out", "mistral"),
        ]
    }
    return config, digest


@pytest.fixture
def tokenizer(tmp_path):
    words = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "[U]": 3, "[A]": 4, "5": 5}
    backend = Tokenizer(WordLevel(words, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        additional_special_tokens=["[U]", "[A]"],
    )
    tok.chat_template = (
        "{{ bos_token }}{% for m in messages %}"
        "{{ '[U]' if m.role == 'user' else '[A]' }}{{ m.content }}"
        "{% if m.role == 'assistant' %}{{ eos_token }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}[A]{% endif %}"
    )
    tok.save_pretrained(tmp_path / "tokens" / "fixture")
    cache = tmp_path / "tokens" / "fixture"
    if not (cache / "special_tokens_map.json").exists():
        (cache / "special_tokens_map.json").write_text("{}")
    return load_tokenizer("fixture", tmp_path / "tokens")


def fixtures(cfg, name):
    recipe = cfg["recipes"][name]
    domain, teacher, _ = recipe["mix"][0]
    for index in range(200):
        prompt = adapt(
            cfg["sources"][domain],
            {"question": f"a b c {index}", "answer": "because #### 5"},
            index,
        )
        if family_split(prompt["family_id"], cfg["split"]) == recipe["split"]:
            yield request_row(cfg, recipe, domain, teacher, prompt)


def test_manifest_split_matches_prompt_families(monkeypatch, tmp_path, config):
    cfg, digest = config

    def pool(source, partition, split, require_reasoning):
        for index in range(200):
            row = adapt(
                source, {"question": f"Question {index}", "answer": "#### 5"}, index
            )
            if family_split(row["family_id"], partition) == split:
                yield row

    monkeypatch.setattr("genealogy_artifacts.prompts.prompt_pool", pool)
    families = {}
    for name in ("dev", "dev-teacher", "held"):
        path = tmp_path / name
        write_manifest(cfg, digest, name, path)
        metadata = manifest_metadata(path, digest)
        families[name] = {r["family_id"] for r in read_manifest(cfg, path, metadata)}
        assert len(families[name]) == 12
    assert families["dev"] == families["dev-teacher"]
    assert families["dev"].isdisjoint(families["held"])
    with (tmp_path / "held" / "prompts.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        manifest_metadata(tmp_path / "held", digest)
    with pytest.raises(ValueError, match="user-approved"):
        require_approval(digest, "old-digest")
    assert digest in review(cfg, digest)


def make_dataset(tmp_path, config, tokenizer, name):
    cfg, digest = config
    tok, hashes = tokenizer
    rows = list(fixtures(cfg, name))[:12]
    path = tmp_path / name
    route = cfg["teachers"]["mistral"]
    with closing(response_store(tmp_path / "responses.sqlite")) as db:
        for row in rows:
            record = independent_response(row, cfg)
            if row["teacher"] != "independent":
                record.update(
                    actual_model=route["model"],
                    actual_provider=route["provider_name"],
                    generation={
                        "parameters": route["parameters"],
                        "provider_route": route["provider"],
                        "endpoint": route["endpoint"],
                    },
                )
                if claim(db, row["request_id"]):
                    assert not claim(db, row["request_id"])
                    save_response(db, row, record, expected_state="in_flight")
                assert lookup(db, row) == record
            save_response(db, row, record)
        freeze(
            cfg,
            {"recipe": name, "recipe_sha256": digest, "split": rows[0]["split"]},
            rows,
            db,
            tok,
            hashes,
            path,
            3,
        )
    return path


def test_response_resume_frozen_sharding_and_reuse(tmp_path, config, tokenizer):
    first = make_dataset(tmp_path, config, tokenizer, "dev-teacher")
    second = make_dataset(tmp_path, config, tokenizer, "dev-reuse")
    checked = checked_dataset(first)
    rows = list(frozen_rows(first, checked))
    compact = list(packed_rows(first, checked))
    for packed, source in zip(compact, rows, strict=True):
        assert packed["request_id"] == source["request_id"]
        assert packed["supervised_tokens"] == source["supervised_tokens"]
        for field in ("input_ids", "labels"):
            tokens = packed[field]
            assert not tokens.flags.writeable and tokens.dtype.name == "int32"
            assert tokens.tolist() == source[field]
    assert len(rows) == len({r["request_id"] for r in rows}) == 9
    assert len(checked["shards"]) == 3
    assert checked["cells"][0]["realized_assistant_tokens"] == 17
    assert rows[-1]["supervised_tokens"] == 1
    assert rows[-1]["assistant_tokens"] == 2
    tally = account([first, second], ":memory:")
    assert tally["total_student_supervised_exposure"] == {
        "mistralai/mistral-medium-3-5": 34
    }
    assert tally["unique_selected_teacher_output"] == {
        "mistralai/mistral-medium-3-5": {"examples": 9, "assistant_tokens": 18},
    }
    with (first / checked["shards"][0]["file"]).open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checksum mismatch"):
        checked_dataset(first)


def tiny_text():
    return Apertus1p5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        output_vocab_size=16,
    )


def test_torch_varlen_adapter_matches_eager_apertus(tmp_path, monkeypatch):
    from torch.nn.attention import varlen

    from genealogy_artifacts.packing import collate
    from genealogy_artifacts.qualification import qualification_recomputation

    def packed_sdpa(query, key, value, cu_q, cu_k, max_q, max_k, **options):
        assert options["window_size"] == (-1, 0) and options["enable_gqa"]
        assert cu_q.tolist() == cu_k.tolist() == [0, 3, 7]
        assert max_q == max_k == 4
        return torch.cat(
            [
                torch.nn.functional.scaled_dot_product_attention(
                    query[start:end].transpose(0, 1),
                    key[start:end].transpose(0, 1),
                    value[start:end].transpose(0, 1),
                    is_causal=True,
                    scale=options["scale"],
                    enable_gqa=True,
                ).transpose(0, 1)
                for start, end in ((0, 3), (3, 7))
            ]
        )

    monkeypatch.setattr(varlen, "varlen_attn", packed_sdpa)
    Apertus1p5TextForCausalLM(tiny_text()).save_pretrained(tmp_path)
    rows = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "supervised_tokens": 2},
        {"input_ids": [2, 4, 5, 6], "labels": [-100, 4, 5, 6], "supervised_tokens": 3},
    ]
    output = []
    for backend in ("eager", "torch_varlen"):
        model = load_text(tmp_path, attn_implementation=backend)
        with qualification_recomputation(model.eval(), True, scope="layer", interval=2):
            assert model.is_gradient_checkpointing
            flags = [layer.gradient_checkpointing for layer in model.base_model.layers]
            assert flags == [True, False]
            result = model(**collate(rows, "cpu", backend), use_cache=False)
            result.loss.backward()
        assert not model.is_gradient_checkpointing
        assert not any(layer.training for layer in model.base_model.layers)
        output.append((result.logits, [p.grad for p in model.parameters()]))
    torch.testing.assert_close(*[result[0] for result in output])
    for first, second in zip(output[0][1], output[1][1], strict=True):
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-4)
    parity = packed_parity(
        model,
        rows,
        "torch_varlen",
        torch.device("cpu"),
        3,
        False,
        True,
        checkpoint_scope="layer",
        checkpoint_interval=2,
    )
    assert parity["reference_attention"] == "eager"
    assert model.config._attn_implementation == "torch_varlen"


def test_extract_exact_source_logits_and_blind_exports(tmp_path, config, tokenizer):
    cfg, digest = config
    tok, _ = tokenizer
    source = tmp_path / "source"
    text = tmp_path / "text"
    upstream = Apertus1p5ForConditionalGeneration(
        Apertus1p5Config(
            text_config=tiny_text(),
            vision_config=Apertus1p5VisionTokenizerConfig(
                base_channels=32,
                channel_multiplier=[1],
                latent_channels=32,
                codebook_size=8,
            ),
            audio_config=WavTokenizerConfig(codebook_size=8),
            image_token_id=8,
            audio_token_id=9,
            image_token_offset=32,
            audio_token_offset=40,
        )
    )
    upstream.save_pretrained(source)
    extract_text(source, text, tok)
    source_weights = {
        key: "model.safetensors"
        for key in upstream.state_dict()
        if key.startswith("model.language_model.") or key == "lm_head.weight"
    }
    source_weights["model.vision_tokenizer.encoder.old.weight"] = "vision.safetensors"
    write_json(source / "model.safetensors.index.json", {"weight_map": source_weights})
    result = source_parity(source, text, tok, "cpu")
    assert result["max_absolute_logit_difference"] == 0
    held = make_dataset(tmp_path, config, tokenizer, "held")
    dev = make_dataset(tmp_path, config, tokenizer, "dev")
    delivery, registry = tmp_path / "delivery", tmp_path / "private"
    paths = {}
    for name, dataset in (("dev", dev), ("held", held)):
        paths[name] = export_blind(
            cfg, digest, name, text, checked_dataset(dataset), delivery, registry
        )
        assert paths[name] == export_blind(
            cfg,
            digest,
            name,
            text,
            checked_dataset(dataset),
            delivery,
            registry,
        )
        assert sorted(p.name for p in paths[name].iterdir()) == sorted(
            p.name for p in paths["dev"].iterdir()
        )
        assert type(load_text(paths[name])) is Apertus1p5TextForCausalLM
    assert "model_ancestry" in read_json(paths["dev"] / "config.json")
    assert "model_ancestry" not in read_json(paths["held"] / "config.json")
    assert read_json(registry / "held-out-answers.json")[paths["held"].name][
        "teacher_weights"
    ] == [1.0]
    expected_signature = identity(
        [(file.name, checksum(file)) for file in public_files(text)]
    )
    registered = read_json(registry / "exports.json")
    assert all(
        entry["signature"] == expected_signature for entry in registered.values()
    )
    shard = next(
        file.name for file in public_files(text) if file.suffix == ".safetensors"
    )
    (paths["held"] / shard).write_bytes(b"corrupt test export")
    with pytest.raises(ValueError, match="blind export differs"):
        export_blind(
            cfg, digest, "held", text, checked_dataset(held), delivery, registry
        )
    assert read_json(registry / "exports.json") == registered


def test_direct_load_verifies_copied_checkpoint_bytes(tmp_path, config, tokenizer):
    pytest.importorskip("deepspeed")
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    from genealogy_artifacts.models import (
        checkpoint_fingerprint,
        load_zero3_text_partitions,
        prepare_verified_partition_load,
    )

    cfg, _ = config
    path = tmp_path / "text"
    reference = Apertus1p5TextForCausalLM(tiny_text()).to(torch.bfloat16)
    reference.save_pretrained(path, max_shard_size=2048)
    tokenizer[0].save_pretrained(path)
    hashes = {file.name: checksum(file) for file in public_files(path)}
    write_json(path / "source.json", {"student": cfg["student"], "files": hashes})
    fingerprint, shards = prepare_verified_partition_load(path, cfg)
    assert fingerprint == checkpoint_fingerprint(path, cfg, official=True)
    assert len(shards) > 1

    target = Apertus1p5TextForCausalLM(tiny_text()).to(torch.bfloat16)
    for param in target.parameters():
        param.ds_shape = param.shape
        param.ds_tensor = torch.empty_like(param).view(-1)
        param.ds_status = ZeroParamStatus.AVAILABLE
    load_zero3_text_partitions(target, path, expected_shard_hashes=shards)
    for parameter, expected in zip(
        target.parameters(), reference.parameters(), strict=True
    ):
        assert torch.equal(parameter, expected)
        assert torch.equal(parameter.ds_tensor, expected.view(-1))

    with (path / next(iter(shards))).open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        old_byte = stream.read(1)
        stream.seek(-1, os.SEEK_END)
        stream.write(bytes([old_byte[0] ^ 1]))
    with pytest.raises(ValueError, match="Extracted text checkpoint checksum differs"):
        load_zero3_text_partitions(target, path, expected_shard_hashes=shards)


@pytest.mark.parametrize("shard_bytes", [1024, 2**30])
def test_streamed_delivery_reloads_exact_text_weights(tmp_path, tokenizer, shard_bytes):
    model = Apertus1p5TextForCausalLM(tiny_text()).to(torch.bfloat16)
    expected = model.state_dict()
    save_streamed_delivery_weights(
        model,
        tokenizer[0],
        tmp_path,
        iter(expected.items()),
        shard_bytes=shard_bytes,
    )
    assert (tmp_path / "model.safetensors.index.json").exists() == (shard_bytes == 1024)
    actual = load_text(tmp_path, dtype=torch.bfloat16).state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


def test_base_export_links_only_disposable_weights(
    tmp_path, config, tokenizer, monkeypatch
):
    from genealogy_artifacts import models
    from genealogy_artifacts.distill import export_command

    cfg, digest = config
    cfg["recipes"]["base"] = {"split": "development", "mix": []}
    text = tmp_path / "text"
    model = Apertus1p5TextForCausalLM(tiny_text()).to(torch.bfloat16)
    model.save_pretrained(text)
    tokenizer[0].save_pretrained(text)
    fingerprints = {file.name: checksum(file) for file in public_files(text)}
    write_json(text / "source.json", {"student": cfg["student"], "files": fingerprints})

    original_link = models.os.link
    linked = {}

    def track_link(source, destination):
        assert source.parent != text and source.suffix == ".safetensors"
        linked[source] = source.stat().st_ino
        original_link(source, destination)

    monkeypatch.setattr(models.os, "link", track_link)
    args = SimpleNamespace(
        recipe="base",
        text_checkpoint=text,
        data=None,
        run=None,
        delivery=tmp_path / "delivery",
        registry=tmp_path / "private",
    )
    delivered = export_command(args, cfg, digest)
    (temporary,) = linked
    assert not temporary.parent.exists()
    assert (delivered / temporary.name).stat().st_ino == linked[temporary]
    assert type(load_text(delivered)) is Apertus1p5TextForCausalLM
    assert export_command(args, cfg, digest) == delivered
    assert fingerprints == {file.name: checksum(file) for file in public_files(text)}


def test_local_zero3_subgroup_inherits_the_saved_optimizer_layout():
    from genealogy_artifacts.training import local_zero3_subgroup

    args = SimpleNamespace(backend="zero3-local", local_zero3_subgroup_elements=50)
    assert local_zero3_subgroup(args, None) == 50
    args.local_zero3_subgroup_elements = None
    assert local_zero3_subgroup(args, {}) is None
    contract = {"local_zero3_subgroup_elements": 50}
    assert local_zero3_subgroup(args, contract) == 50
    args.local_zero3_subgroup_elements = 100
    with pytest.raises(ValueError, match="subgroup size on resume"):
        local_zero3_subgroup(args, contract)
    args.backend = "zero2-local"
    with pytest.raises(ValueError, match="requires zero3-local"):
        local_zero3_subgroup(args, None)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_checkpoint_input_offload_preserves_gradients(monkeypatch, device):
    from functools import partial

    from torch.utils.checkpoint import checkpoint

    from genealogy_artifacts.training import checkpoint_inputs_on_cpu

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    saved = []
    save_on_cpu = torch.autograd.graph.save_on_cpu

    def record_offload(pin_memory):
        hooks = save_on_cpu(pin_memory=pin_memory)

        def pack(tensor):
            packed = hooks.pack_hook(tensor)
            assert packed[1].device.type == "cpu"
            if tensor.is_cuda:
                assert packed[1].is_pinned()
            saved.append(tensor.shape)
            return packed

        return torch.autograd.graph.saved_tensors_hooks(pack, hooks.unpack_hook)

    def function(tensor):
        return tensor.sin().square()

    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", record_offload)
    baseline = torch.arange(33, device=device, dtype=torch.float32).requires_grad_()
    candidate = baseline.detach().clone().requires_grad_()
    ordinary = function(baseline)
    offloaded = checkpoint_inputs_on_cpu(
        partial(checkpoint, use_reentrant=False), function, candidate
    )
    assert torch.equal(ordinary, offloaded)
    ordinary.sum().backward()
    offloaded.sum().backward()
    assert saved == [candidate.shape]
    assert torch.equal(baseline.grad, candidate.grad)


def test_weight_digest_binds_metadata_and_exact_bf16_bytes():
    from genealogy_artifacts.training import digest_cpu_state

    negative_zero = torch.tensor([-32768], dtype=torch.int16).view(torch.bfloat16)
    positive_zero = torch.zeros(1, dtype=torch.bfloat16)
    scalar = torch.tensor(5)
    state = {"zero": negative_zero, "other": scalar}
    digest = digest_cpu_state(state)
    assert digest == digest_cpu_state({"other": scalar, "zero": negative_zero.clone()})
    assert digest != digest_cpu_state({**state, "zero": positive_zero})
    assert digest != digest_cpu_state({**state, "zero": negative_zero.reshape(1, 1)})
    assert digest != digest_cpu_state(
        {**state, "zero": negative_zero.view(torch.int16)}
    )


def test_zero3_checkpoint_releases_and_rebinds_shared_gradients(monkeypatch):
    from genealogy_artifacts.training import (
        release_shared_zero3_gradients,
        suspend_shared_zero3_gradients,
    )

    old = torch.ones(5, dtype=torch.bfloat16)
    masters = [torch.nn.Parameter(old[:2]), torch.nn.Parameter(old[2:])]
    shards = [
        SimpleNamespace(ds_id=4, partition_numel=lambda: 2),
        SimpleNamespace(ds_id=9, partition_numel=lambda: 3),
    ]
    views = {4: old[:2], 9: old[2:]}
    for master, view in zip(masters, views.values(), strict=True):
        master.grad = view
    engine = SimpleNamespace(
        micro_step_id=0,
        grad_partitions_flat_buffer=old,
        grad_partitions_flat_buffers={old.dtype: old},
        fp32_partitioned_groups_flat=masters,
        fp16_groups=[shards[:1], shards[1:]],
        _DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition=views,
    )
    zeros = torch.zeros
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr(
        torch, "zeros", lambda *args, pin_memory, **kwargs: zeros(*args, **kwargs)
    )

    with suspend_shared_zero3_gradients(engine):
        assert not views and not engine.grad_partitions_flat_buffers
        assert engine.grad_partitions_flat_buffer is None
        assert all(master.grad is None for master in masters)
    assert torch.count_nonzero(engine.grad_partitions_flat_buffer) == 0
    for master, view in zip(masters, views.values(), strict=True):
        assert master.grad.data_ptr() == view.data_ptr()
        assert master.grad.untyped_storage().data_ptr() == (
            engine.grad_partitions_flat_buffer.untyped_storage().data_ptr()
        )
    release_shared_zero3_gradients(engine)
    assert engine.grad_partitions_flat_buffer is None
    assert not views and not engine.grad_partitions_flat_buffers
    assert all(master.grad is None for master in masters)


def test_local_optimizer_load_keeps_the_checkpoint_immutable(tmp_path):
    from genealogy_artifacts.training import load_local_optimizer_checkpoint

    modern = tmp_path / "rank_0_optim_states.pt"
    legacy = tmp_path / "rank_1_optim_states.pt"
    state = {"moment": torch.arange(16, dtype=torch.float32)}
    torch.save(state, modern)
    torch.save(state, legacy, _use_new_zipfile_serialization=False)
    called = []

    def load(path, map_location=None):
        called.append(path)
        return torch.load(path, map_location=map_location, weights_only=False)

    before = checksum(modern)
    mapped = load_local_optimizer_checkpoint(load, modern, map_location="cpu")
    torch.testing.assert_close(mapped["moment"], state["moment"])
    mapped["moment"].add_(5)
    assert checksum(modern) == before
    assert called == []
    loaded = load_local_optimizer_checkpoint(load, legacy, map_location="cpu")
    torch.testing.assert_close(loaded["moment"], state["moment"])
    assert called == [legacy]


def test_file_backed_adam_preserves_saved_moments_and_step(tmp_path):
    from genealogy_artifacts.adam_moments import FileBackedAdamMoments

    parameter = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    resident = torch.nn.Parameter(torch.zeros_like(parameter))
    optimizer = torch.optim.Optimizer([parameter, resident], {})
    store = FileBackedAdamMoments(optimizer, tmp_path, max_bytes=64)
    saved_avg = torch.arange(16, dtype=torch.bfloat16)
    saved_sq = saved_avg.square()
    optimizer.state[parameter].update(step=4, exp_avg=saved_avg, exp_avg_sq=saved_sq)

    store.map_restored(optimizer, [parameter, resident])
    state = optimizer.state[parameter]
    assert store.bytes == 64
    assert parameter.grad is None
    assert state["step"] == 4
    assert torch.equal(state["exp_avg"], saved_avg)
    assert torch.equal(state["exp_avg_sq"], saved_sq)
    parameter.grad = torch.zeros_like(parameter)
    resident.grad = torch.zeros_like(resident)
    state["exp_avg"].add_(1)
    store.release(optimizer, (), {})
    store.prepare(optimizer, (), {})

    assert store.bytes == 64
    assert torch.equal(state["exp_avg"], saved_avg + 1)
    assert torch.equal(state["exp_avg_sq"], saved_sq)
    assert resident not in optimizer.state
    store.close(optimizer)
    assert state == {"step": 4}
    assert not list(tmp_path.iterdir())


def test_local_zero3_cache_restores_native_settings_on_resume():
    from genealogy_artifacts.training import local_zero3_cache

    args = SimpleNamespace(
        backend="zero3-local",
        local_zero3_prefetch_elements=0,
        local_zero3_live_elements=125_000_000,
        local_zero3_reuse_elements=250_000_000,
        local_zero3_persist_param_elements=125_000_000,
        local_zero3_persist_total_elements=1_000_000_000,
    )
    expected = {
        "stage3_prefetch_bucket_size": 0,
        "stage3_max_live_parameters": 125_000_000,
        "stage3_max_reuse_distance": 250_000_000,
        "stage3_param_persistence_threshold": 125_000_000,
        "stage3_model_persistence_threshold": 1_000_000_000,
    }
    assert local_zero3_cache(args) == expected
    args.local_zero3_prefetch_elements = None
    saved = {"local_zero3_parameter_cache": expected}
    assert local_zero3_cache(args, saved) == expected
    with pytest.raises(ValueError, match="Cannot change.*on resume"):
        local_zero3_cache(args, {})
    args.local_zero3_live_elements = None
    args.local_zero3_reuse_elements = 1_000_000_000
    args.local_zero3_persist_param_elements = 100_000
    args.local_zero3_persist_total_elements = None
    assert local_zero3_cache(args, {}) == {}
    args.local_zero3_persist_total_elements = 500_000_000
    with pytest.raises(ValueError, match="Cannot change --local-zero3-persist-total"):
        local_zero3_cache(args, {})
    args.local_zero3_reuse_elements = -1
    with pytest.raises(ValueError, match="must be nonnegative"):
        local_zero3_cache(args)
    args.backend = "zero2-local"
    with pytest.raises(ValueError, match="requires zero3-local"):
        local_zero3_cache(args)


def test_skipped_optimizer_update_does_not_advance_scheduler():
    from genealogy_artifacts.packing import PackedData
    from genealogy_artifacts.training import optimizer_step

    data = PackedData(
        [{"input_ids": [1, 2], "labels": [-100, 2], "supervised_tokens": 1}],
        [[0]],
        "fixture",
    )
    accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        num_processes=1,
        accumulate=lambda model: nullcontext(),
        backward=lambda loss: loss.backward(),
        sync_gradients=True,
    )

    def model(**kwargs):
        return SimpleNamespace(loss=torch.tensor(1.0, requires_grad=True))

    optimizer = SimpleNamespace(step=lambda: None, step_was_skipped=True)
    scheduler = SimpleNamespace(step=lambda: pytest.fail("Scheduler advanced"))
    args = SimpleNamespace(
        backend="zero3-local",
        accumulation=1,
        micro_batch_packs=1,
        attention="eager",
        loss="dense",
    )
    with pytest.raises(RuntimeError, match="Optimizer update skipped at step 1"):
        optimizer_step(accelerator, model, optimizer, scheduler, data, 0, args, 1, 1)


@pytest.mark.parametrize(
    ("scope", "interval"),
    [
        (None, 2),
        ("xielu", 2),
        ("mlp", 2),
        ("mlp-up", 2),
        ("attention", 2),
        ("attention+mlp-up", 2),
        ("layer+attention", -2),
        (None, -3),
        ("mlp", -3),
    ],
)
def test_accelerate_restart_preserves_position_and_weights(
    tmp_path, config, tokenizer, scope, interval
):
    cfg, digest = config
    tok, _ = tokenizer
    text = tmp_path / "text"
    training_config = tiny_text()
    if interval < 0:
        training_config.num_hidden_layers = 3
    training_config.attention_dropout = 0.15
    Apertus1p5TextForCausalLM(training_config).save_pretrained(text)
    tok.save_pretrained(text)
    dataset = make_dataset(tmp_path, config, tokenizer, "dev")
    rows = list(frozen_rows(dataset, checked_dataset(dataset)))
    model = load_text(text, attn_implementation="eager")
    parity = packed_parity(
        model, rows[:2], "eager", torch.device("cpu"), 3, False, True
    )
    streamed = packed_parity(
        model,
        rows[:2],
        "eager",
        torch.device("cpu"),
        3,
        False,
        True,
        stream_grads=True,
        checkpoint_scope=scope,
        checkpoint_interval=interval,
    )
    assert streamed["unpacked_loss"] == parity["unpacked_loss"]
    for path, result in streamed["paths"].items():
        assert result["loss"] == parity["paths"][path]["loss"]
        assert result["max_gradient_sample_abs_diff"] < 1e-5
    args = SimpleNamespace(
        backend="cpu",
        recipe="dev",
        seed=42,
        text_checkpoint=text,
        data=dataset,
        tokenizer_cache=tmp_path / "tokens",
        attention=None,
        xielu="reference",
        loss="chunked",
        chunk_size=3,
        gradient_checkpointing=False,
        gradient_checkpointing_interval=interval,
        gradient_checkpointing_scope=scope,
        eval_data=None,
        micro_batch_packs=1,
        accumulation=2,
        epochs=1,
        steps=3,
        peak_tflops=1,
        checkpoint_every=2,
        eval_every=2,
        learning_rate=2e-5,
        stop_after=None,
        resume=None,
        out=tmp_path / "reference",
    )
    torch.set_num_threads(1)
    run_training(args, cfg, digest)
    original = read_json(args.out / "run.json")
    assert original["dataset_sha256"] == checksum(dataset / "dataset.json")
    verify_training_schedule(original, dataset)
    legacy = {key: value for key, value in original.items() if key != "packing"}
    verify_training_schedule(legacy, dataset)
    history = [dict(original["history"][0], input_tokens=999), *original["history"][1:]]
    with pytest.raises(ValueError, match="Optimizer step 1 disagrees"):
        verify_training_schedule(dict(original, history=history), dataset)
    assert original["contract"]["attention"] == "eager"
    assert original["runtime"]["torch_num_threads"] == 1
    assert original["contract"]["gradient_checkpointing"] is True
    assert original["contract"]["gradient_checkpointing_interval"] == interval
    assert original["contract"].get("gradient_checkpointing_scope") == scope
    timings = original["training_phase_seconds"]
    assert [row["step"] for row in timings] == [1, 2, 3]
    assert all(row["seconds"]["distill.forward"] > 0 for row in timings)
    assert all(
        0 < row["seconds"]["distill.first_forward"] <= row["seconds"]["distill.forward"]
        for row in timings
    )
    cut = args.out / "checkpoint-000002"
    assert read_json(cut / "position.json")["next_request_id"] in {
        r["request_id"] for r in rows
    }
    args.out = tmp_path / "resume"
    args.resume = cut
    args.profile_step = 3
    single_microbatch = scope == "mlp" and interval == -3
    if single_microbatch:
        args.profile_microbatch = 2
    run_training(args, cfg, digest)
    resumed = read_json(args.out / "run.json")
    restart = check_restart(original, resumed)
    assert restart["status"] == "passed" and restart["run_sha256"] == identity(original)
    with pytest.raises(ValueError, match="same contract"):
        check_restart(original, dict(resumed, dataset_sha256="another-dataset"))
    assert resumed["profiled_step"] == 3
    assert resumed["training_phase_seconds"] == []
    wall = resumed["wall_seconds"]
    assert len(resumed["training_step_seconds"]) == 1
    assert resumed["training_step_seconds"][0] == wall["training"]
    assert wall["total"] == pytest.approx(
        sum(
            wall[phase]
            for phase in (
                "setup",
                "training",
                "evaluation",
                "checkpointing",
                "loop_overhead",
                "export_and_finalization",
            )
        )
    )
    label = "trace-step-000003"
    if single_microbatch:
        assert resumed["profiled_microbatch"] == 2
        label += "-microbatch-0002"
    trace = read_json(args.out / f"{label}-rank-00.json")
    spans = [
        event.get("name") for event in trace["traceEvents"] if event.get("ph") == "X"
    ]
    expected_phases = {
        "distill.pack_and_transfer",
        "distill.forward",
        "distill.backward",
        "distill.optimizer_and_scheduler",
    }
    outside_microbatch = {"distill.batch_statistics", "distill.loss_reduce_and_sync"}
    assert expected_phases <= set(spans)
    if single_microbatch:
        assert all(spans.count(phase) == 1 for phase in expected_phases)
        assert not outside_microbatch.intersection(spans)
        assert "distill.first_forward" not in spans
    else:
        assert outside_microbatch <= set(spans)
    actual = load_text(args.out / "weights").state_dict()
    expected = load_text(tmp_path / "reference" / "weights").state_dict()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


def test_synthetic_training_is_separate_from_cohort_approval(monkeypatch):
    import sys

    from genealogy_artifacts import distill, training
    from genealogy_artifacts.packing import synthetic_packs

    train = [
        "distill",
        "--recipes",
        str(RECIPE),
        "train",
        "--backend",
        "zero3-local",
        "--text-checkpoint",
        "pinned",
        "--out",
        "scratch",
    ]
    calls = []
    monkeypatch.setattr(
        training, "run_training", lambda args, *unused: calls.append(args)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [*train, "--synthetic-packs", "2", "--synthetic-length-profile", "mixed"],
    )
    distill.main()
    assert calls[0].synthetic_packs == 2 and calls[0].data is None
    assert calls[0].synthetic_length_profile == "mixed"
    monkeypatch.setattr(
        sys, "argv", [*train, "--recipe", "held-independent", "--data", "frozen"]
    )
    with pytest.raises(SystemExit) as failed:
        distill.main()
    assert failed.value.code == 1
    monkeypatch.setattr(
        sys, "argv", [*train, "--synthetic-packs", "2", "--data", "frozen"]
    )
    with pytest.raises(SystemExit) as failed:
        distill.main()
    assert failed.value.code == 1 and len(calls) == 1

    a, b = (synthetic_packs(2, 42, 131072) for _ in range(2))
    assert a.digest == b.digest and a.packs == b.packs
    assert a.statistics(0, 2)["input_tokens"] == 8064
    for left, right in zip(a.rows, b.rows, strict=True):
        assert (left["input_ids"] == right["input_ids"]).all()
        assert (left["labels"] == right["labels"]).all()
        assert left["labels"][0] == -100
    mixed = synthetic_packs(2, 42, 131072, "mixed")
    assert mixed.digest == synthetic_packs(2, 42, 131072, "mixed").digest
    assert mixed.digest != a.digest
    for pack in mixed.packs:
        rows = [mixed.rows[index] for index in pack]
        lengths = [len(row["input_ids"]) for row in rows]
        assert sum(lengths) == 4032
        assert 1280 <= lengths[0] <= 2176
        assert 448 <= lengths[1] <= 1024
        for row in rows:
            targets = row["supervised_tokens"]
            assert (row["labels"][:-targets] == -100).all()
            assert (row["labels"][-targets:] == row["input_ids"][-targets:]).all()


@pytest.mark.parametrize("intermediate_only", [False, True])
def test_full_synthetic_restart_exports_verifiable_weights(
    tmp_path, config, tokenizer, monkeypatch, capsys, intermediate_only
):
    from genealogy_artifacts import training
    from genealogy_artifacts.packing import PackedData
    from genealogy_artifacts.qualification import check_restart_weights

    text = tmp_path / "base"
    Apertus1p5TextForCausalLM(tiny_text()).save_pretrained(text)
    tokenizer[0].save_pretrained(text)
    rows = [
        {
            "request_id": str(token),
            "input_ids": [1, token],
            "labels": [-100, token],
            "supervised_tokens": 1,
        }
        for token in (2, 3)
    ]
    profile = "mixed" if intermediate_only else "short"

    def fixture_packs(count, seed, vocab, length_profile):
        assert length_profile == profile
        return PackedData(rows, [[0], [1]], "synthetic-test")

    monkeypatch.setattr(
        training,
        "synthetic_packs",
        fixture_packs,
    )
    args = SimpleNamespace(
        backend="cpu",
        recipe=None,
        seed=42,
        text_checkpoint=text,
        attention=None,
        xielu="reference",
        loss="chunked",
        chunk_size=3,
        gradient_checkpointing=True,
        eval_data=None,
        micro_batch_packs=1,
        accumulation=1,
        epochs=1,
        steps=2,
        peak_tflops=1,
        checkpoint_every=1,
        eval_every=2,
        learning_rate=1e-3,
        stop_after=None,
        resume=None,
        synthetic_packs=2,
        save_qualification_state=True,
        out=tmp_path / "reference",
        synthetic_length_profile=profile,
        qualification_intermediate_checkpoints=intermediate_only,
        checkpoint_verify_workers=2 if intermediate_only else 1,
    )
    run_training(args, *config)
    reference = args.out
    prefix = "distill.train_step "
    logged = [
        json.loads(line.removeprefix(prefix))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(prefix)
    ]
    assert [event["step"] for event in logged] == [1, 2]
    assert all(
        event["training_seconds"] > 0 and event["useful_mfu"] > 0 for event in logged
    )
    args.resume = reference / "checkpoint-000001"
    args.synthetic_length_profile = "short" if intermediate_only else "mixed"
    with pytest.raises(ValueError, match="Cannot change the synthetic length profile"):
        run_training(args, *config)
    args.synthetic_length_profile = None
    assert read_json(args.resume / "position.json")["next_request_id"] == "3"
    args.out = tmp_path / "resumed"
    run_training(args, *config)
    first, second = (read_json(path / "run.json") for path in (reference, args.out))
    assert (
        second["runtime"]["checkpoint_verify_workers"] == args.checkpoint_verify_workers
    )
    assert check_restart(first, second)["status"] == "passed"
    assert check_restart_weights(reference, args.out) == 0
    assert (reference / "checkpoint-000002").exists() is not intermediate_only
    assert (args.out / "checkpoint-000002").exists() is not intermediate_only
    if intermediate_only:
        args.out = tmp_path / "resumed-live"
        args.qualification_restart_reference = reference
        run_training(args, *config)
        report = read_json(args.out / "restart.json")
        assert report["max_restart_weight_diff"] == 0
        assert report["run_sha256"] == identity(first)
        resumed = read_json(args.out / "run.json")
        assert report["resumed_run_sha256"] == identity(resumed)
        assert not (args.out / "weights").exists()


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_live_restart_uses_same_tolerance_as_saved_exports(tmp_path, prefix):
    from safetensors.torch import save_file

    from genealogy_artifacts.qualification import (
        check_live_restart_weights,
        check_restart_weights,
    )

    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    for directory in (reference, resumed):
        (directory / "weights").mkdir(parents=True)
    key = prefix + "embed_tokens.weight"
    before = {
        key: torch.ones(270, dtype=torch.bfloat16),
        "counter": torch.tensor(0),
    }
    after = {key: value.clone() for key, value in before.items()}
    after[key][-1] = 1.0078125
    save_file(before, reference / "weights" / "model.safetensors")
    save_file(after, resumed / "weights" / "model.safetensors")
    live = {"model.embed_tokens.weight": after[key], "counter": after["counter"]}
    assert (
        check_live_restart_weights(reference, live)
        == check_restart_weights(reference, resumed)
        == 0.0078125
    )
    del live["counter"]
    with pytest.raises(ValueError, match="Unexpected or duplicate restart tensor"):
        check_live_restart_weights(reference, live)
    live["counter"] = torch.tensor(1)
    with pytest.raises(AssertionError, match="counter"):
        check_live_restart_weights(reference, live)
    live["counter"] = before["counter"]
    alternate = (
        "model.embed_tokens.weight"
        if prefix == "model.language_model."
        else "model.language_model.embed_tokens.weight"
    )
    save_file({alternate: before[key]}, reference / "weights" / "model-2.safetensors")
    with pytest.raises(ValueError, match="Unexpected or duplicate restart tensor"):
        check_live_restart_weights(reference, live)


def test_lora_adapter_checkpoint_resume_and_reload(tmp_path, config, tokenizer):
    from safetensors.torch import load_file

    from genealogy_artifacts.lora import adapter_parameters, load_adapter
    from genealogy_artifacts.qualification import check_restart_weights
    from genealogy_artifacts.training import model_work, useful_training_flops

    cfg, digest = config
    tok, _ = tokenizer
    text = tmp_path / "base"
    Apertus1p5TextForCausalLM(tiny_text()).save_pretrained(text)
    tok.save_pretrained(text)
    dataset = make_dataset(tmp_path, config, tokenizer, "dev")
    args = SimpleNamespace(
        backend="cpu",
        method="lora",
        lora_rank=4,
        recipe="dev",
        seed=42,
        text_checkpoint=text,
        data=dataset,
        tokenizer_cache=tmp_path / "tokens",
        attention=None,
        xielu="reference",
        loss="chunked",
        chunk_size=3,
        gradient_checkpointing=True,
        eval_data=None,
        micro_batch_packs=1,
        accumulation=2,
        epochs=1,
        steps=2,
        peak_tflops=1,
        checkpoint_every=1,
        eval_every=2,
        learning_rate=1e-3,
        stop_after=None,
        resume=None,
        out=tmp_path / "continuously-trained",
    )
    run_training(args, cfg, digest)
    original = args.out
    cut = original / "checkpoint-000001"
    assert sorted(p.name for p in cut.glob("*.safetensors")) == [
        "adapter_model.safetensors"
    ]
    args.out, args.resume = tmp_path / "resumed", cut
    args.lora_rank, args.method = None, None
    run_training(args, cfg, digest)
    first = read_json(original / "run.json")
    second = read_json(args.out / "run.json")
    assert check_restart(first, second)["status"] == "passed"
    assert check_restart_weights(original, args.out) == 0
    assert first["frozen_parameter_versions_unchanged"] is True
    expected = load_file(original / "adapter" / "adapter_model.safetensors")
    actual = load_file(args.out / "adapter" / "adapter_model.safetensors")
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    assert any(
        value.count_nonzero() for key, value in actual.items() if key.endswith("lora_B")
    )

    frozen = load_text(text).eval()
    reloaded = load_adapter(load_text(text), args.out / "adapter", text, official=False)
    assert {name for name, p in reloaded.named_parameters() if p.requires_grad} == (
        set(adapter_parameters(reloaded))
    )
    base = dict(frozen.named_parameters())
    for name, p in reloaded.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, base[name.replace(".base.", ".")])
    for name, p in adapter_parameters(reloaded).items():
        assert torch.equal(p, actual[name])
    sample = {
        "input_tokens": 100,
        "supervised_tokens": 30,
        "causal_attention_pairs": 510,
    }
    assert useful_training_flops(model_work(reloaded), sample) < (
        useful_training_flops(model_work(frozen), sample)
    )
    inputs = torch.tensor([[1, 3, 5]])
    other = load_adapter(load_text(text), original / "adapter", text, official=False)
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded(inputs).logits, other(inputs).logits, atol=0, rtol=0
        )
    rows = list(frozen_rows(dataset, checked_dataset(dataset)))[:2]
    parity = packed_parity(
        reloaded,
        rows,
        "eager",
        torch.device("cpu"),
        3,
        False,
        True,
        stream_grads=True,
        checkpoint_scope="layer",
        checkpoint_interval=2,
    )
    assert parity["paths"]["trl_chunked"]["max_gradient_sample_abs_diff"] < 1e-5


def test_shared_families_survive_verification_and_match_supervision(
    tmp_path, config, tokenizer
):
    from genealogy_artifacts.frozen import matched_family_quotas

    cfg, _ = config
    tok, _ = tokenizer
    groups = [list(fixtures(cfg, name))[:12] for name in ("dev", "dev-teacher")]
    with closing(response_store(tmp_path / "responses.sqlite")) as db:
        for group in groups:
            for index, row in enumerate(group):
                record = independent_response(row, cfg)
                if index == 0 and row["teacher"] == "mistral":
                    record["final"] = "0"
                save_response(db, row, record)
        quotas = matched_family_quotas(groups, db, tok, cfg["recipes"]["dev"])
    assert groups[0][0]["family_id"] not in quotas
    assert set(quotas) == {row["family_id"] for row in groups[0][1:10]}
    assert sum(quotas.values()) == 17


def test_five_percent_end_to_end_backend_threshold():
    from genealogy_artifacts.qualification import select_backend

    contract = {
        "world_size": 8,
        "initial_weights": "weights",
        "attention": "flash_attention_2",
        "chunk_size": 256,
        "loss": "chunked",
        "xielu": "reference",
    }
    zero = {
        "backend": "zero3",
        "contract": contract,
        "dataset_sha256": "dataset",
        "start_step": 0,
        "completed": True,
        "peak_bf16_tflops_per_device": 989,
        "tokens_this_run": {"supervised_tokens": 100},
        "supervised_tokens_per_second_end_to_end": 100,
        "useful_mfu_training": 0.48,
    }
    fsdp = dict(zero, backend="fsdp2", useful_mfu_training=0.52)
    qualified = {
        "status": "passed",
        "contract": contract,
        "source_parity": True,
        "blind_export_load_and_score": True,
    }
    numerics = {
        "status": "passed",
        "device": "cuda",
        "initial_weights": "weights",
        "dataset_sha256": "dataset",
        "attention": "flash_attention_2",
        "chunk_size": 256,
        "paths": {"trl_chunked": {}},
    }

    def selected(rate, blind_export=True):
        measured = dict(fsdp, supervised_tokens_per_second_end_to_end=rate)
        return select_backend(
            zero,
            measured,
            dict(qualified, backend="zero3", run_sha256=identity(zero)),
            dict(
                qualified,
                backend="fsdp2",
                blind_export_load_and_score=blind_export,
                run_sha256=identity(measured),
            ),
            numerics,
        )["selected"]

    assert selected(104.99) == "zero3"
    assert selected(105) == "fsdp2"
    assert selected(140, blind_export=False) == "zero3"


def test_local_mfu_requires_matching_work_and_qualification():
    from genealogy_artifacts.qualification import (
        check_local_performance,
        require_numerical_parity,
    )
    from genealogy_artifacts.training import (
        RTX_4090_BF16_TFLOPS,
        useful_training_flops,
    )

    tokens = dict(
        examples=2, input_tokens=100, supervised_tokens=48, causal_attention_pairs=2550
    )
    work_model = dict(
        decoder_linear_parameters=6_000_000_000,
        lm_head_parameters=1_000_000_000,
        attention_width_times_layers=131072,
    )
    work = useful_training_flops(work_model, tokens)
    peak = RTX_4090_BF16_TFLOPS * 1e12
    train_time = work / (peak * 0.61)
    total_time = train_time + 1
    contract = {
        "world_size": 1,
        "gpu": "NVIDIA GeForce RTX 4090",
        "steps": 1,
        "initial_weights": "weights",
        "evaluation_schedule": "eval",
        "attention": "flash_attention_2",
        "chunk_size": 256,
        "loss": "fused",
        "xielu": "reference",
        "context": 64,
        "micro_batch_packs": 2,
        "accumulation": 1,
    }
    run = {
        "backend": "zero2-local",
        "contract": contract,
        "dataset_sha256": "dataset",
        "start_step": 0,
        "next_step": 1,
        "completed": True,
        "peak_bf16_tflops_per_device": RTX_4090_BF16_TFLOPS,
        "scheduled_packs": 2,
        "tokens_this_run": tokens,
        "work_model": work_model,
        "useful_training_flops": work,
        "history": [dict(tokens, step=1, loss=2.4, eval_loss=2.1)],
        "wall_seconds": dict(
            training=train_time, checkpointing=0.2, evaluation=0.3, total=total_time
        ),
        "useful_mfu_training": 0.61,
        "useful_mfu_end_to_end": work / (peak * total_time),
    }
    checks = {
        "status": "passed",
        "backend": run["backend"],
        "contract": contract,
        "run_sha256": identity(run),
        "source_parity": True,
        "blind_export_load_and_score": True,
    }
    numerical = {
        "status": "passed",
        "device": "cuda",
        "initial_weights": "weights",
        "dataset_sha256": "dataset",
        "attention": "flash_attention_2",
        "chunk_size": 256,
        "paths": {"liger_fused": {}},
        "work_model": work_model,
    }
    assert check_local_performance(run, checks, numerical)["meets_mfu_target"]
    another_run = dict(run, history=[dict(run["history"][0], loss=2.5)])
    assert not check_local_performance(another_run, checks, numerical)[
        "meets_mfu_target"
    ]
    updated = dict(run, training_step_seconds=[train_time * 2])
    with pytest.raises(ValueError, match="timings disagree"):
        check_local_performance(updated, checks, numerical)
    step_times = [work / (peak * value) for value in (0.4, 0.7)]
    duration = sum(step_times)
    updated = dict(
        run,
        contract=dict(contract, steps=2),
        next_step=2,
        scheduled_packs=4,
        history=[dict(run["history"][0], step=step) for step in (1, 2)],
        tokens_this_run={key: value * 2 for key, value in tokens.items()},
        useful_training_flops=2 * work,
        training_step_seconds=step_times,
        wall_seconds=dict(run["wall_seconds"], training=duration, total=duration + 1),
        useful_mfu_training=2 * work / (peak * duration),
        useful_mfu_end_to_end=2 * work / (peak * (duration + 1)),
    )
    windowed = check_local_performance(
        updated,
        dict(checks, contract=updated["contract"], run_sha256=identity(updated)),
        numerical,
        window=(2, 2),
    )
    assert windowed["qualification_passed"] and not windowed["meets_mfu_target"]
    assert windowed["diagnostic_window"]["useful_training_mfu"] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="packed schedule bounds"):
        check_local_performance(dict(updated, scheduled_packs=3), checks, numerical)
    invalid_pairs = dict(run["history"][0], causal_attention_pairs=2549)
    with pytest.raises(ValueError, match="packed schedule bounds"):
        check_local_performance(dict(run, history=[invalid_pairs]), checks, numerical)
    tail = dict(
        tokens, input_tokens=64, supervised_tokens=24, causal_attention_pairs=1056
    )
    partial_work = work + useful_training_flops(work_model, tail)
    partial = dict(
        updated,
        scheduled_packs=3,
        history=[updated["history"][0], dict(updated["history"][1], **tail)],
        tokens_this_run={key: tokens[key] + tail[key] for key in tokens},
        useful_training_flops=partial_work,
        useful_mfu_training=partial_work / (peak * duration),
        useful_mfu_end_to_end=partial_work / (peak * (duration + 1)),
    )
    assert check_local_performance(
        partial,
        dict(checks, contract=partial["contract"], run_sha256=identity(partial)),
        numerical,
    )["qualification_passed"]
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(run, dict(numerical, work_model={}))
    with pytest.raises(ValueError, match="unprofiled run"):
        check_local_performance(dict(run, profiled_step=1), checks, numerical)
    assert not check_local_performance(
        run, dict(checks, blind_export_load_and_score=False), numerical
    )["meets_mfu_target"]
    with pytest.raises(ValueError, match="FLOP accounting"):
        check_local_performance(
            dict(run, useful_training_flops=work + 1), checks, numerical
        )
    with pytest.raises(ValueError, match="Reported MFU"):
        check_local_performance(dict(run, useful_mfu_training=0.8), checks, numerical)
    with pytest.raises(ValueError, match="numerical qualification"):
        check_local_performance(run, checks, dict(numerical, paths={"trl_chunked": {}}))
    selective = dict(
        run,
        contract=dict(
            contract,
            gradient_checkpointing_scope="mlp-up",
            gradient_checkpointing_interval=2,
        ),
    )
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(selective, numerical)
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(
            selective,
            dict(
                numerical,
                gradient_checkpointing_scope="mlp-up",
                gradient_checkpointing_interval=1,
            ),
        )
    require_numerical_parity(
        selective,
        dict(
            numerical,
            gradient_checkpointing_scope="mlp-up",
            gradient_checkpointing_interval=2,
        ),
    )
    whole_layer = dict(
        run,
        contract=dict(
            contract, gradient_checkpointing=True, gradient_checkpointing_interval=2
        ),
    )
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(whole_layer, numerical)
    require_numerical_parity(
        whole_layer, dict(numerical, gradient_checkpointing_interval=2)
    )
    enlarged_chunks = dict(run, contract=dict(contract, fused_loss_chunk_multiplier=4))
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(enlarged_chunks, numerical)
    require_numerical_parity(
        enlarged_chunks, dict(numerical, fused_loss_chunk_multiplier=4)
    )
    compiled = dict(run, contract=dict(contract, xielu="compiled"))
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(compiled, numerical)
    require_numerical_parity(
        compiled,
        dict(numerical, paths={"liger_fused": {}, "liger_fused_compiled_xielu": {}}),
    )
    compiled_norms = dict(run, contract=dict(contract, compiled_rmsnorm=True))
    with pytest.raises(ValueError, match="numerical qualification"):
        require_numerical_parity(compiled_norms, numerical)
    require_numerical_parity(compiled_norms, dict(numerical, compiled_rmsnorm=True))


def test_column_mapped_sources_deduplicate_overlapping_prompt_families(
    monkeypatch, tmp_path, config
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg, digest = config
    teacher_recipe = cfg["recipes"]["dev-teacher"]
    teacher_recipe.update(
        response_format="reasoning_and_final",
        mix=[["math", "mistral", 50], ["science", "mistral", 50]],
    )
    for source in cfg["sources"].values():
        source.update(adapter="columns", columns={"question": "q", "answer": "a"})
    parquet = tmp_path / "prompts.parquet"
    pq.write_table(
        pa.table(
            {
                "q": [f"Question {i}" for i in range(200)] + ["missing reference"],
                "a": ["5"] * 200 + [None],
                "old_solution": ["DO NOT PASS TO TEACHER"] * 201,
            }
        ),
        parquet,
    )
    monkeypatch.setattr(
        "genealogy_artifacts.prompts.hf_hub_download", lambda *args, **kwargs: parquet
    )
    path = tmp_path / "manifest"
    write_manifest(cfg, digest, "dev-teacher", path)
    rows = list(read_manifest(cfg, path, manifest_metadata(path, digest)))
    assert len({r["family_id"] for r in rows}) == 12
    assert sum(r["domain"] == "math" for r in rows) == 6
    for row in rows:
        assert "DO NOT PASS" not in row["message"]
        assert not row["reference_reasoning"]
        assert row["reference_final"] == "5"


def test_parallel_collection_preserves_completed_and_ambiguous_claims(
    monkeypatch, tmp_path, config
):
    from threading import Barrier, Lock

    from genealogy_artifacts.synth import collect

    cfg, _ = config
    rows = list(fixtures(cfg, "dev-teacher"))[:4]
    route = cfg["teachers"]["mistral"]
    monkeypatch.setenv(route["api_key_env"], "test-fixture")
    barrier = Barrier(2, timeout=5)
    calls = []
    lock = Lock()

    def send(session, route, row):
        with lock:
            calls.append(row["request_id"])
        barrier.wait()
        if row["request_id"] == rows[1]["request_id"]:
            raise TimeoutError("provider outcome unknown")
        return independent_response(row, cfg)

    monkeypatch.setattr("genealogy_artifacts.synth.api_response", send)
    args = SimpleNamespace(
        store=tmp_path / "responses.sqlite",
        import_file=None,
        live_requests=2,
        workers=2,
    )
    with pytest.raises(RuntimeError, match="in-flight and needs reconciliation"):
        collect(cfg, rows, args)
    assert sorted(calls) == sorted(row["request_id"] for row in rows[:2])
    with closing(response_store(args.store)) as db:
        assert lookup(db, rows[0]) is not None
        assert not claim(db, rows[0]["request_id"])
        assert not claim(db, rows[1]["request_id"])
        assert lookup(db, rows[1]) is None
        assert claim(db, rows[2]["request_id"])

    monkeypatch.setattr(
        "genealogy_artifacts.synth.api_response",
        lambda *args: pytest.fail("collection with no request budget called the API"),
    )
    args.live_requests = None
    assert collect(cfg, rows, args) == {"live_requests_attempted": 0}
