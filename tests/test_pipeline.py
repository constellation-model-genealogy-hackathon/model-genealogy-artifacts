import copy
from contextlib import closing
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
    checkpoint_fingerprint,
    export_blind,
    extract_text,
    load_text,
    source_parity,
)
from genealogy_artifacts.prompts import (
    adapt,
    family_split,
    manifest_metadata,
    read_manifest,
    request_row,
    write_manifest,
)
from genealogy_artifacts.qualification import check_restart, packed_parity
from genealogy_artifacts.recipe import read_json, read_recipe, require_approval, review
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


def test_accelerate_restart_preserves_position_and_weights(tmp_path, config, tokenizer):
    cfg, digest = config
    tok, _ = tokenizer
    text = tmp_path / "text"
    training_config = tiny_text()
    training_config.attention_dropout = 0.15
    Apertus1p5TextForCausalLM(training_config).save_pretrained(text)
    tok.save_pretrained(text)
    dataset = make_dataset(tmp_path, config, tokenizer, "dev")
    rows = list(frozen_rows(dataset, checked_dataset(dataset)))
    model = load_text(text, attn_implementation="eager")
    packed_parity(model, rows[:2], "eager", torch.device("cpu"), 3, False, True)
    args = SimpleNamespace(
        backend="cpu",
        recipe="dev",
        seed=42,
        text_checkpoint=text,
        data=dataset,
        tokenizer_cache=tmp_path / "tokens",
        attention="eager",
        xielu="reference",
        loss="chunked",
        chunk_size=3,
        gradient_checkpointing=False,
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
        initial_weights=checkpoint_fingerprint(text, cfg, False),
        out=tmp_path / "reference",
    )
    torch.set_num_threads(1)
    run_training(args, cfg, digest)
    original = read_json(args.out / "run.json")
    cut = args.out / "checkpoint-000002"
    assert read_json(cut / "position.json")["next_request_id"] in {
        r["request_id"] for r in rows
    }
    args.out = tmp_path / "resume"
    args.resume = cut
    run_training(args, cfg, digest)
    assert (
        check_restart(original, read_json(args.out / "run.json"))["status"] == "passed"
    )
    actual = load_text(args.out / "weights").state_dict()
    expected = load_text(tmp_path / "reference" / "weights").state_dict()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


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
        return select_backend(
            zero,
            dict(fsdp, supervised_tokens_per_second_end_to_end=rate),
            dict(qualified, backend="zero3"),
            dict(qualified, backend="fsdp2", blind_export_load_and_score=blind_export),
            numerics,
        )["selected"]

    assert selected(104.99) == "zero3"
    assert selected(105) == "fsdp2"
    assert selected(140, blind_export=False) == "zero3"
