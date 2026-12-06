from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from transformers import LlamaConfig

from genealogy_artifacts.llama_pipeline import LlamaPipeline
from genealogy_artifacts.pipeline_adam import PipelineAdamW
from genealogy_artifacts.pipeline_parallel import edge_channels, pipeline
from genealogy_artifacts.posttrain_pipeline import verified_export
from genealogy_artifacts.posttrain_recipe import validate_backend
from genealogy_artifacts.posttrain_weights import construct_sharded_model
from genealogy_artifacts.posttrain_zero3 import Mesh
from genealogy_artifacts.recipe import read_json


class TokenizerSidecar:
    def save_pretrained(self, path):
        (Path(path) / "tokenizer.json").write_text("{}")


def pipeline_worker(rank, directory):
    device = torch.device("cpu")
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2
    )
    try:
        mesh = Mesh()
        channels = edge_channels(device, "gloo")
        torch.manual_seed(39)
        slices = [torch.nn.Linear(8, 8, bias=False) for _ in range(2)]
        baseline = [
            torch.nn.Parameter(layer.weight.detach().clone()) for layer in slices
        ]
        reference = torch.optim.AdamW(baseline, lr=0.012, weight_decay=0.035)
        optimizer = PipelineAdamW(slices[rank].parameters())
        batches = [torch.randn(n, 8) for n in (7, 2, 4, 6)]
        for step, depth in enumerate((1, 2), 1):
            optimizer.zero_grad()
            reference.zero_grad()

            def forward(i, hidden):
                if rank == 0:
                    return slices[0](batches[i])
                return slices[1](hidden).square().mean()

            pipeline(
                [tuple(batch.shape) for batch in batches],
                forward,
                device,
                torch.float32,
                channels,
                max_live=depth,
            )
            for batch in batches:
                output = batch @ baseline[0].T @ baseline[1].T
                output.square().mean().backward()
            norm = torch.nn.utils.clip_grad_norm_(baseline, 0.18)
            reference.param_groups[0]["lr"] = 0.012 / step
            reference.step()
            got = optimizer.step(
                lr=0.012 / step, weight_decay=0.035, max_grad_norm=0.18
            )
            assert got == pytest.approx(norm.item(), rel=2e-6)
            torch.testing.assert_close(slices[rank].weight, baseline[rank])
            for value, key in zip(
                optimizer.moments[0], ("exp_avg", "exp_avg_sq"), strict=True
            ):
                torch.testing.assert_close(value, reference.state[baseline[rank]][key])

        config = LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )
        torch.manual_seed(11)
        model = construct_sharded_model(config)
        from genealogy_artifacts.posttrain_weights import checkpoint_tensors

        all_entries = list(checkpoint_tensors(model))
        owner = object.__new__(LlamaPipeline)
        owner.mesh, owner.model, owner.tensor_count = mesh, model, len(all_entries)
        owner.entries = [
            (i, names[0], tensor)
            for i, (tensor, names) in enumerate(all_entries, 1)
            if i % 2 == rank
        ]
        out = Path(directory) / "stage"
        digest = owner.export(
            out,
            TokenizerSidecar(),
            {"steps": [{"step": 1}]},
            {"recipe": "run-digest", "stage": "if", "step": 1},
        )
        index = read_json(out / "model.safetensors.index.json")["weight_map"]
        assert len(index) == len(all_entries)
        for _, name, parameter in owner.entries:
            torch.testing.assert_close(load_file(out / index[name])[name], parameter)
        assert verified_export(out, "run-digest", "if", 1) == digest
        with pytest.raises(ValueError, match="receipt"):
            verified_export(out, "wrong-recipe", "if", 1)
    finally:
        dist.destroy_process_group()


def test_neighbor_gradient_update_and_partitioned_hf_export(tmp_path):
    torch.multiprocessing.spawn(pipeline_worker, args=(str(tmp_path),), nprocs=2)


def test_pipeline_rejects_incompatible_sft_settings():
    stage = {
        "kind": "sft",
        "packing": "best_fit",
        "pipeline_stage_ends": [1, 2],
        "fused_pointwise": True,
        "native_causal_fa4": True,
    }
    recipe = SimpleNamespace(
        weights_only=True,
        model={"lora": None, "activation_checkpointing": False},
        evaluations={},
        stages=[stage],
    )
    validate_backend(recipe, "pipeline")
    with pytest.raises(ValueError, match="partition"):
        validate_backend(recipe, "zero3")
    stage.update(
        native_causal_fa4=False, native_sink_fa4=True, grouped_expert_bias=True
    )
    validate_backend(recipe, "pipeline", optimizer_placement="gpu")
    stage["pipeline_stage_ends"] = [2]
    stage["pipeline_fused_host_adam"] = True
    validate_backend(recipe, "pipeline", optimizer_placement="cpu")
    with pytest.raises(ValueError, match="partition"):
        validate_backend(recipe, "pipeline", optimizer_placement="gpu")
    del stage["pipeline_fused_host_adam"]
    stage["native_causal_fa4"] = True
    with pytest.raises(ValueError, match="partition"):
        validate_backend(recipe, "pipeline")
    stage["native_causal_fa4"] = False
    stage["sequence_parallel_size"] = 2
    with pytest.raises(ValueError, match="partition"):
        validate_backend(recipe, "pipeline")


def test_stage_resume_after_export_rename(tmp_path, monkeypatch):
    """Recover an atomically renamed endpoint before instantiating the next stage."""
    from safetensors.torch import save_file

    from genealogy_artifacts import posttrain_pipeline as trainer
    from genealogy_artifacts.posttrain_zero3 import export_fingerprint
    from genealogy_artifacts.recipe import new_directory, write_json

    class LocalMesh:
        rank, world = 0, 1

        def root(self, fn, *args):
            return fn(*args)

        all = root

        def gather(self, value):
            return [value]

        def broadcast(self, value):
            return value

    created = []
    rates = []
    continued = []

    class StagedModel:
        device = torch.device("cpu")
        work = {
            "decoder_linear_parameters": 2,
            "lm_head_parameters": 2,
            "full_attention_width": 0,
            "sliding_attention_width": 0,
        }

        def __init__(self, initializer, mesh, channels, spec):
            self.mesh = mesh
            self.weight = (
                1.0
                if initializer == "initial"
                else load_file(Path(initializer) / "model.safetensors")["weight"].item()
            )
            created.append((spec["name"], self.weight))
            rates.append([])

        def update(self, batch, pad, lr):
            rates[-1].append(lr)
            self.weight += 1.0
            return {
                "loss": 1.0,
                "grad_norm": 0.25,
                "input_tokens": 4,
                "target_tokens": 2,
                "sources": {"rows": {"examples": 1}},
                "packing": {"causal_attention_pairs": 10},
            }

        def can_continue(self, stage):
            return True

        def start_next_stage(self, stage):
            continued.append((stage["name"], self.weight))
            rates.append([])

        def export(self, dest, tokenizer, report, provenance):
            with new_directory(dest) as temp:
                write_json(temp / "config.json", {"model_type": "llama"})
                save_file(
                    {"weight": torch.tensor(self.weight)}, temp / "model.safetensors"
                )
                write_json(temp / "report.json", report)
                fp = export_fingerprint(temp)
                write_json(
                    temp / "export-provenance.json", {**provenance, "fingerprint": fp}
                )
            return fp

    mesh = LocalMesh()
    recipe = SimpleNamespace(
        seed=7,
        digest="pinned",
        model={"checkpoint": "initial"},
        stages=[
            dict(
                name=n,
                steps=3,
                kind="sft",
                lr=1e-5,
                warmup_steps=1,
                schedule="cosine",
                pipeline_stage_ends=[1, 2],
            )
            for n in ("instruction", "math", "reasoning")
        ],
    )
    monkeypatch.setattr(trainer, "run_contract", lambda *_: {"implementation": {}})
    monkeypatch.setattr(
        trainer, "load_model_tokenizer", lambda _: SimpleNamespace(pad_token_id=0)
    )
    monkeypatch.setattr(trainer, "load_sources", lambda *_: ())
    monkeypatch.setattr(trainer, "edge_channels", lambda _: ())
    monkeypatch.setattr(
        trainer, "stage_batches", lambda stage, *_: iter(range(stage["steps"]))
    )
    monkeypatch.setattr(trainer, "DecoderPipeline", StagedModel)
    monkeypatch.setattr(trainer, "device_resources", lambda: {"name": "cpu"})
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "all_reduce", lambda *_, **__: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    publish = trainer._publish

    def interrupt(path, state):
        if state["stage"] == 1:
            raise RuntimeError("simulated interruption after rename")
        publish(path, state)

    path = tmp_path / "run"
    path.mkdir()
    monkeypatch.setattr(trainer, "_publish", interrupt)
    with pytest.raises(RuntimeError, match="after rename"):
        trainer.train(recipe, path, mesh, False, None)
    assert (path / "instruction" / "model.safetensors").is_file()
    assert read_json(path / "resume-pipeline.json")["stage"] == 0
    monkeypatch.setattr(trainer, "_publish", publish)
    report = trainer.train(recipe, path, mesh, True, None)
    assert created == [("instruction", 1.0), ("math", 4.0)]
    assert continued == [("reasoning", 7.0)]
    assert rates[0] == rates[1] == rates[2]
    assert sum(len(s["steps"]) for s in report["stages"].values()) == 9
    assert set(read_json(path / "resume-pipeline.json")["exports"]) == set(
        report["stages"]
    )
    assert trainer.train(recipe, path, mesh, True, None) == report
    assert len(created) == 2


def test_native_pack_metadata_preserves_boundaries_positions_and_assistant_targets():
    from genealogy_artifacts.attention import FLEX_FA4
    from genealogy_artifacts.packing import collate

    rows = [
        {"input_ids": [7, 3, 9], "labels": [-100, 3, 9]},
        {"input_ids": [4, 1], "labels": [-100, 1]},
    ]
    batch = collate(
        rows,
        "cpu",
        FLEX_FA4,
        preselect_labels=True,
        sliding_window=128,
        native_varlen=True,
    )
    full = batch["attention_mask"]["full_attention"]
    sliding = batch["attention_mask"]["sliding_attention"]
    assert full.pack_boundaries == sliding.pack_boundaries == (0, 3, 5)
    cumulative, longest = full._native_causal_geometry
    assert sliding._native_causal_geometry is full._native_causal_geometry
    assert cumulative.tolist() == [0, 3, 5] and longest == 3
    assert full.pack_window is None and sliding.pack_window == 128
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1]]
    assert batch["loss_hidden_positions"].tolist() == [0, 1, 3]
    assert batch["loss_targets"].tolist() == [3, 9, 1]
    single = collate(rows[:1], "cpu", FLEX_FA4, native_varlen=True)
    assert single["attention_mask"]._native_causal_geometry is None


def test_worker_failure_reaches_torchrun_without_waiting_for_peers(
    tmp_path, monkeypatch
):
    from genealogy_artifacts import posttrain_pipeline as trainer

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(
        dist, "destroy_process_group", lambda: pytest.fail("peer shutdown")
    )
    monkeypatch.setattr(trainer, "Mesh", lambda: SimpleNamespace(root=lambda fn: fn()))

    def fail(*args, **kwargs):
        raise RuntimeError("rank-local kernel error")

    monkeypatch.setattr(trainer, "train", fail)
    with pytest.raises(RuntimeError, match="rank-local kernel error"):
        trainer.run_pipeline(
            None, tmp_path, device="cuda", resume=False, sft_cache=None
        )


def test_stage_reset_starts_from_bf16_export():
    parameter = torch.nn.Parameter(torch.tensor([0.125], dtype=torch.bfloat16))
    optimizer = PipelineAdamW([parameter])
    optimizer.masters[0].add_(1e-5)
    optimizer.iteration = 7
    optimizer.moments = [(torch.ones(1), torch.ones(1))]
    optimizer.gradients = [torch.ones_like(parameter)]
    optimizer.reset_from_weights()
    assert optimizer.iteration == 0
    assert optimizer.moments == [] and optimizer.gradients == [None]
    assert torch.equal(parameter.float(), optimizer.masters[0])
