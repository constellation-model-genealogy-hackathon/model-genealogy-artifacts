"""Exercise ZeRO-3 subgroup changes and non-divisible parameter partitions."""

import json

import pytest
import torch

from scripts.multinode.scale_gpt20_rl import convert, digest, names


def source_checkpoint(root):
    root.mkdir()
    tag = "step-" + "2" * 32
    folder = root / "zero-shards" / tag
    folder.mkdir(parents=True)
    groups = [{"a": (5,), "b": (8,)}, {"c": (9,)}]
    full = {
        name: torch.arange(shape[0], dtype=torch.float32) - base
        for base, (name, shape) in enumerate(
            (item for g in groups for item in g.items()), 5
        )
    }
    cfg = {
        "zero_optimization": {
            "sub_group_size": 5,
            "offload_optimizer": {"device": "cpu"},
        },
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
    }
    model = {
        "ds_config": cfg,
        "module": {},
        "global_steps": 2,
        "global_samples": 4,
        "dp_world_size": 2,
        "param_shapes": groups,
        "shared_params": {},
        "frozen_param_shapes": None,
        "frozen_param_fragments": None,
    }
    receipts = {}
    for rank in range(2):
        arrays = {key: [] for key in ("master", "exp_avg", "exp_avg_sq")}
        for group in groups:
            chunks = []
            for name in group:
                tensor = full[name]
                width = (len(tensor) + 1) // 2
                part = tensor[rank * width : (rank + 1) * width]
                chunks.append(torch.cat([part, torch.zeros(width - len(part))]))
            master = torch.cat(chunks)
            arrays["master"].append(master)
            arrays["exp_avg"].append(master * 2)
            arrays["exp_avg_sq"].append(master.square())
        adam = {
            "state": {
                i: {
                    "step": 2,
                    "exp_avg": arrays["exp_avg"][i],
                    "exp_avg_sq": arrays["exp_avg_sq"][i],
                }
                for i in range(2)
            },
            "param_groups": [{"params": [0, 1], "lr": 1e-5}],
        }
        opt = {
            "ds_config": cfg,
            "optimizer_state_dict": {
                "zero_stage": 3,
                "partition_count": 2,
                "dynamic_loss_scale": False,
                "overflow": False,
                "optimizer_state_dict": adam,
                "fp32_flat_groups": arrays["master"],
            },
        }
        for name, data in zip(
            names(rank),
            (model, opt, {"cuda": torch.zeros(1, dtype=torch.uint8)}),
            strict=True,
        ):
            path = folder / name
            torch.save(data, path)
            receipts[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    state = {
        "stage": 0,
        "step": 2,
        "tag": tag,
        "contract": {
            "recipe": "fixture",
            "node_local_output": False,
            "world_size": 2,
            "ranks_per_host": 1,
            "optimizer_placement": "cpu",
        },
        "report": {
            "stages": {"envscaler": {"kind": "rl", "steps": [{"step": 1}, {"step": 2}]}}
        },
        "checkpoint_files": receipts,
    }
    (root / ".zero3-run.json").write_text(json.dumps({"recipe": "fixture"}))
    pointer = root / "resume-zero3.json"
    pointer.write_text(json.dumps(state))
    return digest(pointer), tag, full


def test_scale_preserves_every_coordinate_and_retained_rng(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "new"
    pin, tag, full = source_checkpoint(source)
    result = convert(
        source,
        dest,
        pin,
        4,
        make_cuda_rng=lambda seed: torch.tensor([seed % 256], dtype=torch.uint8),
    )
    assert result["logical_arrays_verified"] == 9
    assert result["source_subgroups"] == 2 and result["destination_subgroups"] == 1
    native = dest / "zero-shards" / tag
    for rank in range(4):
        model_name, opt_name, rng_name = names(rank)
        model = torch.load(native / model_name, weights_only=False)
        zero = torch.load(native / opt_name, weights_only=False)["optimizer_state_dict"]
        assert list(model["param_shapes"][0]) == list(full)
        moments = zero["optimizer_state_dict"]["state"][0]
        assert moments["step"] == 2
        offset = 0
        for tensor in full.values():
            width = (len(tensor) + 3) // 4
            portion = tensor[rank * width : (rank + 1) * width]
            for saved, expected in (
                (zero["fp32_flat_groups"][0], portion),
                (moments["exp_avg"], portion * 2),
                (moments["exp_avg_sq"], portion.square()),
            ):
                assert torch.equal(saved[offset : offset + len(portion)], expected)
                assert not saved[offset + len(portion) : offset + width].count_nonzero()
            offset += width
        if rank < 2:
            assert digest(native / rng_name) == digest(
                source / "zero-shards" / tag / rng_name
            )
    assert len(set(result["new_rank_seeds"].values())) == 2
    assert digest(source / "resume-zero3.json") == pin


def test_corrupt_native_input_cannot_publish_destination(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "new"
    pin, tag, _ = source_checkpoint(source)
    rng = source / "zero-shards" / tag / names(0)[-1]
    raw = rng.read_bytes()
    rng.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0x80]))
    with pytest.raises(ValueError, match="Corrupt source shard"):
        convert(source, dest, pin, 4)
    assert not dest.exists()
