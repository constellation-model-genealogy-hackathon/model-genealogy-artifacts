"""Physical multi-GPU reference check of the released Gemma projection conventions."""

import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, Gemma4TextConfig

from genealogy_artifacts.posttrain_graph_decode import DecodeGraph
from genealogy_artifacts.posttrain_tensor_rollout import tensor_partitions, tensor_views


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    torch.manual_seed(8102)
    config = Gemma4TextConfig(
        vocab_size=192,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        global_head_dim=512,
        num_global_key_value_heads=2,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
        final_logit_softcapping=2.0,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        vocab_size_per_layer_input=192,
    )
    with torch.no_grad():
        model = (
            AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
            .eval()
            .to(dev, dtype=torch.bfloat16)
        )
        for p in model.parameters():
            n = p.numel()
            width = (n + world - 1) // world
            p.ds_shape = p.shape
            p.ds_numel = n
            flat = torch.nn.functional.pad(p.flatten(), (0, width * world - n))
            p.ds_tensor = flat.narrow(0, rank * width, width).clone()
        before = [(tuple(p.shape), p.data_ptr()) for p in model.parameters()]
        ids = torch.tensor([[5, 9, 7, 6, 11], [17, 3, 8, 9, 12]], device=dev)
        forced = [torch.tensor([42 + i, 33 - i], device=dev) for i in range(8)]

        def forward():
            out = model(ids, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            graph = DecodeGraph(model, past, 2, 32)
            graph.starts.zero_()
            graph.cache.fill(past, None, ids.shape[1])
            values = [out.logits[:, -1].clone()]
            for i, token in enumerate(forced):
                values.append(graph.replay(token, ids.shape[1] + i).clone())
            return torch.stack(values), past

        ref, ref_past = forward()
        matrices, shared_kv, groups, shared = tensor_partitions(model, rank, world)
        with tensor_views(matrices, shared_kv, groups, world):
            y, past = forward()
            torch.testing.assert_close(y.float(), ref.float(), rtol=0.04, atol=0.015)
            kv_error = 0.0
            for a, r in zip(past.layers, ref_past.layers, strict=True):
                kvheads = r.keys.size(1)
                local = max(1, kvheads // world)
                lo = rank * local if kvheads >= world else rank // (world // kvheads)
                for t, u in ((a.keys, r.keys), (a.values, r.values)):
                    expected = u[:, lo : lo + local]
                    torch.testing.assert_close(t, expected, atol=0.04, rtol=0.04)
                    kv_error = max(
                        kv_error, (t.float() - expected.float()).abs().max().item()
                    )
        assert before == [(tuple(p.shape), p.data_ptr()) for p in model.parameters()]
        diff = ref.float() - y.float()
        if rank == 0:
            print(
                json.dumps(
                    {
                        "world": world,
                        "native_K_equals_V": True,
                        "sliding_kv_heads": 4,
                        "global_kv_heads": 2,
                        "forced_decode_steps": len(forced),
                        "logits_max_abs": diff.abs().max().item(),
                        "logits_relative_l2": (diff.norm() / ref.float().norm()).item(),
                        "rank0_cache_max_abs": kv_error,
                        "matching_argmax": int((y.argmax(-1) == ref.argmax(-1)).sum()),
                        "reference_rows": y.size(0) * y.size(1),
                        "shared_parameters": sum(p.numel() for p in shared),
                        "all_pointers_restored": True,
                    }
                ),
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
