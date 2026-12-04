"""Physical multi-GPU reference check of the Gemma and Llama projection conventions."""

import argparse
import json
import os
import socket
from datetime import timedelta
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import (
    AutoModelForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedTextConfig,
    LlamaConfig,
)

from genealogy_artifacts.posttrain_graph_decode import DecodeGraph
from genealogy_artifacts.posttrain_tensor_rollout import tensor_partitions, tensor_views
from genealogy_artifacts.posttrain_zero3 import Mesh


def measure_allreduce(mesh, device, mib):
    """Time the full training communicator that redistributes the ZeRO shards."""
    buffer = torch.empty(mib * (1 << 18), dtype=torch.float32, device=device)
    rank = mesh.rank
    seconds = []
    for _ in range(4):
        buffer.fill_(rank + 1)
        dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        dist.all_reduce(buffer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(perf_counter() - start)
        if not buffer.eq(mesh.world * (mesh.world + 1) // 2).all().item():
            raise RuntimeError("The full-world reduction returned the wrong values")
    rows = mesh.gather(
        {
            "rank": rank,
            "hostname": socket.gethostname(),
            "seconds": seconds,
            "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid)
            if device.type == "cuda"
            else None,
        }
    )
    if rank == 0:
        return {
            "backend": dist.get_backend(),
            "payload_mib": mib,
            "ranks": rows,
            "slowest_warm_seconds": [
                max(row["seconds"][i] for row in rows) for i in range(1, 4)
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-tp-size", type=int)
    parser.add_argument("--family", choices=("31b", "12b", "llama-70b"), default="31b")
    parser.add_argument("--hierarchical-weights", action="store_true")
    parser.add_argument("--cpu-parameter-shards", action="store_true")
    parser.add_argument("--check-refresh", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--time-allreduce-mib", type=int, choices=(1, 64))
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    dev = (
        torch.device("cuda", local_rank)
        if args.device == "cuda"
        else torch.device("cpu")
    )
    dist.init_process_group(
        "nccl" if dev.type == "cuda" else "gloo", timeout=timedelta(seconds=60)
    )
    mesh = Mesh()
    fabric = (
        measure_allreduce(mesh, dev, args.time_allreduce_mib)
        if args.time_allreduce_mib
        else None
    )
    grouped = (
        args.native_tp_size is not None
        or dev.type == "cpu"
        or args.cpu_parameter_shards
    )
    size = args.native_tp_size or world
    replicas, data_group = mesh.native_tensor_group(size) if grouped else (None, None)
    staging_group = (
        mesh.native_staging_group(size) if args.hierarchical_weights else None
    )
    if args.hierarchical_weights and staging_group is None:
        raise ValueError(
            "Use multiple hosts with more than one native TP replica per host"
        )
    tensor_rank = replicas.local_rank if grouped else rank
    torch.manual_seed(8102)
    # The 12B unified backbone replicates its single global KV head across TP
    # ranks. The 31B fixture also exercises partitioned global KV heads.
    if args.family == "llama-70b":
        # Preserve the released 64:8 GQA ratio, independent K and V, head
        # dimension, and untied output head while reducing layers and MLP width.
        config = LlamaConfig(
            vocab_size=192,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        )
    else:
        family = Gemma4UnifiedTextConfig if args.family == "12b" else Gemma4TextConfig
        global_kv_heads = 1 if args.family == "12b" else 2
        config = family(
            vocab_size=192,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=256,
            global_head_dim=512,
            num_global_key_value_heads=global_kv_heads,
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
            if args.cpu_parameter_shards:
                p.ds_tensor = p.ds_tensor.cpu()
        before = [(tuple(p.shape), p.data_ptr()) for p in model.parameters()]
        ids = torch.tensor([[5, 9, 7, 6, 11], [17, 3, 8, 9, 12]], device=dev)
        ids = ids + rank // size
        forced = [torch.tensor([42 + i, 33 - i], device=dev) for i in range(8)]

        def forward():
            out = model(ids, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            if dev.type == "cpu":
                values = [out.logits[:, -1].clone()]
                for token in forced:
                    out = model(
                        token[:, None],
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = out.past_key_values
                    values.append(out.logits[:, -1].clone())
                return torch.stack(values), past
            graph = DecodeGraph(model, past, 2, 32)
            graph.starts.zero_()
            graph.cache.fill(past, None, ids.shape[1])
            values = [out.logits[:, -1].clone()]
            for i, token in enumerate(forced):
                values.append(graph.replay(token, ids.shape[1] + i).clone())
            return torch.stack(values), past

        def check_version(version):
            ref, ref_past = forward()
            matrices, shared_kv, groups, shared = tensor_partitions(
                model, tensor_rank, size, shard_world=world if grouped else None
            )
            expected_weights = [
                linear.weight.detach().chunk(size, dim=axis)[tensor_rank].clone()
                for linear, axis in matrices
            ]
            with tensor_views(
                matrices,
                shared_kv,
                groups,
                size,
                data_group,
                trainer_rank=rank if grouped else None,
                trainer_world=world if grouped else None,
                device=dev,
                staging_group=staging_group,
            ):
                for (linear, _), expected in zip(
                    matrices, expected_weights, strict=True
                ):
                    torch.testing.assert_close(linear.weight, expected, rtol=0, atol=0)
                y, past = forward()
                torch.testing.assert_close(
                    y.float(), ref.float(), rtol=0.04, atol=0.015
                )
                kv_error = 0.0
                for a, r in zip(past.layers, ref_past.layers, strict=True):
                    kvheads = r.keys.size(1)
                    local = max(1, kvheads // size)
                    lo = (
                        tensor_rank * local
                        if kvheads >= size
                        else tensor_rank // (size // kvheads)
                    )
                    for t, u in ((a.keys, r.keys), (a.values, r.values)):
                        expected = u[:, lo : lo + local]
                        torch.testing.assert_close(t, expected, atol=0.04, rtol=0.04)
                        kv_error = max(
                            kv_error, (t.float() - expected.float()).abs().max().item()
                        )
            assert before == [
                (tuple(p.shape), p.data_ptr()) for p in model.parameters()
            ]
            diff = ref.float() - y.float()
            expected_lp = torch.log_softmax(ref.float() / 0.8, dim=-1)
            served_lp = torch.log_softmax(y.float() / 0.8, dim=-1)
            total_variation = (expected_lp.exp() - served_lp.exp()).abs().sum(
                dim=-1
            ) / 2
            kl = (expected_lp.exp() * (expected_lp - served_lp)).sum(dim=-1)
            by_rank = mesh.gather(
                {
                    "rank": rank,
                    "max_sampling_tv": total_variation.max().item(),
                    "max_sampling_kl_nats": kl.max().item(),
                    "cache_max_abs": kv_error,
                    "logits_max_abs": diff.abs().max().item(),
                    "logits_relative_l2": (diff.norm() / ref.float().norm()).item(),
                    "matching_argmax": int((y.argmax(-1) == ref.argmax(-1)).sum()),
                }
            )
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "world": world,
                            "policy_version": version,
                            "allreduce": fabric,
                            "device": dev.type,
                            "model_type": config.model_type,
                            "tensor_parallel_size": size,
                            "hierarchical_weights": staging_group is not None,
                            "exact_weight_shards_per_rank": len(expected_weights),
                            "rollout_replicas": world // size,
                            "cpu_parameter_shards": args.cpu_parameter_shards,
                            "by_rank": by_rank,
                            "native_K_equals_V": getattr(
                                config, "attention_k_eq_v", False
                            ),
                            "sliding_kv_heads": 4
                            if args.family != "llama-70b"
                            else None,
                            "global_kv_heads": getattr(
                                config,
                                "num_global_key_value_heads",
                                config.num_key_value_heads,
                            ),
                            "forced_decode_steps": len(forced),
                            "logits_max_abs": diff.abs().max().item(),
                            "logits_relative_l2": (
                                diff.norm() / ref.float().norm()
                            ).item(),
                            "rank0_cache_max_abs": kv_error,
                            "matching_argmax": int(
                                (y.argmax(-1) == ref.argmax(-1)).sum()
                            ),
                            "reference_rows": y.size(0) * y.size(1),
                            "shared_parameters": sum(p.numel() for p in shared),
                            "all_pointers_restored": True,
                        }
                    ),
                    flush=True,
                )
            return ref

        first = check_version(0)
        if args.check_refresh:
            # Update the unsharded reference and each existing ZeRO shard in
            # place. Reusing the original view would expose stale weights.
            for param in model.parameters():
                param.mul_(0.75)
                param.ds_tensor.mul_(0.75)
            second = check_version(1)
            if torch.equal(first, second):
                raise RuntimeError("Live weight change did not alter reference logits")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
