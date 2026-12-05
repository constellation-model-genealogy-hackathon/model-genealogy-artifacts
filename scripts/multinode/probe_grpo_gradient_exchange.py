"""Time the ZeRO gradient exchange on a fixed torchrun job before loading weights."""

import argparse
import json
import os
import socket
import statistics
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from genealogy_artifacts.grpo_reduction import GradientHierarchy, owner_average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--elements", type=int, default=16 * 1024**2)
    parser.add_argument("--warm-trials", type=int, default=6)
    parser.add_argument("--max-wire-mib", type=int, default=32)
    parser.add_argument("--hierarchical", action="store_true")
    args = parser.parse_args()
    if min(args.elements, args.warm_trials, args.max_wire_mib) < 1:
        parser.error("sizes and trial count must be positive")
    local_rank = int(os.environ["LOCAL_RANK"])
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.elements % world:
            raise ValueError("Choose an element count divisible by world size")
        hardware = dict(
            rank=rank,
            local_rank=local_rank,
            host=socket.gethostname(),
            physical_host=os.environ.get("GENEALOGY_PHYSICAL_NODE_ID"),
            device=args.device,
        )
        if args.device == "cuda":
            props = torch.cuda.get_device_properties(local_rank)
            hardware.update(name=props.name, uuid=str(props.uuid))
        hosts = [None] * world
        dist.all_gather_object(hosts, hardware)
        generator = torch.Generator(device=args.device).manual_seed(1807 + rank)
        source = torch.randn(
            args.elements, generator=generator, device=args.device, dtype=torch.bfloat16
        )
        width = args.elements // world

        def stock():
            buf = source.float().div_(world)
            result = torch.empty(width, dtype=torch.float32, device=args.device)
            dist.reduce_scatter_tensor(result, buf)
            return result

        def exchange():
            return owner_average(
                [source], dist.group.WORLD, max_wire_bytes=args.max_wire_mib << 20
            )[0]

        def sync():
            if args.device == "cuda":
                torch.cuda.synchronize()

        methods = {"fp32_reduce_scatter": stock, "bf16_exchange_fp32_sum": exchange}
        interhost_bytes = None
        if args.hierarchical:
            local_world = int(os.environ["LOCAL_WORLD_SIZE"])
            groups = GradientHierarchy(local_world)
            if args.device == "cuda":
                nodes = [
                    {
                        item["physical_host"] or item["host"]
                        for item in hosts[i : i + local_world]
                    }
                    for i in range(0, world, local_world)
                ]
                if (
                    list(item["local_rank"] for item in hosts)
                    != [i % local_world for i in range(world)]
                    or any(len(node) != 1 for node in nodes)
                    or len(set.union(*nodes)) != groups.hosts
                    or len({item["uuid"] for item in hosts}) != world
                ):
                    raise ValueError(
                        "Expected distinct hosts and GPUs in torchrun order"
                    )

            def hierarchical_exchange():
                return owner_average(
                    [source],
                    dist.group.WORLD,
                    max_wire_bytes=args.max_wire_mib << 20,
                    hierarchy=groups,
                )[0]

            methods["hierarchical_bf16_exchange_fp32_sum"] = hierarchical_exchange
            interhost_bytes = {
                "flat_bf16_direct_to_owner": width * (world - local_world) * 2,
                "hierarchical_fp32_reduce_scatter": width * (groups.hosts - 1) * 4,
            }
        times = {name: [] for name in methods}
        reference = stock()
        maximum_error = 0.0
        for trial in range(args.warm_trials + 1):
            order = list(methods) if trial % 2 == 0 else list(reversed(methods))
            for name in order:
                dist.barrier()
                sync()
                start = perf_counter()
                result = methods[name]()
                sync()
                elapsed = torch.tensor(
                    perf_counter() - start, dtype=torch.float64, device=args.device
                )
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                relative = (result - reference).norm() / reference.norm().clamp_min(
                    1e-20
                )
                dist.all_reduce(relative, op=dist.ReduceOp.MAX)
                maximum_error = max(maximum_error, float(relative))
                if not torch.isfinite(relative).item() or relative.item() > 1e-5:
                    raise RuntimeError(
                        f"{name} partition relative L2 {relative.item()}"
                    )
                if trial:
                    times[name].append(float(elapsed))
                del result
        if rank == 0:
            medians = {k: statistics.median(v) for k, v in times.items()}
            logical_bytes = {
                "fp32_reduce_scatter": width * (world - 1) * 4,
                "bf16_exchange_fp32_sum": width * (world - 1) * 2,
            }
            if args.hierarchical:
                logical_bytes["hierarchical_bf16_exchange_fp32_sum"] = (
                    width * groups.hosts * (local_world - 1) * 2
                    + width * (groups.hosts - 1) * 4
                )
            result = dict(
                scope=(
                    "Gradient reduction only. Timings include cast, packing, exchange "
                    "and local arithmetic."
                ),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                nccl=torch.cuda.nccl.version() if args.device == "cuda" else None,
                backend=dist.get_backend(),
                hosts=hosts,
                world=world,
                elements=args.elements,
                max_wire_mib=args.max_wire_mib,
                warm_slowest_rank_seconds=times,
                median_seconds=medians,
                component_speedup=medians["fp32_reduce_scatter"]
                / medians["bf16_exchange_fp32_sum"],
                component_speedup_by_method={
                    key: medians["fp32_reduce_scatter"] / seconds
                    for key, seconds in medians.items()
                },
                maximum_partition_relative_l2=maximum_error,
                logical_interhost_bytes_per_rank=interhost_bytes,
                logical_bytes_sent_per_rank=logical_bytes,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
