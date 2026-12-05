"""Exchange original BF16 gradients and form each ZeRO partition in FP32."""

from bisect import bisect_right

import torch
import torch.distributed as dist


@torch.no_grad()
def owner_average(tensors, group, *, max_wire_bytes=32 << 20):
    """Return each local, unpadded partition in DeepSpeed bucket order."""
    if not tensors or any(
        tensor.dtype != torch.bfloat16 or tensor.device != tensors[0].device
        for tensor in tensors
    ):
        raise ValueError("Expected BF16 gradients on one device")
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    stripe = max_wire_bytes // (2 * world)
    if stripe < 1:
        raise ValueError("The exchange buffer must fit one BF16 value per rank")
    flats = [tensor.reshape(-1) for tensor in tensors]
    offsets = [0]
    for flat in flats:
        offsets.append(offsets[-1] + (flat.numel() + world - 1) // world)
    width = offsets[-1]
    device = tensors[0].device
    output = torch.empty(width, dtype=torch.float32, device=device)
    for start in range(0, width, stripe):
        stop = min(width, start + stripe)
        if len(flats) == 1 and flats[0].numel() == world * width:
            send = flats[0].view(world, width)[:, start:stop].contiguous()
        else:
            send = torch.zeros(
                (world, stop - start), dtype=torch.bfloat16, device=device
            )
            destinations, sources = [], []
            first_index = bisect_right(offsets, start) - 1
            last_index = bisect_right(offsets, stop - 1)
            for i in range(first_index, last_index):
                begin = max(start, offsets[i])
                end = min(stop, offsets[i + 1])
                chunk = offsets[i + 1] - offsets[i]
                for owner in range(world):
                    lo = owner * chunk + begin - offsets[i]
                    count = min(end - begin, flats[i].numel() - lo)
                    if count > 0:
                        sources.append(flats[i].narrow(0, lo, count))
                        destinations.append(send[owner].narrow(0, begin - start, count))
            torch._foreach_copy_(destinations, sources)
            del destinations, sources
        receive = torch.empty_like(send)
        dist.all_to_all_single(receive, send, group=group)
        # Stock ZeRO divides before summing. Ordering by sending rank gives a
        # deterministic FP32 reduction and never rounds a partial sum to BF16.
        destination = output[start:stop]
        destination.zero_()
        for peer in range(world):
            destination.add_(receive[peer].float().div_(world))
        del send, receive
    partitions = []
    for i, flat in enumerate(flats):
        chunk = offsets[i + 1] - offsets[i]
        count = max(0, min(chunk, flat.numel() - rank * chunk))
        partitions.append(output.narrow(0, offsets[i], count))
    return partitions


def install_owner_gradient_reduction(engine, *, max_wire_bytes=32 << 20):
    """Replace only this engine's ordinary data-parallel gradient reduce-scatter."""
    optimizer = engine.optimizer
    parameters = [p for p in engine.module.parameters() if p.requires_grad]
    method = "_DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads"
    if not (
        hasattr(optimizer, method)
        and optimizer.reduce_scatter
        and optimizer.all2all_process_group is None
        and optimizer.gradient_predivide_factor == 1
        and parameters
    ):
        raise ValueError("BF16 exchange requires standard unquantized ZeRO-3 reduction")
    group = optimizer._get_param_partition_group(parameters[0])
    world = dist.get_world_size(group)
    if (
        optimizer._gradient_averaging_world_size(parameters, world) != world
        or max_wire_bytes < 2 * world
        or any(
            p.dtype != torch.bfloat16
            or p.ds_tensor.dtype != torch.bfloat16
            or optimizer._get_param_partition_group(p) is not group
            or optimizer._grad_accumulation_dtype(p) != torch.float32
            for p in parameters
        )
    ):
        raise ValueError(
            "BF16 exchange requires one BF16 data group and FP32 accumulation"
        )

    counts = dict(
        buckets=0, exchanges=0, unpadded_bf16_bytes=0, logical_remote_send_bytes=0
    )

    def reduce(bucket, communication_dtype):
        if communication_dtype != torch.bfloat16:
            raise ValueError("BF16 exchange requires an original BF16 gradient bucket")
        grads = [p.grad for p in bucket]
        width = sum((g.numel() + world - 1) // world for g in grads)
        stripe = max_wire_bytes // (2 * world)
        partitions = owner_average(grads, group, max_wire_bytes=max_wire_bytes)
        counts["buckets"] += 1
        counts["exchanges"] += (width + stripe - 1) // stripe
        counts["unpadded_bf16_bytes"] += sum(g.numel() for g in grads) * 2
        counts["logical_remote_send_bytes"] += width * (world - 1) * 2
        return partitions

    setattr(optimizer, method, reduce)
    return counts
