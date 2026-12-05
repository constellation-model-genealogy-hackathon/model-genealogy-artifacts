"""Exchange original BF16 gradients and form each ZeRO partition in FP32."""

from bisect import bisect_right

import torch
import torch.distributed as dist

WIRE_BYTES = 32 << 20


class HostGradientCache:
    """Accumulate selected dense gradients locally until the last scoring round."""

    def __init__(self, parameters, budget, group, max_wire_bytes):
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.tile = max_wire_bytes // (4 * self.world)
        if self.tile < 1:
            raise ValueError("Gradient buffer must fit one FP32 value per rank")
        left = budget
        self.selected = set()
        for p in sorted(parameters, key=lambda p: (-p.ds_numel, p.ds_id)):
            size = p.ds_numel * 4
            if 0 < size <= left:
                self.selected.add(p.ds_id)
                left -= size
        if not self.selected:
            raise ValueError("Host gradient budget cannot fit any trainable tensor")
        self.pending = {}
        self.stats = dict(
            host_cache_selected_bytes=budget - left,
            host_cache_pending_bytes=0,
            host_cache_peak_bytes=0,
            host_cache_deferred_visits=0,
            host_cache_remote_bytes=0,
            host_cache_flushes=0,
            host_cache_collectives=0,
            full_fp32_input_bytes=0,
        )

    def partition(self, param, final):
        grad = param.grad.detach().reshape(-1)
        if grad.dtype != torch.bfloat16 or grad.numel() != param.ds_numel:
            raise ValueError(
                "Host accumulation requires the full original BF16 gradient"
            )
        width = param.partition_numel()
        owned = max(0, min(width, grad.numel() - self.rank * width))
        accumulator = self.pending.get(param.ds_id)
        if accumulator is None:
            accumulator = torch.empty(grad.numel(), device="cpu", dtype=torch.float32)
            self.pending[param.ds_id] = accumulator
            self.stats["host_cache_pending_bytes"] += grad.numel() * 4
            self.stats["host_cache_peak_bytes"] = max(
                self.stats["host_cache_peak_bytes"],
                self.stats["host_cache_pending_bytes"],
            )
            first = True
        else:
            first = False
        # Bound device-to-host staging even for Gemma's tied embedding. Blocking
        # copies respect DeepSpeed's current reduction stream before it reuses grad.
        for start in range(0, grad.numel(), self.tile * self.world):
            end = min(start + self.tile * self.world, grad.numel())
            source = grad[start:end].to("cpu")
            store = accumulator[start:end]
            if first:
                store.copy_(source)
            else:
                store.add_(source)
        result = grad.new_zeros(owned, dtype=torch.float32)
        if not final:
            self.stats["host_cache_deferred_visits"] += 1
            return result
        # The trainer expects one unpadded FP32 partition per parameter. Send
        # contiguous rank-major stripes, padding only for the short final owner.
        for start in range(0, width, self.tile):
            stop = min(width, start + self.tile)
            span = stop - start
            host = torch.zeros((self.world, span), dtype=torch.float32, device="cpu")
            for peer in range(self.world):
                begin = peer * width + start
                length = min(span, grad.numel() - begin)
                if length > 0:
                    host[peer, :length].copy_(accumulator[begin : begin + length])
            send = host.to(grad.device).view(-1).div_(self.world)
            receive = grad.new_empty(span, dtype=torch.float32)
            dist.reduce_scatter_tensor(receive, send, group=self.group)
            length = min(span, owned - start)
            if length > 0:
                result[start : start + length].copy_(receive[:length])
            self.stats["host_cache_collectives"] += 1
        self.stats["host_cache_remote_bytes"] += width * (self.world - 1) * 4
        self.stats["full_fp32_input_bytes"] += grad.numel() * 4
        self.stats["host_cache_flushes"] += 1
        self.stats["host_cache_pending_bytes"] -= grad.numel() * 4
        del self.pending[param.ds_id]
        return result


@torch.no_grad()
def owner_average(tensors, group, *, max_wire_bytes=WIRE_BYTES):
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


def install_owner_gradient_reduction(
    engine, *, max_wire_bytes=WIRE_BYTES, host_cache_bytes=0
):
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
    cache = None
    if host_cache_bytes:
        cache = HostGradientCache(parameters, host_cache_bytes, group, max_wire_bytes)
        counts.update(cache.stats, immediate_bf16_input_bytes=0)
        advance = engine.step

        def checked_step(*args, **kwargs):
            pending = torch.tensor(int(bool(cache.pending)), device=engine.device)
            dist.all_reduce(pending, op=dist.ReduceOp.MAX, group=group)
            if pending.item():
                raise RuntimeError("Unflushed host gradients at the optimizer boundary")
            return advance(*args, **kwargs)

        engine.step = checked_step

    def reduce(bucket, communication_dtype):
        if communication_dtype != torch.bfloat16:
            raise ValueError("BF16 exchange requires an original BF16 gradient bucket")
        counts["buckets"] += 1
        counts["unpadded_bf16_bytes"] += sum(p.ds_numel for p in bucket) * 2
        immediate = bucket
        deferred = {}
        if cache is not None:
            immediate = []
            final = optimizer.is_gradient_accumulation_boundary()
            for p in bucket:
                if p.ds_id in cache.selected:
                    deferred[p.ds_id] = cache.partition(p, final)
                else:
                    immediate.append(p)
            counts["logical_remote_send_bytes"] += (
                cache.stats["host_cache_remote_bytes"]
                - counts["host_cache_remote_bytes"]
            )
            counts.update(cache.stats)
            counts["immediate_bf16_input_bytes"] += (
                sum(p.ds_numel for p in immediate) * 2
            )
        grads = [p.grad for p in immediate]
        width = sum((g.numel() + world - 1) // world for g in grads)
        stripe = max_wire_bytes // (2 * world)
        partitions = (
            owner_average(grads, group, max_wire_bytes=max_wire_bytes) if grads else []
        )
        counts["exchanges"] += (width + stripe - 1) // stripe
        counts["logical_remote_send_bytes"] += width * (world - 1) * 2
        if deferred:
            deferred.update(
                (p.ds_id, shard) for p, shard in zip(immediate, partitions, strict=True)
            )
            return [deferred[p.ds_id] for p in bucket]
        return partitions

    setattr(optimizer, method, reduce)
    return counts
