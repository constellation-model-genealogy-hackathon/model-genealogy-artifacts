"""Neighbor-to-neighbor 1F1B for whole, variable-length SFT packs."""

from collections import deque

import torch
import torch.distributed as dist


def edge_channels(device, backend="nccl"):
    """Initialize both directions on every edge before allocating model weights."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    channels = []
    for _ in range(2):
        local_edges = {}
        for left in range(world - 1):
            group = dist.new_group([left, left + 1], backend=backend)
            if left <= rank <= left + 1:
                local_edges[left] = group
                dist.all_reduce(torch.ones(1, device=device), group=group)
        channels.append(local_edges)
    dist.barrier()
    return channels


def pipeline(
    shapes, forward, device, dtype, groups, mark=lambda *args: None, *, max_live=None
):
    """Backpropagate the scalar loss returned by the last rank of each microbatch."""
    rank, world = dist.get_rank(), dist.get_world_size()
    depth = world if max_live is None else max_live
    if not 1 <= depth <= world:
        raise ValueError("Pipeline depth must be between one and the number of ranks")
    saved = deque()
    # Keep each send and its storage alive until the edge can consume the next message.
    pending = {}

    def send(value, peer, direction):
        group = groups[direction][min(rank, peer)]
        if group in pending:
            pending.pop(group)[0].wait()
        payload = value.detach().contiguous()
        pending[group] = (dist.isend(payload, dst=peer, group=group), payload)

    def receive(index, peer, direction):
        value = torch.empty(shapes[index], device=device, dtype=dtype)
        group = groups[direction][min(rank, peer)]
        dist.irecv(value, src=peer, group=group).wait()
        return value

    def forward_one(index):
        mark("fwd_wait", index)
        x = receive(index, rank - 1, 0).requires_grad_() if rank else None
        mark("forward", index)
        y = forward(index, x)
        if rank < world - 1 and (
            tuple(y.shape) != tuple(shapes[index]) or y.dtype != dtype
        ):
            raise ValueError(
                f"Unexpected pipeline activation shape or dtype at pack {index}"
            )
        saved.append((index, x, y))
        mark("forward_end", index)
        if rank < world - 1:
            send(y, rank + 1, 0)

    def backward_one():
        index, x, y = saved.popleft()
        mark("bwd_wait", index)
        gradient = receive(index, rank + 1, 1) if rank < world - 1 else None
        mark("backward", index)
        y.backward(gradient)
        mark("backward_end", index)
        if rank:
            send(x.grad, rank - 1, 1)

    warmup = min(len(shapes), world - rank - 1, depth - 1)
    for index in range(warmup):
        forward_one(index)
    for index in range(warmup, len(shapes)):
        forward_one(index)
        backward_one()
    while saved:
        backward_one()
    for work, _ in pending.values():
        work.wait()


def token_limited_groups(lengths, token_limit, world):
    """Yield adjacent packs with the same permitted number of live activations."""
    if token_limit <= 0 or world <= 0:
        raise ValueError("Token limit and stage count must be positive")
    start = 0
    while start < len(lengths):
        depth = min(world, max(1, token_limit // lengths[start]))
        end = start + 1
        while (
            end < len(lengths)
            and min(world, max(1, token_limit // lengths[end])) == depth
        ):
            end += 1
        yield start, end, depth
        start = end
