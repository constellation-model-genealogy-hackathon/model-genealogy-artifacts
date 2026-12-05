"""Tensor-parallel Gemma and Llama inference on the current ZeRO-3 BF16 partitions."""

from contextlib import ExitStack, contextmanager
from types import MethodType

import torch
import torch.distributed as dist

from .posttrain_weights import GEMMA_TEXT


def tensor_partitions(model, rank, world, *, shard_world=None):
    if model.config.model_type not in {*GEMMA_TEXT, "llama"} or world < 2:
        raise ValueError(
            "Tensor-parallel rollout requires a distributed Gemma or Llama text policy"
        )
    trainer_world = world if shard_world is None else shard_world
    heads = model.config.num_attention_heads
    if heads % world:
        raise ValueError("Policy query heads must divide evenly across rollout ranks")
    matrices, shared_kv, groups = [], [], []
    for layer in model.base_model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        kv = heads // attn.num_key_value_groups
        if kv % world and world % kv:
            raise ValueError(
                "Policy KV heads must divide or replicate evenly across rollout ranks"
            )
        groups.append((attn, (heads // world) // max(1, kv // world)))
        matrices.extend(
            (
                (attn.q_proj, 0),
                (attn.o_proj, 1),
                (mlp.gate_proj, 0),
                (mlp.up_proj, 0),
                (mlp.down_proj, 1),
            )
        )
        for linear in (getattr(attn, "k_proj", None), getattr(attn, "v_proj", None)):
            if linear is None:
                continue
            if kv >= world:
                matrices.append((linear, 0))
            elif kv > 1:
                start = rank // (world // kv) * attn.head_dim
                shared_kv.append((linear, slice(start, start + attn.head_dim)))
    for linear, axis in matrices:
        p = linear.weight
        rows, cols = p.ds_shape
        if (
            linear.bias is not None
            or rows % trainer_world
            or rows % world
            or (axis == 1 and cols % world)
            or p.ds_tensor.dtype != torch.bfloat16
            or (shard_world is None and not p.ds_tensor.is_cuda)
            or p.ds_tensor.numel() * trainer_world != rows * cols
            or not p.ds_tensor.is_contiguous()
        ):
            raise ValueError(
                "Expected an unbiased, evenly row-partitioned BF16 projection"
            )
    matrix_ids = {id(linear.weight) for linear, _ in matrices}
    shared = [p for p in model.parameters() if id(p) not in matrix_ids]
    return matrices, shared_kv, groups, shared


def column_partition(local_rows, world, group):
    """Exchange ZeRO output rows once per rollout to form input-column shards."""
    rows, cols = local_rows.shape
    send = local_rows.view(rows, world, cols // world).transpose(0, 1).contiguous()
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    return receive.view(rows * world, cols // world)


def replica_matrix_partition(local_rows, axis, rank, trainer_world, width):
    """Send each global ZeRO row fragment directly to its node-local TP owners."""
    replicas = trainer_world // width
    rows, cols = local_rows.shape
    if axis == 1:
        # Each destination needs its input columns from every source rank.
        columns = local_rows.view(rows, width, cols // width).transpose(0, 1)
        send = columns.repeat(replicas, 1, 1).contiguous()
        receive = torch.empty_like(send)
        dist.all_to_all_single(receive, send)
        return receive.view(rows * trainer_world, cols // width)
    if replicas == 1:
        return local_rows
    elements = local_rows.numel()
    owner = rank // replicas
    send_sizes = [
        elements if dest % width == owner else 0 for dest in range(trainer_world)
    ]
    recv_sizes = [
        elements if src // replicas == rank % width else 0
        for src in range(trainer_world)
    ]
    send = local_rows.flatten().repeat(replicas)
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, recv_sizes, send_sizes)
    return receive.view(rows * replicas, cols)


def hierarchical_matrix_partition(local_rows, axis, rank, world, width, group, turn):
    """Send each ZeRO fragment once per host, then fan out the TP shard locally."""
    local_replicas = dist.get_world_size(group)
    local_world = local_replicas * width
    hosts = world // local_world
    replicas = world // width
    rows, cols = local_rows.shape
    tensor_rank = rank % width
    # Rotate the receivers across local replicas to distribute NIC and HBM work.
    first_receiver = (turn % local_replicas) * width
    receiver = (rank // local_world) * local_world + first_receiver + tensor_rank
    elements = local_rows.numel()
    if axis == 1:
        columns = local_rows.view(rows, width, cols // width).transpose(0, 1)
        send = columns.repeat(hosts, 1, 1).flatten()
        part = elements // width
        sends = [
            part if first_receiver <= dst % local_world < first_receiver + width else 0
            for dst in range(world)
        ]
        receives = [part if rank == receiver else 0] * world
        shape = (rows * world, cols // width)
    else:
        row_owner = rank // replicas
        send = local_rows.flatten().repeat(hosts)
        sends = [
            elements if dst % local_world == first_receiver + row_owner else 0
            for dst in range(world)
        ]
        receives = [
            elements if rank == receiver and src // replicas == tensor_rank else 0
            for src in range(world)
        ]
        shape = (rows * replicas, cols)
    shard = local_rows.new_empty(shape)
    receive = shard.view(-1) if rank == receiver else shard.view(-1)[:0]
    dist.all_to_all_single(receive, send, receives, sends)
    dist.broadcast(shard, src=receiver, group=group)
    return shard


@contextmanager
def tensor_views(
    matrices,
    shared_kv,
    groups,
    world,
    group=None,
    *,
    trainer_rank=None,
    trainer_world=None,
    device=None,
    staging_group=None,
):
    def reduced(module, x):
        # Match the released BF16 GEMM's FP32 accumulation. Round the result
        # only after all input-column contributions have been added.
        inputs = x.reshape(-1, x.shape[-1])
        if inputs.is_cuda:
            y = torch.mm(inputs, module.weight.t(), out_dtype=torch.float32)
        else:
            # CPU reference runs emulate CUDA's BF16-input, FP32-output GEMM.
            y = torch.mm(inputs.float(), module.weight.t().float())
        dist.all_reduce(y, group=group)
        return y.to(x.dtype).view(*x.shape[:-1], y.size(-1))

    with ExitStack() as restore:
        for index, (linear, axis) in enumerate(matrices):
            p = linear.weight
            rows, cols = p.ds_shape
            if trainer_world is None:
                local = p.ds_tensor.view(rows // world, cols)
                if axis == 1:
                    local = column_partition(local, world, group)
            else:
                fragment = p.ds_tensor.view(rows // trainer_world, cols).to(device)
                if staging_group is None:
                    local = replica_matrix_partition(
                        fragment, axis, trainer_rank, trainer_world, world
                    )
                else:
                    local = hierarchical_matrix_partition(
                        fragment,
                        axis,
                        trainer_rank,
                        trainer_world,
                        world,
                        staging_group,
                        index,
                    )
                del fragment
            restore.callback(setattr, p, "data", p.data)
            if axis == 1:
                if "forward" in vars(linear):
                    restore.callback(setattr, linear, "forward", linear.forward)
                else:
                    restore.callback(delattr, linear, "forward")
                linear.forward = MethodType(reduced, linear)
            p.data = local
        for linear, rows in shared_kv:
            p = linear.weight
            restore.callback(setattr, p, "data", p.data)
            p.data = p.data[rows]
        for attn, count in groups:
            restore.callback(
                setattr, attn, "num_key_value_groups", attn.num_key_value_groups
            )
            attn.num_key_value_groups = count
        yield
