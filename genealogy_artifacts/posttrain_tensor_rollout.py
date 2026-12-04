"""Tensor-parallel Gemma inference on the current ZeRO-3 BF16 partitions."""

from contextlib import ExitStack, contextmanager
from types import MethodType

import torch
import torch.distributed as dist

from .posttrain_weights import GEMMA_TEXT


def tensor_partitions(model, rank, world):
    if model.config.model_type not in GEMMA_TEXT or world < 2:
        raise ValueError(
            "Tensor-parallel rollout requires a distributed Gemma text policy"
        )
    heads = model.config.num_attention_heads
    if heads % world:
        raise ValueError("Gemma query heads must divide evenly across rollout ranks")
    matrices, shared_kv, groups = [], [], []
    for layer in model.base_model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        kv = heads // attn.num_key_value_groups
        if kv % world and world % kv:
            raise ValueError(
                "Gemma KV heads must divide or replicate evenly across rollout ranks"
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
            or rows % world
            or (axis == 1 and cols % world)
            or p.ds_tensor.dtype != torch.bfloat16
            or not p.ds_tensor.is_cuda
            or p.ds_tensor.numel() * world != rows * cols
            or not p.ds_tensor.is_contiguous()
        ):
            raise ValueError(
                "Expected an unbiased, evenly row-partitioned Gemma BF16 projection"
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


@contextmanager
def tensor_views(matrices, shared_kv, groups, world, group=None):
    def reduced(module, x):
        # Match the released BF16 GEMM's FP32 accumulation. Round the result
        # only after all input-column contributions have been added.
        y = torch.mm(
            x.reshape(-1, x.shape[-1]), module.weight.t(), out_dtype=torch.float32
        )
        dist.all_reduce(y, group=group)
        return y.to(x.dtype).view(*x.shape[:-1], y.size(-1))

    with ExitStack() as restore:
        for linear, axis in matrices:
            p = linear.weight
            rows, cols = p.ds_shape
            local = p.ds_tensor.view(rows // world, cols)
            restore.callback(setattr, p, "data", p.data)
            if axis == 1:
                local = column_partition(local, world, group)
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
