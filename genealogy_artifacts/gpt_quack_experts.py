"""Fixed-top-k GPT-OSS experts using the same QuACK dependency as packed FA4."""

from dataclasses import replace
from types import MethodType

import torch
import triton
import triton.language as tl
from cutlass.cutlass_dsl import dsl_user_op
from quack import activation
from quack.gemm_config import default_config
from quack.gemm_interface import gemm_act, gemm_dact, gemm_tuned

from .gpt_grouped_experts import gpu_bias_gradient

GATE = "genealogy_gpt_oss_clipped_swiglu"


@dsl_user_op
def clipped_derivative(x, y, derivative, *, loc=None, ip=None):
    dx, dy, value = activation.dswiglu_oai(x, y, derivative, limit=7.0, loc=loc, ip=ip)
    # QuACK includes the clamp endpoints. The released model's pinned torch
    # backward excludes values exactly at +/-7. The saved inputs are BF16.
    dx = activation._where_le(dx, x, 6.9999995, loc=loc, ip=ip)
    dy = activation._where_abs_le(dy, y, 6.9999995, loc=loc, ip=ip)
    return dx, dy, value


def register_gate():
    from quack import gemm_interface

    if GATE not in gemm_interface.gated_to_pytorch_fn_map:

        def reference(x, y):
            x = x.clamp(max=7.0)
            return x * (1.702 * x).sigmoid() * (y.clamp(-7.0, 7.0) + 1.0)

        gemm_interface.gated_to_pytorch_fn_map[GATE] = reference
        activation.gate_fn_map[GATE] = lambda x, y: activation.swiglu_oai(
            x, y, limit=7.0
        )
        activation.dgate_fn_map[GATE] = clipped_derivative


@triton.jit
def _reduce_routes(
    values,
    inverse,
    scales,
    output,
    K: tl.constexpr,
    D: tl.constexpr,
    SCALED: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    total = tl.full((COLS,), 0.0, tl.float32)
    for j in tl.static_range(K):
        route = row.to(tl.int64) * K + j
        source = tl.load(inverse + route).to(tl.int64)
        x = tl.load(values + source * D + col, mask=col < D, other=0).to(tl.float32)
        if SCALED:
            x = x * tl.load(scales + route).to(tl.float32)
        total += x
    tl.store(output + row.to(tl.int64) * D + col, total, mask=col < D)


def reduce_routes(rows, inverse, scores, scale):
    n, k = scores.shape
    width = rows.size(1)
    result = rows.new_empty((n, width))
    _reduce_routes[(n, triton.cdiv(width, 256))](
        rows, inverse, scores, result, k, width, scale, 256
    )
    return result


@triton.jit
def _routed_bias(
    dout,
    scores,
    b2,
    token_ids,
    score_ids,
    offsets,
    old_ds,
    partial_b,
    partial_s,
    H: tl.constexpr,
    PARTS: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    expert = tl.program_id(0)
    column_block = tl.program_id(1)
    part = tl.program_id(2)
    col = column_block * COLS + tl.arange(0, COLS)
    begin = tl.load(offsets + expert)
    end = tl.load(offsets + expert + 1)
    bias = tl.load(b2 + expert * H + col, mask=col < H, other=0).to(tl.float32)
    accum = tl.full((ROWS, COLS), 0.0, tl.float32)
    for start in range(begin + part * ROWS, end, PARTS * ROWS):
        row = start + tl.arange(0, ROWS)
        tok = tl.load(token_ids + row, mask=row < end, other=0).to(tl.int64)
        score_idx = tl.load(score_ids + row, mask=row < end, other=0).to(tl.int64)
        grad = tl.load(
            dout + tok[:, None] * H + col[None, :],
            mask=(row[:, None] < end) & (col[None, :] < H),
            other=0,
        ).to(tl.float32)
        s = tl.load(scores + score_idx, mask=row < end, other=0).to(tl.float32)
        accum += grad * s[:, None]
        ds = tl.sum(grad * bias[None, :], 1)
        if column_block == 0:
            ds += tl.load(old_ds + row, mask=row < end, other=0).to(tl.float32)
        tl.store(
            partial_s + score_idx * tl.cdiv(H, COLS) + column_block, ds, mask=row < end
        )
    tl.store(
        partial_b + (expert * PARTS + part) * H + col, tl.sum(accum, 0), mask=col < H
    )


def _project(hidden, weight, offsets, config, bias=None):
    result = hidden.new_empty((hidden.size(0), weight.size(-1)))
    gemm_tuned.fn(
        hidden, weight, result, bias=bias, cu_seqlens_m=offsets, config=config
    )
    return result


class RoutedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, experts, scores, up, up_bias, down, down_bias, config):
        ctx.config = config
        routes = experts.numel()
        # Sort integer IDs on device. Routing and the variable-length GEMMs
        # accept empty experts and repeated token IDs.
        _, order = experts.flatten().sort(stable=True)
        order = order.int()
        inverse = torch.empty_like(order)
        inverse.scatter_(
            0,
            order.long(),
            torch.arange(routes, device=order.device, dtype=torch.int32),
        )
        token = order // scores.size(1)
        bins = torch.zeros(up.size(0) + 1, dtype=torch.int32, device=order.device)
        bins.scatter_add_(0, experts.flatten().long() + 1, torch.ones_like(order))
        offsets = bins.cumsum(0, dtype=torch.int32)
        pre = hidden.new_empty((routes, up.size(2)))
        act = hidden.new_empty((routes, down.size(1)))
        gemm_act(
            hidden,
            up,
            activation=GATE,
            cu_seqlens_m=offsets,
            A_idx=token,
            preact_out=pre,
            postact_out=act,
            bias=up_bias,
            store_preact=True,
            tuned=False,
            config=config,
        )
        projected = _project(act, down, offsets, config, bias=down_bias)
        ctx.save_for_backward(
            hidden, pre, scores, up, down, down_bias, offsets, token, order, inverse
        )
        ctx.buffers = (
            getattr(up, "_sft_expert_gradient", None),
            getattr(down, "_sft_expert_gradient", None),
        )
        return reduce_routes(projected, inverse, scores, True)

    @staticmethod
    def backward(ctx, grad):
        hidden, pre, scores, up, down, bias, offsets, tokens, order, inverse = (
            ctx.saved_tensors
        )
        grad = grad.contiguous()
        dh = torch.empty_like(pre)
        da = pre.new_empty((pre.shape[0], down.size(1)))
        db = torch.empty_like(bias)
        ds = torch.empty_like(scores).view(-1)
        _, _, linear_score_grad = gemm_dact(
            grad,
            down.mT,
            PreAct=pre,
            activation=GATE,
            dx_out=dh,
            postact_out=da,
            colvec_scale=scores.view(-1)[order],
            colvec_reduce=True,
            cu_seqlens_m=offsets,
            A_idx=tokens,
            dynamic_scheduler=False,
            tuned=False,
            config=ctx.config,
        )
        count, width = bias.shape
        parts = min(16, max(1, triton.cdiv(order.numel(), count * 64)))
        columns = triton.cdiv(width, 128)
        partial_b = torch.empty(
            (count, parts, width), device=grad.device, dtype=torch.float32
        )
        partial_s = torch.empty(
            (order.numel(), columns), device=grad.device, dtype=torch.float32
        )
        _routed_bias[(count, columns, parts)](
            grad,
            scores,
            bias,
            tokens,
            order,
            offsets,
            linear_score_grad.contiguous(),
            partial_b,
            partial_s,
            width,
            parts,
            16,
            128,
            num_warps=4,
        )
        db.copy_(partial_b.sum(dim=1))
        torch.sum(partial_s, dim=1, out=ds, dtype=ds.dtype)
        dx = _project(dh, up.mT, offsets, ctx.config)
        dx = reduce_routes(dx, inverse, scores, False)

        def wgrad(left, right, buf, transpose):
            value = (
                left.new_empty((count, left.size(-1), right.size(-1)))
                if buf is None
                else (buf.mT if transpose else buf)
            )
            gemm_tuned.fn(
                left.T,
                right,
                value,
                cu_seqlens_k=offsets,
                A_idx=tokens,
                add_to_output=buf is not None,
                config=ctx.config,
            )
            if buf is not None:
                return None
            return value.mT if transpose else value

        du = wgrad(hidden, dh, ctx.buffers[0], False)
        dd = wgrad(grad, da, ctx.buffers[1], True)
        return (
            dx,
            None,
            ds.view_as(scores),
            du,
            gpu_bias_gradient(dh, offsets[1:]).to(dh.dtype),
            dd,
            db,
            None,
        )


def execute(module, hidden_states, router_indices, routing_weights):
    return RoutedExperts.apply(
        hidden_states,
        router_indices,
        # The fused gate derivative reads one 32-bit route scale per assignment.
        # Autograd casts its derivative back to the released router's dtype.
        routing_weights.float().contiguous(),
        module.gate_up_proj,
        module.gate_up_proj_bias,
        module.down_proj,
        module.down_proj_bias,
        getattr(module, "_sft_gemm_config", None),
    )


def hopper_tile_config(tile, device):
    if tile is None:
        return None
    config = default_config(device)
    if tile != "128x160" or config.device_capacity != 9:
        raise ValueError("The 128x160 GPT-OSS expert tile requires Hopper")
    return replace(config, tile_m=128, tile_n=160, pingpong=True)


def install_quack_experts(model, *, tile=None):
    register_gate()
    if model.config.model_type != "gpt_oss":
        raise ValueError("QuACK routed experts require GPT-OSS")
    config = hopper_tile_config(tile, torch.device("cuda", torch.cuda.current_device()))
    for layer in model.base_model.layers:
        m = layer.mlp.experts
        m._sft_gemm_config = config
        if (m.alpha, m.limit) != (1.702, 7.0):
            raise ValueError("GPT-OSS gate differs from released bounds")
        for parameter in (m.gate_up_proj, m.down_proj):
            parameter._sft_direct_expert = True
        m.forward = MethodType(execute, m)
