"""Graph-capturable summed Liger loss for a bias-free BF16 vocabulary projection."""

import torch


@torch.library.custom_op("genealogy::bf16_sft_loss_partials", mutates_args=())
def _partials(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, multiplier: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton
    from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
    from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

    rows, width = hidden.shape
    vocab = weight.shape[0]
    if (
        hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden.device.type != "cuda"
        or not rows
        or multiplier < 1
    ):
        raise ValueError("Static SFT loss requires positive-sized CUDA BF16 inputs")
    chunks = triton.cdiv(vocab, multiplier * width)
    size = min(rows, triton.next_power_of_2(triton.cdiv(rows, chunks)))
    workspace = hidden.new_empty((size, vocab))
    losses = hidden.new_zeros((rows,), dtype=torch.float32)
    grad_hidden = torch.empty_like(hidden)
    grad_weight = torch.zeros_like(weight)
    # Liger's unweighted sum uses neither denominator. Keeping both on the
    # host avoids a device-to-host count while capturing the CUDA graph.
    for start in range(0, rows, size):
        end = min(start + size, rows)
        logits = workspace[: end - start]
        torch.mm(hidden[start:end], weight.T, out=logits)
        labels = targets[start:end].contiguous()
        liger_cross_entropy_kernel[(end - start,)](
            X_ptr=logits,
            X_stride=logits.stride(0),
            Y_ptr=labels,
            Y_stride=1,
            weight_ptr=None,
            loss_ptr=losses[start:end],
            z_loss_ptr=None,
            loss_stride=1,
            token_accuracy_ptr=None,
            token_accuracy_stride=0,
            predicted_tokens_ptr=None,
            predicted_tokens_stride=0,
            n_cols=vocab,
            n_non_ignore=1,
            sum_non_ignore_weight=1,
            weight_sum=0.0,
            ignore_index=-100,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="sum",
            softcap=None,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=True,
            BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
            num_warps=32,
        )
        torch.mm(logits, weight, out=grad_hidden[start:end])
        torch.addmm(grad_weight, logits.T, hidden[start:end], out=grad_weight)
    return losses.sum(), grad_hidden, grad_weight


@_partials.register_fake
def _fake_partials(hidden, weight, targets, multiplier):
    return (
        hidden.new_empty((), dtype=torch.float32),
        torch.empty_like(hidden),
        torch.empty_like(weight),
    )


class _SummedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, multiplier):
        loss, grad_hidden, grad_weight = _partials(hidden, weight, targets, multiplier)
        ctx.save_for_backward(grad_hidden, grad_weight)
        return loss

    @staticmethod
    def backward(ctx, scale):
        dh, dw = ctx.saved_tensors
        # Liger's scalar multiply kernel promotes to FP32 before rounding.
        return (
            (dh.float() * scale).to(dh.dtype),
            (dw.float() * scale).to(dw.dtype),
            None,
            None,
        )


def static_sft_loss(hidden, weight, targets, multiplier):
    return _SummedLoss.apply(hidden, weight, targets, multiplier)
