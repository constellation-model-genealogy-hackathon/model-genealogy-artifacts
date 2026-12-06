"""Fixed-shape Apertus training graph with explicit pack and label tensor inputs."""

from types import MethodType

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .static_sft_loss import static_sft_loss


@torch.library.custom_op("genealogy::last_dim_mean", mutates_args=())
def _last_dim_mean(value: torch.Tensor) -> torch.Tensor:
    # Keep the same FP32 reduction order as the released RMSNorm.
    return value.mean(dim=-1, keepdim=True)


@_last_dim_mean.register_fake
def _fake_mean(value):
    return value.new_empty((*value.shape[:-1], 1))


def _save_mean_shape(ctx, inputs, output):
    ctx.shape = inputs[0].shape


def _mean_backward(ctx, grad):
    return grad.expand(ctx.shape) / ctx.shape[-1]


_last_dim_mean.register_autograd(_mean_backward, setup_context=_save_mean_shape)


def preserve_apertus_rms_reduction(model):
    from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5TextRMSNorm

    def norm(module, hidden):
        value = hidden.float()
        variance = _last_dim_mean(value.square())
        normalized = value * torch.rsqrt(variance + module.variance_epsilon)
        return module.weight * normalized.to(hidden.dtype)

    for module in model.modules():
        if isinstance(module, Apertus1p5TextRMSNorm):
            module.forward = MethodType(norm, module)


def install_static_apertus(model, pack_size, chunk_multiplier, *, replay=True):
    """Compile the numerical model before installing the root sharder."""
    if model.config.model_type != "apertus1p5_text":
        raise ValueError("This graph requires an Apertus 1.5 text model")
    head = model.get_output_embeddings()
    if head.bias is not None or pack_size < 1 or chunk_multiplier < 1:
        raise ValueError("Expected a bias-free head and positive pack and chunk sizes")
    normal_forward = model.forward
    preserve_apertus_rms_reduction(model)

    def numerical(ids, positions, mask, selected, targets):
        features = model.base_model(
            input_ids=ids,
            position_ids=positions,
            attention_mask=mask,
            use_cache=False,
            return_dict=False,
        )[0]
        hidden = features[0].index_select(0, selected)
        return static_sft_loss(hidden, head.weight, targets, chunk_multiplier)

    compiled = torch.compile(
        numerical,
        fullgraph=True,
        dynamic=False,
        options={
            "triton.cudagraphs": replay,
            "emulate_precision_casts": True,
        },
    )

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        loss_hidden_positions=None,
        loss_targets=None,
        num_items_in_batch=None,
        **kwargs,
    ):
        if loss_targets is None or not self.training:
            if num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = num_items_in_batch
            if loss_targets is not None:
                kwargs.update(
                    loss_hidden_positions=loss_hidden_positions,
                    loss_targets=loss_targets,
                )
            return normal_forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                **kwargs,
            )
        if input_ids.shape != (1, pack_size) or attention_mask is None:
            raise ValueError(
                "Static Apertus SFT requires an explicitly padded document pack"
            )
        size = loss_targets.numel()
        if isinstance(loss_hidden_positions, slice):
            selected = torch.arange(
                loss_hidden_positions.start,
                loss_hidden_positions.stop,
                device=input_ids.device,
            )
        else:
            selected = loss_hidden_positions
        if selected is None or selected.shape != (size,) or size > pack_size:
            raise ValueError("Invalid supervised predictor positions for this pack")
        selected = F.pad(selected, (0, pack_size - size))
        targets = F.pad(loss_targets, (0, pack_size - size), value=-100)
        total = compiled(input_ids, position_ids, attention_mask, selected, targets)
        count = num_items_in_batch if num_items_in_batch is not None else max(1, size)
        return CausalLMOutputWithPast(loss=total / count)

    model.forward = MethodType(forward, model)
