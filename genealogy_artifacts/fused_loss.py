"""Supervised-position fused linear cross-entropy for dense text LM heads."""

from types import MethodType

from torch.autograd.profiler import record_function
from torch.distributed.tensor import DTensor
from transformers.modeling_outputs import CausalLMOutputWithPast


def patch_fused_loss(model, kernel=None, *, chunk_multiplier=1):
    if kernel is None:
        from liger_kernel.transformers.functional import (
            liger_fused_linear_cross_entropy,
        )

        def kernel(weight, hidden, targets, *, bias, softcap=None):
            return liger_fused_linear_cross_entropy(
                hidden,
                weight,
                targets,
                bias=bias,
                softcap=softcap,
                reduction="sum",
                chunk_mem_const=chunk_multiplier,
            )

    config = model.config
    softcap = getattr(config, "final_logit_softcapping", None)
    if (
        getattr(config, "logit_scale", None) not in (1.0, None)
        or getattr(config, "output_multiplier", None) not in (1.0, None)
        or (
            softcap is not None
            and (
                config.model_type not in {"gemma4_text", "gemma4_unified_text"}
                or softcap <= 0
            )
        )
        or getattr(config, "output_router_logits", False)
    ):
        raise ValueError("Fused loss requires an unscaled dense language model head")
    original_forward = model.forward
    head = model.get_output_embeddings()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        num_items_in_batch=None,
        loss_hidden_positions=None,
        loss_targets=None,
        **kwargs,
    ):
        if labels is None and loss_targets is None and loss_hidden_positions is None:
            return original_forward(
                input_ids=input_ids, attention_mask=attention_mask, **kwargs
            )
        if labels is not None or loss_targets is None or loss_hidden_positions is None:
            raise ValueError("Fused loss requires predictor positions and targets")
        kwargs.pop("use_cache", None)
        features = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **kwargs,
        ).last_hidden_state
        if features.ndim != 3 or features.shape[0] != 1:
            raise ValueError("Fused loss expects one flattened pack")
        weight, bias = head.weight, head.bias
        if isinstance(weight, DTensor):
            weight = weight.full_tensor()
        if isinstance(bias, DTensor):
            bias = bias.full_tensor()
        if loss_targets.numel():
            if isinstance(loss_hidden_positions, slice):
                hidden = features[0, loss_hidden_positions]
            else:
                hidden = features[0].index_select(0, loss_hidden_positions)
            # The gather owns its compact tensor, so the decoder output
            # storage can be reclaimed before allocating logits.
            del features
            with record_function("distill.fused_linear_cross_entropy"):
                options = {"softcap": softcap} if softcap is not None else {}
                total = kernel(
                    weight, hidden, loss_targets, bias=bias, **options
                ).float()
        else:
            # Preserve gradients on a rank padding the final global batch.
            total = features[0, 0, 0].float() * 0 + weight[0, 0].float() * 0
            if bias is not None:
                total = total + bias[0].float() * 0
        denominator = (
            num_items_in_batch
            if num_items_in_batch is not None
            else max(loss_targets.numel(), 1)
        )
        return CausalLMOutputWithPast(loss=total / denominator)

    model.forward = MethodType(forward, model)
