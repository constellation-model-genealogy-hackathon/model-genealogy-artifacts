"""Use PyTorch's bundled variable-length attention for packed Apertus SFT."""

TORCH_VARLEN = "torch_varlen"


def is_varlen_attention(name):
    return (
        name == TORCH_VARLEN
        or name.startswith("flash_attention_")
        or "flash-attn" in name
    )


def torch_varlen_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    cu_seq_lens_q,
    cu_seq_lens_k,
    max_length_q,
    max_length_k,
    dropout=0.0,
    scaling=None,
    **kwargs,
):
    from torch.nn.attention.varlen import varlen_attn

    if dropout:
        raise ValueError("torch_varlen requires zero attention dropout")
    if attention_mask is not None or query.shape[0] != 1:
        raise ValueError(
            "torch_varlen requires a flattened pack with explicit boundaries"
        )
    output = varlen_attn(
        query[0].transpose(0, 1),
        key[0].transpose(0, 1),
        value[0].transpose(0, 1),
        cu_seq_lens_q,
        cu_seq_lens_k,
        max_length_q,
        max_length_k,
        scale=scaling,
        window_size=(-1, 0),
        enable_gqa=query.shape[1] != key.shape[1],
    )
    return output.unsqueeze(0), None


def register_torch_varlen():
    from transformers.masking_utils import (
        ALL_MASK_ATTENTION_FUNCTIONS,
        flash_attention_mask,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(TORCH_VARLEN, torch_varlen_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(TORCH_VARLEN, flash_attention_mask)
