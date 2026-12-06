"""Full-weight Gemma tensor parallelism with sequence-sharded residuals."""

from types import MethodType

import torch
from transformers.initialization import no_init_weights

from genealogy_artifacts.posttrain_mfu import sft_work
from genealogy_artifacts.posttrain_updates import prepare_fused_sft
from genealogy_artifacts.posttrain_weights import (
    TensorFiles,
    construct_sharded_model,
    layout,
    read_config,
    read_parameter,
)

from ..attention import fa4_runtime
from .attention import qualify, register
from .ops import ColumnProjections, Gather, RowLinear, VocabLoss, vocab_embedding


def load(path, device, rank, world, group, loss_scale):
    config = read_config(path)
    if config.get_text_config().model_type not in (
        "gemma4_text",
        "gemma4_unified_text",
    ):
        raise ValueError("Tensor SFT requires a released Gemma 4 text backbone")
    with no_init_weights():
        model = construct_sharded_model(config)
    model.tie_weights()
    base, cfg = model.base_model, model.config
    assert not model.is_gradient_checkpointing and cfg.tie_word_embeddings
    assert not cfg.num_kv_shared_layers and not getattr(
        cfg, "hidden_size_per_layer_input", 0
    )
    assert not cfg.attention_bias and cfg.final_logit_softcapping == 30.0
    work = sft_work(model)
    nparam = sum(p.numel() for p in model.parameters())
    files = TensorFiles(path, config)
    entries = layout(model, files)
    axes = {base.embed_tokens.weight: 0}
    kv_slices = {}
    assert base.embed_tokens.weight is model.lm_head.weight
    for layer in base.layers:
        attn = layer.self_attn
        for mod in (attn.q_proj, layer.mlp.up_proj, layer.mlp.gate_proj):
            axes[mod.weight] = 0
            mod.out_features //= world
        for mod in (attn.o_proj, layer.mlp.down_proj):
            axes[mod.weight] = 1
            mod.in_features //= world
        for mod in (attn.k_proj, attn.v_proj):
            if mod is None:
                continue
            kv = mod.out_features // attn.head_dim
            if kv % world == 0:
                axes[mod.weight] = 0
                mod.out_features //= world
            elif world % kv:
                raise ValueError(f"Cannot partition {kv} KV heads over {world} ranks")
            elif kv > 1:
                # With TP8, each 31B global KV head serves two consecutive query
                # shards. Keep the released projection replicated and select the
                # head here. Its FP32 gradient is summed across the tensor group.
                first = rank // (world // kv) * attn.head_dim
                kv_slices[mod] = slice(first, first + attn.head_dim)
                mod.out_features = attn.head_dim
        attn.num_key_value_groups = attn.q_proj.out_features // attn.k_proj.out_features
    with torch.no_grad():
        for buf, names in entries:
            value = read_parameter(files, names, buf.shape, buf.dtype)
            if buf in axes:
                dim = axes[buf]
                assert value.shape[dim] % world == 0
                value = value.chunk(world, dim=dim)[rank]
            buf.data = value.to(device, copy=True).contiguous()
    # Non-persistent rotary frequencies and embedding scales are initialized by HF.
    model.to(device).train()
    assert all(
        p.requires_grad and p.dtype == torch.bfloat16 for p in model.parameters()
    )
    assert not any(getattr(m, "gradient_checkpointing", False) for m in model.modules())
    model._gemma_tensor_axes = axes
    replicated = {p for p in model.parameters() if p not in axes}
    model.set_attn_implementation(register())
    prepare_fused_sft(model)
    kernels = {}
    for layer in base.layers:
        attn = layer.self_attn
        h, kv = (
            attn.q_proj.out_features // attn.head_dim,
            attn.k_proj.out_features // attn.head_dim,
        )
        selected = qualify(
            device, h, kv, attn.head_dim, attn.sliding_window, loss_scale
        )
        assert kernels.setdefault(attn.layer_type, selected) == selected
        # Row-parallel projections return the rank's portion of the residual.
        for linear in (attn.o_proj, layer.mlp.down_proj):

            def reduce_scatter(module, x):
                return RowLinear.apply(x, module.weight, group)

            linear.forward = MethodType(reduce_scatter, linear)
        eager_attn = attn.forward
        projections = tuple(
            mod for mod in (attn.q_proj, attn.k_proj, attn.v_proj) if mod is not None
        )

        # Keep the released attention's position, KV sharing and GQA logic.
        # It reads the gathered shape and consumes each projection once.
        def projected(linear, hidden_states):
            source, result = linear._current_projection
            assert source is hidden_states
            return result

        for linear in projections:
            linear.forward = MethodType(projected, linear)

        def attention(
            module,
            hidden_states,
            original=eager_attn,
            projections=projections,
            **kwargs,
        ):
            full, *values = ColumnProjections.apply(
                hidden_states, group, *(m.weight for m in projections)
            )
            try:
                for linear, value in zip(projections, values, strict=True):
                    if linear in kv_slices:
                        value = value[..., kv_slices[linear]]
                    linear._current_projection = (full, value)
                return original(full, **kwargs)
            finally:
                for linear in projections:
                    del linear._current_projection

        attn.forward = MethodType(attention, attn)

        def sharded_mlp(module, x):
            _, gate, up = ColumnProjections.apply(
                x, group, module.gate_proj.weight, module.up_proj.weight
            )
            if x.is_cuda:
                from liger_kernel.transformers.functional import liger_geglu

                features = liger_geglu(gate, up)
            else:
                features = module.act_fn(gate) * up
            return module.down_proj(features)

        layer.mlp.forward = MethodType(sharded_mlp, layer.mlp)
    runtime = {
        **fa4_runtime(device),
        "kernel_backend": "tensor_parallel_per_layer",
        "layers": kernels,
    }
    return model, replicated, nparam, work, runtime


def objective(model, batch, rank, chunk, group):
    base = model.base_model
    emb = base.embed_tokens
    x = vocab_embedding(
        batch["input_ids"], emb.weight, emb.embed_scale, rank, emb.padding_idx, group
    )
    pos, masks = batch["position_ids"], batch["attention_mask"]
    kinds = ("full_attention", "sliding_attention")
    rotary = {kind: base.rotary_emb(x, pos, kind) for kind in kinds}
    state = {}
    for layer in base.layers:
        kind = layer.self_attn.layer_type
        x = layer(
            x,
            shared_kv_states=state,
            position_ids=pos,
            position_embeddings=rotary[kind],
            attention_mask=masks[kind],
            use_cache=False,
        )
    full = Gather.apply(base.norm(x), group)
    selected = full[0, batch["loss_hidden_positions"]]
    return VocabLoss.apply(
        selected,
        model.lm_head.weight,
        batch["loss_targets"],
        model.config.final_logit_softcapping,
        chunk,
        group,
    )
