"""Full-weight untied decoder SFT with resident pipeline stages and FP32 AdamW."""

from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import GenerationConfig
from transformers.initialization import no_init_weights

from .attention import FLEX_FA4, register_packed_attention
from .pipeline_activations import ActivationBudget, SavedSlot
from .pipeline_adam import PipelineAdamW
from .pipeline_parallel import pipeline, token_limited_groups
from .posttrain_mfu import sft_work
from .posttrain_updates import (
    packed_sft_batch,
    packed_sft_window,
    prepare_fused_sft,
    prepare_sequence_llama,
)
from .posttrain_weights import (
    TensorFiles,
    construct_sharded_model,
    layout,
    read_config,
    read_parameter,
    save_sidecars,
)
from .posttrain_zero3 import export_fingerprint, sft_plan, sync_directory, sync_file
from .recipe import new_directory, write_json


class DecoderPipeline:
    def can_continue(self, stage):
        # Compare all execution settings, including any introduced by future recipes.
        scheduling = {
            "name",
            "steps",
            "mix",
            "batch_sizes",
            "batch_size",
            "micro_batch_size",
            "lr",
            "schedule",
            "warmup_steps",
            "export_at",
            "checkpoint_every",
            "final_draw_targets",
        }
        return all(
            self.spec.get(key) == stage.get(key)
            for key in (self.spec.keys() | stage.keys()) - scheduling
        )

    def start_next_stage(self, stage):
        self.adam.reset_from_weights()
        self.spec = stage

    def __init__(self, source, mesh, channels, spec):
        self.mesh, self.channels = mesh, channels
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.spec = spec
        config = read_config(source, quantized=None)
        packed_weights = getattr(config, "quantization_config", None) is not None
        if packed_weights:
            del config.quantization_config
        ends = spec["pipeline_stage_ends"]
        self.gpt_oss = config.model_type == "gpt_oss"
        if (
            config.model_type not in ("llama", "gpt_oss")
            or (self.gpt_oss != bool(spec.get("native_sink_fa4")))
            or (not self.gpt_oss and config.hidden_act != "silu")
            or config.tie_word_embeddings
            or getattr(config, "attention_dropout", 0)
            or len(ends) != mesh.world
            or ends[-1] != config.num_hidden_layers
            or spec["context"] > config.max_position_embeddings
        ):
            raise ValueError(
                "Pipeline partition and attention kernel must match the untied decoder"
            )
        with no_init_weights():
            self.model = construct_sharded_model(config)
        model = self.model
        if (Path(source) / "generation_config.json").is_file():
            model.generation_config = GenerationConfig.from_pretrained(
                source, local_files_only=True
            )
        files = TensorFiles(source, config)
        entries = layout(model, files, quantized=packed_weights)
        self.tensor_count = len(entries)
        self.work = sft_work(model)
        register_packed_attention(FLEX_FA4)
        model.set_attn_implementation(FLEX_FA4)
        if self.gpt_oss:
            from .gpt_grouped_experts import install_grouped_experts

            prepare_fused_sft(model)
            if spec.get("quack_routed_experts"):
                from .gpt_quack_experts import install_quack_experts

                install_quack_experts(model, tile=spec.get("quack_hopper_tile"))
            else:
                install_grouped_experts(
                    model, fused_activation=spec.get("fused_expert_activation", False)
                )
        else:
            prepare_sequence_llama(model, 1, config.max_position_embeddings)
        base = model.base_model
        start = 0 if mesh.rank == 0 else ends[mesh.rank - 1]
        base.layers = torch.nn.ModuleList(list(base.layers)[start : ends[mesh.rank]])
        self.attention_types = (
            config.layer_types[start : ends[mesh.rank]]
            if self.gpt_oss
            else [None] * len(base.layers)
        )
        for layer in base.layers:
            layer.self_attn._packed_backend = (
                "SINK_FA4" if self.gpt_oss else "VARLEN_FA4"
            )
        if mesh.rank:
            base.embed_tokens = None
        if mesh.rank + 1 < mesh.world:
            model.lm_head = base.norm = None
        owned = {id(p) for p in (*model.parameters(), *model.buffers())}
        self.entries = []
        for index, (tensor, names) in enumerate(entries, 1):
            if id(tensor) in owned:
                packed_expert = packed_weights and names[0].endswith("_blocks")
                if len(names) != (2 if packed_expert else 1):
                    raise ValueError(
                        "Pipeline export expects untied checkpoint tensors"
                    )
                value = read_parameter(
                    files, names, tensor.shape, tensor.dtype, device=self.device
                )
                tensor.data = value.to(self.device)
                self.entries.append((index, names[0].removesuffix("_blocks"), tensor))
        model.to(self.device).train()
        if spec.get("joined_qkv"):
            from .gpt_joined_attention import install_joined_attention

            install_joined_attention(model)
        self.adam = PipelineAdamW(
            model.parameters(),
            placement=spec.get("optimizer_placement", "cpu"),
            fused_host=spec.get("pipeline_fused_host_adam", False),
            moment_dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[
                spec.get("pipeline_host_moment_dtype", "fp32")
            ],
        )
        self.budget = ActivationBudget(
            model,
            host_limit=spec["pipeline_host_gib"] * 2**30,
            device_reserve=spec["pipeline_reserve_gib"] * 2**30,
        )

    def update(self, batch, dummy_token, lr):
        from liger_kernel.transformers.functional import (
            liger_fused_linear_cross_entropy,
        )

        model, mesh, spec = self.model, self.mesh, self.spec
        info, lanes = sft_plan(batch, spec, 1, window=packed_sft_window(model.config))
        targets, counts, diagnostics, inputs = info
        packs = sorted(
            ([row for _, row in pack] for pack in lanes[0]),
            key=lambda pack: -sum(len(row.tokens) for row in pack),
        )
        lengths = [sum(len(row.tokens) for row in pack) for pack in packs]
        shapes = [(1, n, model.config.hidden_size) for n in lengths]
        self.adam.zero_grad()
        loss = torch.zeros((), device=self.device)
        slots = [SavedSlot(self.budget) for _ in range(mesh.world)]

        def forward(index, hidden):
            packed = packed_sft_batch(
                model, packs[index], dummy_token, native_varlen=True, pin_memory=True
            )
            base = model.base_model
            positions = packed["position_ids"]
            with (
                slots[index % mesh.world].hooks(model, lengths[index]),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                if mesh.rank == 0:
                    hidden = base.embed_tokens(packed["input_ids"])
                rotary = base.rotary_emb(hidden, position_ids=positions)
                for layer, kind in zip(base.layers, self.attention_types, strict=True):
                    mask = packed["attention_mask"]
                    hidden = layer(
                        hidden,
                        attention_mask=mask if kind is None else mask[kind],
                        position_ids=positions,
                        position_embeddings=rotary,
                        use_cache=False,
                    )
                if mesh.rank < mesh.world - 1:
                    return hidden
                hidden = base.norm(hidden)[0]
                selected = packed["loss_hidden_positions"]
                hidden = (
                    hidden[selected]
                    if isinstance(selected, slice)
                    else hidden.index_select(0, selected)
                )
                labels = packed["loss_targets"]
                if labels.numel():
                    value = (
                        liger_fused_linear_cross_entropy(
                            hidden,
                            model.lm_head.weight,
                            labels,
                            reduction="sum",
                            chunk_mem_const=spec.get("fused_loss_chunk_multiplier", 8),
                        ).float()
                        / targets
                    )
                else:
                    value = hidden.sum().float() * 0
                loss.add_(value.detach())
                return value

        for start, end, depth in token_limited_groups(
            lengths, spec["pipeline_live_tokens"], mesh.world
        ):

            def mark(event, index, start=start):
                if event == "backward_end":
                    slots[(start + index) % mesh.world].release()

            pipeline(
                shapes[start:end],
                lambda i, h, start=start: forward(start + i, h),
                self.device,
                torch.bfloat16,
                self.channels,
                mark,
                max_live=depth,
            )
        torch.cuda.synchronize(self.device)
        slots.clear()
        norm = self.adam.step(
            lr=lr,
            weight_decay=spec["weight_decay"],
            max_grad_norm=spec["max_grad_norm"],
        )
        dist.all_reduce(loss)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite pipeline loss")
        return {
            "loss": loss.item(),
            "grad_norm": norm,
            "target_tokens": targets,
            "input_tokens": inputs,
            "sources": counts,
            "packing": diagnostics,
        }

    def export(self, destination, tokenizer, stage_report, provenance):
        mesh, model = self.mesh, self.model
        # All ranks write unique original HF parameter names to shared node scratch.
        with ExitStack() as stack:
            staging = mesh.root(stack.enter_context, new_directory(destination))

            def write_local():
                index = {}
                size = 0
                for i, name, tensor in self.entries:
                    shard = f"model-{i:05d}-of-{self.tensor_count:05d}.safetensors"
                    save_file(
                        {name: tensor.detach().cpu().contiguous()},
                        Path(staging) / shard,
                    )
                    index[name] = shard
                    size += tensor.numel() * tensor.element_size()
                return index, size

            records = mesh.gather(mesh.all(write_local))

            def commit():
                index = {}
                size = 0
                for mapping, local_size in records:
                    if index.keys() & mapping.keys():
                        raise ValueError(
                            "Overlapping tensor ownership in pipeline export"
                        )
                    index.update(mapping)
                    size += local_size
                if len(index) != self.tensor_count:
                    raise ValueError("Pipeline export is missing checkpoint tensors")
                write_json(
                    Path(staging) / "model.safetensors.index.json",
                    {"metadata": {"total_size": size}, "weight_map": index},
                )
                save_sidecars(staging, model.config, tokenizer, model.generation_config)
                write_json(Path(staging) / "report.json", stage_report)
                fingerprint = export_fingerprint(staging)
                write_json(
                    Path(staging) / "export-provenance.json",
                    {**provenance, "fingerprint": fingerprint},
                )
                for path in Path(staging).iterdir():
                    if path.is_file():
                        sync_file(path)
                sync_directory(staging)
                stack.close()
                sync_directory(destination.parent)
                return fingerprint

            return mesh.root(commit)


# Preserve the original import used by existing pipeline runners.
LlamaPipeline = DecoderPipeline
