"""CUDA graph replay of one-token forwards on a gathered BF16 text policy."""

import traceback
from contextlib import ExitStack, contextmanager
from copy import copy
from time import perf_counter
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.generation.logits_process import (
    LogitsProcessorList,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
)
from transformers.generation.stopping_criteria import (
    EosTokenCriteria,
    MaxLengthCriteria,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .posttrain_prefill import PromptPrefill
from .posttrain_rollouts import sample, trim_responses
from .posttrain_weights import GEMMA_TEXT


@contextmanager
def gemma_rollout_pointwise(model):
    """Fuse native BF16 Gemma norm and tanh GeGLU during gathered inference."""
    from .posttrain_decode_kernel import bf16_geglu, bf16_gelu_table, bf16_gemma_rms

    if (
        model.config.model_type not in GEMMA_TEXT
        or model.config.hidden_activation != "gelu_pytorch_tanh"
    ):
        raise ValueError(
            "Fused rollout pointwise operations require a tanh-GELU Gemma text model"
        )
    if model.device.type != "cuda" or model.dtype != torch.bfloat16:
        raise ValueError("Fused Gemma rollout requires a CUDA BF16 policy")

    gelu_table = bf16_gelu_table(model.device)

    def norm(module, x):
        return bf16_gemma_rms(x, getattr(module, "weight", None), module.eps)

    def mlp(module, x):
        return module.down_proj(
            bf16_geglu(module.gate_proj(x), module.up_proj(x), gelu_table)
        )

    with ExitStack() as restore:

        def bind(module, forward):
            if "forward" in vars(module):
                restore.callback(setattr, module, "forward", module.forward)
            else:
                restore.callback(delattr, module, "forward")
            module.forward = MethodType(forward, module)

        for layer in model.base_model.layers:
            bind(layer.mlp, mlp)
        for module in model.base_model.modules():
            if type(module).__name__ in {"Gemma4RMSNorm", "Gemma4UnifiedRMSNorm"}:
                bind(module, norm)
        yield


class SparseSuppression:
    """Apply a fixed native suppression list using indexed columns."""

    def __init__(self, processor, vocab_size, device):
        ids = processor.suppress_tokens.to(device)
        self.ids = ids[(ids >= 0) & (ids < vocab_size)]

    def __call__(self, input_ids, scores):
        return scores.index_fill(-1, self.ids, -torch.inf)


def prepare_logits_processors(processors, logits):
    if type(processors) is not LogitsProcessorList:
        return processors
    return LogitsProcessorList(
        SparseSuppression(p, logits.size(-1), logits.device)
        if type(p) is SuppressTokensLogitsProcessor
        else p
        for p in processors
    )


def grouped_decode_attention(
    module, query, key, value, attention_mask, *, scaling, dropout=0, **kwargs
):
    """Use query heads in one KV group as the rows of a single small SDPA problem."""
    batch, heads, steps, dim = query.shape
    kv_heads, length = key.shape[1:3]
    if (
        steps != 1
        or dropout
        or heads % kv_heads
        or attention_mask.shape != (batch, 1, 1, length)
    ):
        raise ValueError(
            "Grouped decode requires one query and a shared per-row KV mask"
        )
    # The native masked SDPA adapter repeats each KV head to match the Q heads.
    # Each query is at the same position here and attends to the same KV rows.
    q = query.reshape(batch * kv_heads, 1, heads // kv_heads, dim)
    k = key.reshape(batch * kv_heads, 1, length, dim)
    v = value.reshape(batch * kv_heads, 1, length, dim)
    mask = attention_mask.expand(batch, kv_heads, 1, length).reshape(
        batch * kv_heads, 1, 1, length
    )
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scaling, dropout_p=0.0
    )
    return out.reshape(batch, 1, heads, dim), None


class DecodeCache:
    """Fixed addresses for each native KV geometry. Sliding layers use a ring."""

    def __init__(self, past, batch, capacity, device):
        if isinstance(past, DecodeCache):
            self.slot = past.slot
            self.layers = [
                tuple(t[:batch] for t in layer) if layer else None
                for layer in past.layers
            ]
            return
        self.slot = torch.zeros(1, dtype=torch.long, device=device)
        self.layers = []
        for layer in past.layers:
            if not layer.is_initialized:
                self.layers.append(None)
                continue
            length = min(getattr(layer, "sliding_window", capacity), capacity)
            shape = (batch, layer.keys.size(1), length)
            self.layers.append(
                tuple(
                    t.new_zeros((*shape, t.size(3))) for t in (layer.keys, layer.values)
                )
            )

    def fill(self, past, indices, prompt_width):
        for target, layer in zip(self.layers, past.layers, strict=True):
            if target is None:
                continue
            n = layer.keys.size(2)
            capacity = target[0].size(2)
            start = (prompt_width - n) % capacity
            first = min(n, capacity - start)
            for dest, source in zip(target, (layer.keys, layer.values), strict=True):
                if indices is not None:
                    source = source.index_select(0, indices)
                dest[:, :, start : start + first].copy_(source[:, :, :first])
                if first < n:
                    dest[:, :, : n - first].copy_(source[:, :, first:])

    def compact(self, indices):
        for group in self.layers:
            for buffer in group or ():
                buffer[: indices.numel()].copy_(buffer.index_select(0, indices))

    def update(self, keys, values, layer_idx):
        k, v = self.layers[layer_idx]
        slot = self.slot.remainder(k.size(2))
        k.index_copy_(2, slot, keys)
        v.index_copy_(2, slot, values)
        return k, v

    def native_row(self, config, row, start, end):
        """Recover one unpadded native prefix ending just before the next input."""
        past = DynamicCache(config=config)
        for layer, buffers in zip(past.layers, self.layers, strict=True):
            if buffers is None:
                continue
            length = end - start
            if layer.is_sliding:
                length = min(length, layer.sliding_window - 1)
                cols = torch.arange(end - length, end, device=self.slot.device)
                cols = cols.remainder(buffers[0].size(2))
                keys, values = (t[row : row + 1].index_select(2, cols) for t in buffers)
            else:
                keys, values = (t[row : row + 1, :, start:end] for t in buffers)
            layer.lazy_initialization(keys, values)
            layer.keys, layer.values = keys, values
            if layer.is_sliding:
                layer.cumulative_length = end - start
        return past


class DecodeGraph:
    def __init__(self, model, past, batch, capacity, *, split_sliding=False):
        self.cache = DecodeCache(past, batch, capacity, model.device)
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=model.device)
        self.starts = torch.zeros_like(self.ids)
        self.columns = {
            width: torch.arange(width, device=model.device)
            for width in {layer[0].size(2) for layer in self.cache.layers if layer}
        }
        config = model.config

        def forward():
            slot = self.cache.slot
            masks = {}
            for width, columns in self.columns.items():
                # The latest logical position stored at each physical KV column.
                logical = slot - (slot - columns).remainder(width)
                masks[width] = (logical >= self.starts)[:, None, None, :]
            mask = masks[capacity]
            if config.model_type in {*GEMMA_TEXT, "gpt_oss"}:
                mask = {
                    "full_attention": mask,
                    "sliding_attention": masks[min(config.sliding_window, capacity)],
                }
            return model(
                input_ids=self.ids,
                position_ids=slot - self.starts,
                attention_mask=mask,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1]

        previous = model.config._attn_implementation

        def decode_attention(
            module, query, key, value, attention_mask, *, scaling, dropout=0, **kwargs
        ):
            sinks = kwargs.get("s_aux")
            use_split = (
                sinks is not None
                or key.size(-1) == 512
                or (split_sliding and module.layer_type == "sliding_attention")
            )
            if query.dtype == torch.bfloat16 and use_split:
                from .posttrain_decode_kernel import split_decode

                return split_decode(
                    query, key, value, attention_mask, scaling, sinks=sinks
                ), None
            if sinks is not None:
                raise ValueError("Graph decode with attention sinks requires BF16")
            return grouped_decode_attention(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling=scaling,
                dropout=dropout,
            )

        ALL_ATTENTION_FUNCTIONS.register("genealogy_grouped_decode", decode_attention)
        previous_experts = config._experts_implementation
        try:
            model.config._attn_implementation = "genealogy_grouped_decode"
            if config.model_type == "gpt_oss":
                from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

                from .posttrain_decode_experts import graph_experts

                ALL_EXPERTS_FUNCTIONS.register("genealogy_graph_experts", graph_experts)
                config._experts_implementation = "genealogy_graph_experts"
            stream = torch.cuda.Stream(device=model.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                forward()
                forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            # capture_end can mask the forward exception. Keep the failing
            # operation visible when Mesh.all propagates the error to peers.
            first_error = None
            try:
                with torch.cuda.graph(self.graph, stream=stream):
                    try:
                        self.logits = forward()
                    except Exception as error:
                        first_error = error
                        raise
            except Exception as error:
                if first_error is not None and error is not first_error:
                    frames = traceback.extract_tb(first_error.__traceback__)
                    location = frames[-1]
                    raise RuntimeError(
                        f"CUDA graph capture failed in {location.filename}:"
                        f"{location.lineno} "
                        f"({location.name}): {first_error}"
                    ) from first_error
                raise
        finally:
            model.config._attn_implementation = previous
            if config.model_type == "gpt_oss":
                config._experts_implementation = previous_experts
            ALL_ATTENTION_FUNCTIONS.register(
                "genealogy_grouped_decode", grouped_decode_attention
            )

    def replay(self, tokens, slot):
        self.ids[: tokens.size(0), 0].copy_(tokens)
        self.cache.slot.fill_(slot)
        self.graph.replay()
        return self.logits[: tokens.size(0)]


def repeated_live_prefixes(graph, sequences, live_rows, active, slot):
    """Verify a compacted wave only when every remaining row has a repeated suffix."""
    live = active.index_select(0, live_rows).nonzero().flatten()
    rows = live_rows.index_select(0, live)
    starts = graph.starts[:, 0].index_select(0, live)
    candidates = []
    matches = []
    for cache_row, row, start in torch.stack((live, rows, starts), dim=1).tolist():
        prefix = sequences[row : row + 1, start : slot + 1]
        if prefix.size(1) < 128:
            return []
        matches.append(
            (prefix[:, :-64].unfold(1, 64, 1) == prefix[:, None, -64:]).all(-1).any()
        )
        candidates.append((cache_row, row, start, prefix))
    return candidates if matches and torch.stack(matches).all().item() else []


class GraphSampler:
    """Own graphs for one gather only. ZeRO may change weight addresses on re-gather."""

    @classmethod
    def from_stage(cls, stops, spec):
        """Use the trainer's graph and prompt-cache settings for this stage."""
        return cls(
            stops,
            pipeline_tools=spec["rollout_decode"] == "cuda_graph_pipelined",
            split_sliding=spec.get("rollout_sliding_attention") == "split",
            lookup_tokens=spec.get("rollout_prompt_lookup_tokens", 0),
            lookup_backend=spec.get("rollout_lookup_backend", "transformers"),
            lookup_rows=spec.get("rollout_lookup_rows", 1),
            prefix_batches=spec.get("rollout_prefix_batches", 1),
            bucket_prefill=spec.get("rollout_bucket_prefill", False),
            prefill_chunk_tokens=spec.get("rollout_prefill_chunk_tokens", 512),
            rollout_context=spec["context"],
        )

    def __init__(
        self,
        stops,
        *,
        pipeline_tools=False,
        split_sliding=False,
        lookup_tokens=0,
        lookup_backend="transformers",
        lookup_rows=1,
        prefix_batches=1,
        bucket_prefill=False,
        prefill_chunk_tokens=512,
        synchronize_draws=None,
        rollout_context=None,
    ):
        self.stops = stops
        self.pipeline_tools = pipeline_tools
        self.split_sliding = split_sliding
        self.lookup_tokens = lookup_tokens
        self.lookup_backend = lookup_backend
        self.lookup_rows = lookup_rows
        self.resuming_lookup = False
        self.synchronize_draws = synchronize_draws
        self.rollout_context = rollout_context
        self.on_response = None
        self.graph = None
        self.smaller = {}
        self.history = PromptPrefill(
            prefix_batches,
            bucket_prefill=bucket_prefill,
            chunk_tokens=prefill_chunk_tokens,
        )
        self.metrics = {
            "prefill_tokens_computed": 0,
            "prefill_padded_tokens": 0,
            "prefill_split_waves": 0,
            "prefill_memory_retries": 0,
            "terminal_singleton_cache_bypasses": 0,
            "prefix_tokens_reused": 0,
            "prefix_kv_offloads": 0,
            "prefix_kv_offload_bytes": 0,
            "decode_token_slots": 0,
            "decode_graph_captures": 0,
            "decode_graph_early_releases": 0,
            "decode_graph_capture_seconds": 0.0,
            "prompt_lookup_responses": 0,
            "prompt_lookup_multirow_waves": 0,
            "prompt_lookup_resumed_rows": 0,
            "prompt_lookup_tokens": 0,
            "prompt_lookup_seconds": 0.0,
        }
        self.shape = None

    def __call__(self, model, tokenizer, prompts, cap, temperature):
        kind = model.config.model_type
        expected = "eager" if kind == "gpt_oss" else "sdpa"
        if model.device.type != "cuda" or model.config._attn_implementation != expected:
            raise ValueError(
                f"Graph rollout requires a gathered CUDA {expected} policy"
            )
        if kind == "gpt_oss" and (
            model.config._experts_implementation != "grouped_mm"
            or model.dtype != torch.bfloat16
        ):
            raise ValueError("GPT-OSS graph rollout requires BF16 grouped_mm experts")
        if kind not in {"apertus1p5_text", "llama", "gpt_oss", *GEMMA_TEXT}:
            raise ValueError(
                f"Unqualified graph rollout model: {model.config.model_type}"
            )
        if self.split_sliding and model.config.model_type not in GEMMA_TEXT:
            raise ValueError("Sliding split-K rollout requires a Gemma text policy")
        unique = {}
        inverse = [unique.setdefault(tuple(row), len(unique)) for row in prompts]
        self.unique = list(unique)
        self.indices = inverse
        return sample(
            model,
            tokenizer,
            prompts,
            cap,
            temperature,
            synced_gpus=False,
            stops=self.stops,
            custom_generate=self.decode,
        )

    def decode(
        self,
        model,
        input_ids,
        logits_processor,
        stopping_criteria,
        generation_config,
        **kwargs,
    ):
        pad = generation_config.pad_token_id
        width = input_ids.size(1)
        end = generation_config.max_length
        batch = 1 << (input_ids.size(0) - 1).bit_length()
        capacity = (end + 1023) // 1024 * 1024
        if self.shape is not None:
            old_batch, old_capacity = self.shape
            if (
                capacity > old_capacity
                or batch > old_batch
                or (batch < old_batch and capacity != old_capacity)
            ):
                # This allocation cannot serve the next wave. Drop it before
                # prefill constructs that wave's longer full and sliding K/V.
                self.smaller.clear()
                self.graph = self.shape = None
                self.metrics["decode_graph_early_releases"] += 1
        history = self.history
        if (
            end == self.rollout_context
            and input_ids.size(0) == 1
            and len(history.prompts) > 1
            and model.config.model_type in GEMMA_TEXT
        ):
            # This single episode reaches its context limit if it fills the
            # slice. It may read existing prefixes without evicting the batch
            # that will resume afterward. PromptPrefill replaces snapshot
            # lists and builds independent KV tensors on each call.
            history = copy(history)
            self.metrics["terminal_singleton_cache_bypasses"] += 1
        try:
            past, unique_logits = history(model, self.unique, pad)
        except torch.OutOfMemoryError:
            if (
                self.synchronize_draws is not None
                or model.config.model_type not in GEMMA_TEXT
            ):
                # TP peers may already be inside the next collective.
                raise
            # No token has been sampled and no tool callback has run. Drop
            # all replaceable KV and graph pools before retrying fresh prefill.
            history = self.history = PromptPrefill(
                self.history.batches,
                bucket_prefill=self.history.bucket_prefill,
                chunk_tokens=min(128, self.history.chunk_tokens),
            )
            self.smaller.clear()
            self.graph = self.shape = None
            self.metrics["prefill_memory_retries"] += 1
            past = unique_logits = None
        if past is None:
            # Leave the exception handler first so its traceback no longer
            # owns the failing prefill's intermediate allocations.
            torch.cuda.empty_cache()
            past, unique_logits = history(model, self.unique, pad)
        self.metrics["prefill_padded_tokens"] += history.padded_tokens
        self.metrics["prefill_split_waves"] += int(history.split_wave)
        self.metrics["prefix_tokens_reused"] += history.reused_tokens
        self.metrics["prefill_tokens_computed"] += (
            sum(map(len, self.unique)) - history.reused_tokens
        )
        del history
        indices = torch.tensor(self.indices, device=model.device)
        logits = unique_logits.index_select(0, indices)
        logits_processor = prepare_logits_processors(logits_processor, logits)
        unique_lengths = torch.tensor(list(map(len, self.unique)), device=model.device)
        active = torch.ones(input_ids.size(0), dtype=torch.bool, device=model.device)
        live_rows = torch.arange(input_ids.size(0), device=model.device)
        pending = torch.ones_like(active) if self.on_response is not None else None
        sequences = input_ids.new_empty((input_ids.size(0), end))
        sequences[:, :width].copy_(input_ids)
        for slot in range(width, end):
            scores = logits_processor(sequences[:, :slot], logits.float())
            if generation_config.do_sample:
                chosen = torch.multinomial(scores.softmax(-1), 1).squeeze(1)
            else:
                chosen = scores.argmax(-1)
            if self.synchronize_draws is not None:
                self.synchronize_draws(chosen)
            chosen = torch.where(active, chosen, pad)
            sequences[:, slot].copy_(chosen)
            active = active & ~stopping_criteria(sequences[:, : slot + 1], None)
            if not active.any() or slot + 1 == end:
                break
            if pending is not None and (slot - width + 1) % 16 == 0:
                finished = (pending & ~active).nonzero().flatten()
                if finished.numel():
                    prefix = sequences[:, width : slot + 1].index_select(0, finished)
                    for row, response in zip(
                        finished.tolist(),
                        trim_responses(prefix.tolist(), self.stops),
                        strict=True,
                    ):
                        # A non-EOS stopping criterion can leave padding in the
                        # final response. Let the ordinary return path handle it.
                        if not response[1]:
                            self.on_response(row, response)
                    pending.index_fill_(0, finished, False)
            if slot == width:
                graph, capacity = self.wave_graph(model, past, batch, capacity)
                expanded = self.indices + [self.indices[0]] * (
                    batch - len(self.indices)
                )
                rows = torch.tensor(expanded, device=model.device)
                ordered = expanded == list(range(len(self.unique)))
                graph.cache.fill(past, None if ordered else rows, width)
                graph.starts.copy_((width - unique_lengths)[rows, None])
                offloaded = self.history.park(model.device)
                self.metrics["prefix_kv_offloads"] += int(offloaded > 0)
                self.metrics["prefix_kv_offload_bytes"] += offloaded
                del past
            if (slot - width) % 16 == 0 and graph.ids.size(0) > 1:
                keep = active.index_select(0, live_rows).nonzero().flatten()
                smaller = 1 << (keep.numel() - 1).bit_length()
                if smaller < graph.ids.size(0):
                    live_rows = live_rows.index_select(0, keep)
                    indices = torch.cat((keep, keep[:1].expand(smaller - keep.numel())))
                    graph.cache.compact(indices)
                    starts = graph.starts.index_select(0, indices)
                    graph.cache.slot.fill_(slot)
                    if smaller not in self.smaller:
                        self.smaller[smaller] = self.capture(
                            model, graph.cache, smaller, capacity
                        )
                    graph = self.smaller[smaller]
                    graph.starts.copy_(starts)
            if (
                self.lookup_tokens
                and live_rows.numel() <= self.lookup_rows
                and (
                    (slot == width and self.resuming_lookup)
                    or (slot - width >= 127 and (slot - width + 1) % 64 == 0)
                )
                and end - slot >= 65
            ):
                candidates = repeated_live_prefixes(
                    graph, sequences, live_rows, active, slot
                )
                if candidates:
                    sequences[:, slot + 1 :].fill_(pad)
                    finish = slot + 1
                    for cache_row, row, start, prefix in candidates:
                        past = graph.cache.native_row(
                            model.config, cache_row, start, slot
                        )
                        began = perf_counter()
                        if self.lookup_backend == "batched":
                            from .posttrain_lookup import verify_tail

                            if not all(
                                type(p) in (SparseSuppression, TemperatureLogitsWarper)
                                for p in logits_processor
                            ) or not all(
                                type(c) in (MaxLengthCriteria, EosTokenCriteria)
                                for c in stopping_criteria
                            ):
                                raise ValueError(
                                    "Batched verification requires stateless sampling "
                                    "and only EOS or length stops"
                                )
                            tail, stats = verify_tail(
                                model,
                                prefix,
                                past,
                                end - slot - 1,
                                self.lookup_tokens,
                                logits_processor,
                                self.stops,
                                sample=generation_config.do_sample,
                                synchronize_draws=self.synchronize_draws,
                            )
                            for key, value in stats.items():
                                self.metrics[key] = self.metrics.get(key, 0) + value
                        else:
                            lookup_config = copy(generation_config)
                            lookup_config.max_length = None
                            output = model.generate(
                                prefix,
                                attention_mask=torch.ones_like(prefix),
                                generation_config=lookup_config,
                                past_key_values=past,
                                max_new_tokens=end - slot - 1,
                                prompt_lookup_num_tokens=self.lookup_tokens,
                                max_matching_ngram_size=4,
                                synced_gpus=False,
                            )
                            tail = output[:, prefix.size(1) :]
                        self.metrics["prompt_lookup_responses"] += 1
                        self.metrics["prompt_lookup_tokens"] += tail.size(1)
                        self.metrics["prompt_lookup_seconds"] += perf_counter() - began
                        tail_end = slot + 1 + tail.size(1)
                        sequences[row, slot + 1 : tail_end].copy_(tail[0])
                        finish = max(finish, tail_end)
                    if slot == width:
                        self.metrics["prompt_lookup_resumed_rows"] += len(candidates)
                    if len(candidates) > 1:
                        self.metrics["prompt_lookup_multirow_waves"] += 1
                    return sequences[:, :finish]
            self.metrics["decode_token_slots"] += graph.ids.size(0)
            current = graph.replay(chosen.index_select(0, live_rows), slot)
            if live_rows.numel() == input_ids.size(0):
                # Live rows retain their original order until the first compact.
                logits = current
            else:
                logits.index_copy_(0, live_rows, current)

        return sequences[:, : slot + 1]

    def wave_graph(self, model, past, batch, capacity):
        if self.shape is not None:
            previous_batch, previous_capacity = self.shape
            if previous_batch == batch:
                capacity = max(capacity, previous_capacity)
            elif (
                self.synchronize_draws is None
                and batch < previous_batch
                and previous_capacity == capacity
            ):
                # Compacted graphs already share the larger graph's KV. Keep
                # that allocation across waves only with room for another KV copy.
                kv_bytes = sum(
                    tensor.nbytes
                    for layer in self.graph.cache.layers
                    for tensor in layer or ()
                )
                if torch.cuda.mem_get_info(model.device)[0] >= kv_bytes:
                    if batch not in self.smaller:
                        self.smaller[batch] = self.capture(
                            model, self.graph.cache, batch, capacity
                        )
                    return self.smaller[batch], capacity
        if self.shape != (batch, capacity):
            self.smaller.clear()
            self.graph = None
            self.graph = self.capture(model, past, batch, capacity)
            self.shape = (batch, capacity)
        return self.graph, capacity

    def capture(self, model, past, batch, capacity):
        started = perf_counter()
        graph = DecodeGraph(
            model, past, batch, capacity, split_sliding=self.split_sliding
        )
        self.metrics["decode_graph_captures"] += 1
        self.metrics["decode_graph_capture_seconds"] += perf_counter() - started
        return graph
