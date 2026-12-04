"""Reuse the previous EnvScaler turn's exact prompt KV within a live rollout."""

import torch
from transformers import DynamicCache

from .posttrain_rollouts import padded
from .posttrain_weights import GEMMA_TEXT


class AppendCache(DynamicCache):
    """Keep the new sliding KV until the right-padded suffixes have been unpadded."""

    def __init__(self, config):
        super().__init__(config=config)
        self.sliding = {}
        self.final_windows = {}
        self.window_slices = {}

    def retain_final_windows(self, prefix, tail_lengths, width):
        # A long right-padded append needs different final KV slots per row.
        # Save just those slots as each chunk arrives. Keeping every append's
        # K/V until the end costs sequence-length storage on sliding layers.
        self.ends = [prefix + n for n in tail_lengths]
        self.chunk_start = prefix
        for idx in list(self.sliding):
            keep = min(width, self.layers[idx].sliding_window - 1)
            if max(tail_lengths) <= keep:
                continue
            keys, values = self.sliding.pop(idx)
            seed_k, seed_v = keys[0], values[0]
            offset = prefix - seed_k.size(2)
            shape = (*seed_k.shape[:2], keep, seed_k.size(3))
            windows = (seed_k.new_empty(shape), seed_v.new_empty(shape), offset)
            self.final_windows[idx] = windows
            self.store_chunk(windows, seed_k, seed_v, offset)

    def store_chunk(self, windows, keys, values, start):
        out_k, out_v, offset = windows
        keep = out_k.size(2)
        key = (keep, offset, start, keys.size(2))
        if key not in self.window_slices:
            spans = []
            for row, end in enumerate(self.ends):
                first = end - keep
                if start == offset and first < offset:
                    # Match the reference gather's clamp on left padding.
                    spans.append((row, 0, 0, offset - first, True))
                lo, hi = max(first, start), min(end, start + keys.size(2))
                if lo < hi:
                    spans.append((row, lo - first, lo - start, hi - lo, False))
            self.window_slices[key] = spans
        for row, dest, src, count, repeat in self.window_slices[key]:
            stop = src + (1 if repeat else count)
            out_k[row, :, dest : dest + count].copy_(keys[row, :, src:stop])
            out_v[row, :, dest : dest + count].copy_(values[row, :, src:stop])

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx in self.final_windows:
            self.store_chunk(
                self.final_windows[layer_idx],
                key_states,
                value_states,
                self.chunk_start,
            )
        elif layer_idx in self.sliding:
            keys, values = self.sliding[layer_idx]
            keys.append(key_states)
            values.append(value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def prefix_parents(snapshots, prompts):
    """Find the longest stored prefix of every row across recent waves."""
    index = {}
    for source, (previous, _) in enumerate(snapshots):
        for row, prompt in enumerate(previous):
            index.setdefault(len(prompt), {})[prompt] = (source, row)
    sizes = sorted(index, reverse=True)
    groups, lengths = {}, []
    for dest, prompt in enumerate(prompts):
        for size in sizes:
            parent = index[size].get(prompt[:size]) if size < len(prompt) else None
            if parent is not None:
                source, row = parent
                _, source_rows, dest_rows = groups.setdefault(
                    source, (snapshots[source][1], [], [])
                )
                source_rows.append(row)
                dest_rows.append(dest)
                lengths.append(size)
                break
        else:
            lengths.append(0)
    return groups, lengths


def selected_prefix_cache(config, groups, lengths, prefix, device):
    """Right-align parents from independently padded full and sliding caches."""
    past = AppendCache(config)
    sources = []
    for cache, rows, destinations in groups.values():
        source = next(layer.keys for layer in cache.layers if layer.is_initialized)
        ordered = rows == list(range(source.size(0)))
        dest = torch.tensor(destinations, device=device)
        sources.append((cache, None if ordered else rows, dest, {}))
    for i, layer in enumerate(past.layers):
        template = sources[0][0].layers[i]
        if not template.is_initialized:
            continue
        keep = (
            min(prefix, template.sliding_window - 1) if template.is_sliding else prefix
        )
        kv = []
        for field in ("keys", "values"):
            combined = None
            for cache, rows, destinations, indices in sources:
                buffer = getattr(cache.layers[i], field)
                # DynamicCache appends out of place. An ordered whole batch can
                # read the previous K/V directly, including on a one-row tail.
                selected = buffer[:, :, -keep:]
                if rows is not None:
                    if buffer.device not in indices:
                        indices[buffer.device] = torch.tensor(
                            rows, device=buffer.device
                        )
                    selected = selected.index_select(0, indices[buffer.device])
                selected = selected.to(device)
                if len(sources) == 1 and destinations.numel() == len(lengths):
                    combined = selected
                else:
                    if combined is None:
                        combined = selected.new_zeros(
                            (len(lengths), selected.size(1), keep, selected.size(3))
                        )
                    # Each source batch stored its prefixes right-aligned.
                    combined[:, :, -selected.size(2) :].index_copy_(
                        0, destinations, selected
                    )
            kv.append(combined)
        k, v = kv
        layer.lazy_initialization(k, v)
        layer.keys, layer.values = k, v
        if template.is_sliding:
            layer.cumulative_length = prefix
            past.sliding[i] = ([k], [v])
    return past


def prefill_partitions(tail_lengths):
    """Split an uneven wave when doing so avoids substantial padded decoder work."""
    if len(tail_lengths) < 2:
        return None
    order = sorted(range(len(tail_lengths)), key=tail_lengths.__getitem__)
    widest = tail_lengths[order[-1]]
    # The rows in the shorter batch save one padding gap each. Keep one
    # model forward when the extra cache assembly buys less than a chunk.
    saved, cut = max(
        ((widest - tail_lengths[order[i - 1]]) * i, i) for i in range(1, len(order))
    )
    if saved < 512 or 3 * saved < len(order) * widest:
        return None
    return order[:cut], order[cut:]


class PromptPrefill:
    def __init__(self, batches=1, *, bucket_prefill=False, chunk_tokens=512):
        self.batches = batches
        self.chunk_tokens = chunk_tokens
        self.bucket_prefill = bucket_prefill
        self.earlier = []
        self.past = None
        self.prompts = []
        self.reused_tokens = 0
        self.padded_tokens = 0
        self.split_wave = False

    def __call__(self, model, prompts, pad_id):
        snapshots = self.earlier + (
            [(self.prompts, self.past)] if self.past is not None else []
        )
        groups, lengths = prefix_parents(snapshots, prompts)
        self.earlier = snapshots[-(self.batches - 1) :] if self.batches > 1 else []
        self.past = None
        self.reused_tokens = 0
        self.padded_tokens = 0
        partitions = None
        if self.bucket_prefill:
            tails = [len(p) - n for p, n in zip(prompts, lengths, strict=True)]
            partitions = prefill_partitions(tails)
        self.split_wave = bool(partitions)
        if partitions:
            groups.clear()
            parts = {}
            logits = None
            for number, rows in enumerate(partitions):
                subset = [prompts[i] for i in rows]
                parents, sizes = prefix_parents(snapshots, subset)
                cache, values = self.prefill_rows(model, subset, parents, sizes, pad_id)
                parts[number] = (cache, list(range(len(rows))), rows)
                if logits is None:
                    logits = values.new_empty((len(prompts), values.size(-1)))
                logits.index_copy_(0, torch.tensor(rows, device=model.device), values)
            del snapshots, parents, cache
            widths = list(map(len, prompts))
            past = selected_prefix_cache(
                model.config, parts, widths, max(widths), model.device
            )
            # Completed caches need only their right-aligned K/V tensors.
            past.sliding.clear()
        else:
            del snapshots
            past, logits = self.prefill_rows(model, prompts, groups, lengths, pad_id)
        self.past = past
        self.prompts = list(prompts)
        return past, logits

    def prefill_rows(self, model, prompts, groups, lengths, pad_id):
        if groups and 0 in lengths:
            # A fresh row attends only its suffix. Reusing other rows helps only
            # if the longest padded suffix takes less work than a fresh prefill.
            tail_width = max(len(p) - n for p, n in zip(prompts, lengths, strict=True))
            if (
                tail_width >= max(map(len, prompts))
                or max(lengths) + tail_width > model.config.max_position_embeddings
            ):
                groups.clear()
        if not groups:
            ids, mask = padded(prompts, pad_id, model.device, left=True)
            self.padded_tokens += ids.numel()
            positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            past = None
            gemma = model.config.model_type in GEMMA_TEXT
            for begin in range(0, ids.size(1), self.chunk_tokens):
                end = min(ids.size(1), begin + self.chunk_tokens)
                inputs = dict(
                    input_ids=ids[:, begin:end],
                    position_ids=positions[:, begin:end],
                    attention_mask=mask[:, :end],
                    past_key_values=past,
                    use_cache=True,
                )
                if gemma and end < ids.size(1):
                    # Only the final chunk contributes sampled logits.
                    past = model.model(**inputs).past_key_values
                else:
                    out = model(**inputs, logits_to_keep=1)
                    past = out.past_key_values
            logits = out.logits[:, -1]
        else:
            self.reused_tokens += sum(lengths)
            past, logits = self.append(model, prompts, groups, lengths, pad_id)
        return past, logits

    def append(self, model, prompts, groups, lengths, pad_id):
        device = model.device
        prefix = max(lengths)
        prefix_mask = (
            torch.arange(prefix, device=device)[None, :]
            >= (prefix - torch.tensor(lengths, device=device))[:, None]
        )
        past = selected_prefix_cache(model.config, groups, lengths, prefix, device)
        groups.clear()
        tails = [p[length:] for p, length in zip(prompts, lengths, strict=True)]
        width = max(map(len, prompts))
        tail_lengths = list(map(len, tails))
        uniform = min(tail_lengths) == max(tail_lengths)
        if uniform:
            # All suffixes finish at the last batch column. The native cache
            # already retains the correct right-aligned full and sliding KV.
            past.sliding.clear()
        else:
            past.retain_final_windows(prefix, tail_lengths, width)
        ids, tail_mask = padded(tails, pad_id, device)
        self.padded_tokens += ids.numel()
        mask = torch.cat((prefix_mask, tail_mask), dim=-1)
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)[:, prefix:]
        last = [len(t) - 1 for t in tails]
        gemma = model.config.model_type in GEMMA_TEXT
        terminal = None
        for begin in range(0, ids.size(1), self.chunk_tokens):
            end = min(begin + self.chunk_tokens, ids.size(1))
            rows = [i for i, at in enumerate(last) if begin <= at < end]
            past.chunk_start = prefix + begin
            inputs = dict(
                input_ids=ids[:, begin:end],
                position_ids=positions[:, begin:end],
                attention_mask=mask[:, : prefix + end],
                past_key_values=past,
                use_cache=True,
            )
            positions_in_chunk = [last[i] - begin for i in rows]
            if gemma:
                # Gemma's 262k-token head only needs the last hidden state of
                # each real suffix. Project all the selected rows together.
                hidden = model.model(**inputs).last_hidden_state
                values = hidden[rows, positions_in_chunk] if rows else None
                del hidden
            else:
                selected = sorted(set(positions_in_chunk))
                keep = torch.tensor(selected, device=device) if selected else 1
                out = model(**inputs, logits_to_keep=keep)
                columns = [selected.index(position) for position in positions_in_chunk]
                values = out.logits[rows, columns] if rows else None
                del out
            if values is not None:
                if terminal is None:
                    terminal = values.new_empty((len(prompts), values.size(-1)))
                terminal[rows] = values
        logits = terminal
        if gemma:
            logits = model.lm_head(terminal)
            softcap = model.config.final_logit_softcapping
            if softcap is not None:
                logits = (logits / softcap).tanh() * softcap
        if uniform:
            # Transformers' sliding cache may be a view into a larger last
            # chunk. Release its discarded columns before retaining the turn.
            for layer in past.layers:
                if layer.is_initialized and layer.is_sliding:
                    if layer.keys.untyped_storage().nbytes() > layer.keys.nbytes:
                        layer.keys = layer.keys.clone(
                            memory_format=torch.contiguous_format
                        )
                        layer.values = layer.values.clone(
                            memory_format=torch.contiguous_format
                        )
            return past, logits
        past.window_slices.clear()
        ends = prefix + torch.tensor([len(t) for t in tails], device=device)
        for i, layer in enumerate(past.layers):
            if not layer.is_initialized:
                continue
            if i in past.final_windows:
                layer.keys, layer.values, _ = past.final_windows.pop(i)
                layer.cumulative_length = width
                continue
            keep = width
            offset = 0
            k, v = layer.keys, layer.values
            if layer.is_sliding:
                keys, values = past.sliding.pop(i)
                offset = prefix - keys[0].size(2)
                k, v = torch.cat(keys, dim=2), torch.cat(values, dim=2)
                keep = min(width, layer.sliding_window - 1)
                layer.cumulative_length = width
            positions = (ends - keep - offset)[:, None] + torch.arange(
                keep, device=device
            )
            indices = positions.clamp_min(0)[:, None, :, None]
            layer.keys = k.gather(2, indices.expand(-1, k.size(1), -1, k.size(3)))
            layer.values = v.gather(2, indices.expand(-1, v.size(1), -1, v.size(3)))
        return past, logits

    def park(self, device):
        if device.type != "cuda" or self.past is None:
            return 0
        caches = [cache for _, cache in self.earlier] + [self.past]
        sizes = [
            sum(
                t.nbytes
                for layer in cache.layers
                if layer.is_initialized
                for t in (layer.keys, layer.values)
            )
            for cache in caches
        ]
        required = 3 * max(sizes)
        parked = 0
        remaining = 0
        for cache in caches:
            for layer in cache.layers:
                if (
                    not layer.is_initialized
                    or getattr(layer.keys, "device", device).type != "cuda"
                ):
                    continue
                if remaining <= 0:
                    free = torch.cuda.mem_get_info(device)[0]
                    if free < required:
                        idle = torch.cuda.memory_reserved(
                            device
                        ) - torch.cuda.memory_allocated(device)
                        if free + idle >= required:
                            # Split blocks and graph pools may keep idle bytes reserved.
                            torch.cuda.empty_cache()
                            free = torch.cuda.mem_get_info(device)[0]
                    remaining = required - free
                    if remaining <= 0:
                        return parked
                # Preserve the most recent KV on device as soon as the driver
                # confirms enough space for the next prefill. Each layer can
                # resume from CPU or GPU independently.
                nbytes = layer.keys.nbytes + layer.values.nbytes
                layer.keys = layer.keys.cpu()
                layer.values = layer.values.cpu()
                parked += nbytes
                remaining -= nbytes
        return parked
