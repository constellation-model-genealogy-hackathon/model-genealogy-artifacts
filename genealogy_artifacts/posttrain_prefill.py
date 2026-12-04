"""Reuse the previous EnvScaler turn's exact prompt KV within a live rollout."""

import torch
from transformers import DynamicCache

from .posttrain_rollouts import padded


class AppendCache(DynamicCache):
    """Keep the new sliding KV until the right-padded suffixes have been unpadded."""

    def __init__(self, config):
        super().__init__(config=config)
        self.sliding = {}

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx in self.sliding:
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
    sources = [
        (
            cache,
            torch.tensor(
                rows,
                device=next(
                    layer.keys.device for layer in cache.layers if layer.is_initialized
                ),
            ),
            torch.tensor(dest, device=device),
        )
        for cache, rows, dest in groups.values()
    ]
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
            for cache, rows, destinations in sources:
                buffer = getattr(cache.layers[i], field)
                selected = (
                    buffer[:, :, -keep:]
                    .index_select(0, rows.to(buffer.device))
                    .to(device)
                )
                if len(sources) == 1 and rows.numel() == len(lengths):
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


class PromptPrefill:
    def __init__(self, batches=1):
        self.batches = batches
        self.earlier = []
        self.past = None
        self.prompts = []
        self.reused_tokens = 0

    def __call__(self, model, prompts, pad_id):
        snapshots = self.earlier + (
            [(self.prompts, self.past)] if self.past is not None else []
        )
        groups, lengths = prefix_parents(snapshots, prompts)
        self.earlier = snapshots[-(self.batches - 1) :] if self.batches > 1 else []
        self.past = None
        del snapshots
        self.reused_tokens = 0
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
            positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            past = None
            for begin in range(0, ids.size(1), 512):
                end = min(ids.size(1), begin + 512)
                out = model(
                    input_ids=ids[:, begin:end],
                    position_ids=positions[:, begin:end],
                    attention_mask=mask[:, :end],
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = out.past_key_values
            logits = out.logits[:, -1]
        else:
            self.reused_tokens = sum(lengths)
            past, logits = self.append(model, prompts, groups, lengths, pad_id)
        self.past = past
        self.prompts = list(prompts)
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
        ids, tail_mask = padded(tails, pad_id, device)
        mask = torch.cat((prefix_mask, tail_mask), dim=-1)
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)[:, prefix:]
        last = [len(t) - 1 for t in tails]
        logits = None
        for begin in range(0, ids.size(1), 512):
            end = min(begin + 512, ids.size(1))
            rows = [i for i, at in enumerate(last) if begin <= at < end]
            selected = sorted({last[i] - begin for i in rows})
            keep = torch.tensor(selected, device=device) if selected else 1
            out = model(
                input_ids=ids[:, begin:end],
                position_ids=positions[:, begin:end],
                attention_mask=mask[:, : prefix + end],
                past_key_values=past,
                use_cache=True,
                logits_to_keep=keep,
            )
            if rows:
                if logits is None:
                    logits = out.logits.new_empty((len(prompts), out.logits.size(-1)))
                logits[rows] = out.logits[
                    rows, [selected.index(last[i] - begin) for i in rows]
                ]
        width = max(map(len, prompts))
        ends = prefix + torch.tensor([len(t) for t in tails], device=device)
        for i, layer in enumerate(past.layers):
            if not layer.is_initialized:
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
        for cache, nbytes in zip(caches, sizes, strict=True):
            free = torch.cuda.mem_get_info(device)[0]
            if free < required:
                idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
                    device
                )
                if free + idle >= required:
                    # Graph pools and split blocks can keep some idle bytes
                    # reserved. Check what the driver actually got back.
                    torch.cuda.empty_cache()
                    free = torch.cuda.mem_get_info(device)[0]
            if free >= required:
                break
            copied = False
            for layer in cache.layers:
                if (
                    layer.is_initialized
                    and getattr(layer.keys, "device", device).type == "cuda"
                ):
                    layer.keys = layer.keys.cpu()
                    layer.values = layer.values.cpu()
                    copied = True
            if copied:
                parked += nbytes
        return parked
