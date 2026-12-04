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


class PromptPrefill:
    def __init__(self):
        self.past = None
        self.prompts = []
        self.reused_tokens = 0

    def parents(self, prompts):
        by_length = {}
        for i, prompt in enumerate(self.prompts):
            by_length.setdefault(len(prompt), {})[prompt] = i
        result = []
        for prompt in prompts:
            for length in sorted(by_length, reverse=True):
                if (
                    length < len(prompt)
                    and (index := by_length[length].get(prompt[:length])) is not None
                ):
                    result.append(index)
                    break
            else:
                return None
        return result

    def __call__(self, model, prompts, pad_id):
        parents = self.parents(prompts) if self.past is not None else None
        self.reused_tokens = 0
        if parents is None:
            self.past = None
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
            lengths = [len(self.prompts[i]) for i in parents]
            self.reused_tokens = sum(lengths)
            past, logits = self.append(model, prompts, parents, lengths, pad_id)
        self.past = past
        self.prompts = list(prompts)
        return past, logits

    def append(self, model, prompts, parents, lengths, pad_id):
        device = model.device
        prefix = max(lengths)
        prefix_mask = (
            torch.arange(prefix, device=device)[None, :]
            >= (prefix - torch.tensor(lengths, device=device))[:, None]
        )
        past = AppendCache(model.config)
        for i, (layer, src) in enumerate(
            zip(past.layers, self.past.layers, strict=True)
        ):
            if not src.is_initialized:
                continue
            keep = min(prefix, src.sliding_window - 1) if src.is_sliding else prefix
            indices = torch.tensor(parents, device=src.keys.device)
            k, v = (
                x[:, :, -keep:].index_select(0, indices).to(device)
                for x in (src.keys, src.values)
            )
            layer.lazy_initialization(k, v)
            layer.keys, layer.values = k, v
            if src.is_sliding:
                layer.cumulative_length = prefix
                past.sliding[i] = ([k], [v])
        self.past = None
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
        nbytes = sum(
            x.nbytes
            for layer in self.past.layers
            if layer.is_initialized
            for x in (layer.keys, layer.values)
        )
        free, _ = torch.cuda.mem_get_info(device)
        # The next turn may need the old prefix, a reorder, and an appended
        # cache. Retain GPU KV when there is room for the transient copies.
        # A fixed byte limit sends otherwise fitting prefixes over PCIe twice
        # per native turn, especially on long, partially completed waves.
        if nbytes > free // 3:
            for layer in self.past.layers:
                if layer.is_initialized:
                    layer.keys = layer.keys.cpu()
                    layer.values = layer.values.cpu()
            return nbytes
        return 0
