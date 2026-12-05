"""Batch target-policy verification of prompt-lookup candidates for one live row."""

import torch
from transformers.generation.candidate_generator import PromptLookupCandidateGenerator


def verify_tail(
    model,
    prefix,
    past,
    budget,
    draft_width,
    processors,
    stops,
    *,
    sample,
    synchronize_draws=None,
):
    """Accept each draft token only when it equals a draw from the live policy."""
    seen = prefix.cpu()
    start = seen.size(1)
    end = start + budget
    proposer = PromptLookupCandidateGenerator(
        eos_token_id=torch.tensor(stops, device="cpu", dtype=torch.long),
        num_output_tokens=draft_width,
        max_matching_ngram_size=4,
        max_length=end,
    )
    mask = prefix.new_ones((1, end))
    stats = {
        "prompt_lookup_forwards": 0,
        "prompt_lookup_proposed": 0,
        "prompt_lookup_accepted": 0,
    }
    past.activate_past_recording()
    while seen.size(1) < end:
        length = seen.size(1)
        candidates, _ = proposer.get_candidates(seen)
        # The verifier draws one more token than the proposal contains.
        draft = candidates[:, length : end - 1]
        block = torch.cat((seen[:, -1:], draft), dim=1).to(prefix.device)
        positions = torch.arange(
            length - 1, length - 1 + block.size(1), device=prefix.device
        )
        out = model(
            input_ids=block,
            position_ids=positions[None, :],
            attention_mask=mask[:, : length + draft.size(1)],
            past_key_values=past,
            use_cache=True,
            logits_to_keep=block.size(1),
        )
        # The caller only allows position-independent suppression and temperature.
        scores = processors(None, out.logits[0].float())
        chosen = (
            torch.multinomial(scores.softmax(-1), 1).flatten()
            if sample
            else scores.argmax(-1)
        )
        if synchronize_draws is not None:
            synchronize_draws(chosen)
        chosen = chosen.cpu()
        mismatch = (chosen[: draft.size(1)] != draft[0]).nonzero()
        matched = int(mismatch[0, 0]) if mismatch.numel() else draft.size(1)
        accepted = chosen[: matched + 1]
        eos = next(
            (i for i, token in enumerate(accepted.tolist()) if token in stops), None
        )
        if eos is not None:
            accepted = accepted[: eos + 1]
        # Keep exactly the cache preceding the last accepted token. Recording
        # lets a sliding layer restore its valid window even after a rejected draft.
        past.crop(accepted.numel() - block.size(1))
        seen = torch.cat((seen, accepted[None, :]), dim=1)
        stats["prompt_lookup_forwards"] += 1
        stats["prompt_lookup_proposed"] += draft.size(1)
        stats["prompt_lookup_accepted"] += min(matched, accepted.numel())
        if eos is not None:
            break
    return seen[:, start:].to(prefix.device), stats
