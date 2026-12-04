"""Measure BF16 one-token graph replay at fixed work on released text weights."""

import argparse
import gc
import json
import statistics
import sys
from contextlib import redirect_stdout
from time import perf_counter

# The pinned Transformers build can print documentation diagnostics during
# import. Keep the machine-readable timing receipt's stdout channel clean.
with redirect_stdout(sys.stderr):
    import torch
    from transformers.initialization import no_init_weights

    from genealogy_artifacts.posttrain_graph_decode import DecodeGraph
    from genealogy_artifacts.posttrain_weights import (
        GEMMA_TEXT,
        TensorFiles,
        construct_sharded_model,
        layout,
        read_config,
        read_parameter,
    )


@torch.no_grad()
def run(args):
    if min(args.batch, args.prompt, args.tokens, args.repeats) < 1:
        raise ValueError(
            "Batch, prompt length, replay length and repeats must be positive"
        )
    config = read_config(args.checkpoint)
    text = config.get_text_config()
    gemma = text.model_type in GEMMA_TEXT
    if not gemma and text.model_type != "apertus1p5_text":
        raise ValueError("The fixed-work decoder comparison supports Gemma and Apertus")
    end = args.prompt + args.tokens
    if not end <= args.capacity <= text.max_position_embeddings:
        raise ValueError(
            "Cache capacity must cover the trace and fit the model context"
        )
    files = TensorFiles(args.checkpoint, config)
    config.transformers_weights = None
    with no_init_weights(), torch.device("cuda"):
        model = construct_sharded_model(config)
    model.tie_weights()
    model.eval()
    for tensor, names in layout(model, files):
        tensor.copy_(read_parameter(files, names, tensor.shape, tensor.dtype))

    device = model.device
    prompt = (
        torch.arange(args.prompt, device=device)[None, :] % (text.vocab_size - 32) + 32
    )
    past = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
    rows = torch.zeros(args.batch, device=device, dtype=torch.long)
    trace = (
        torch.arange(args.tokens * args.batch, device=device).reshape(
            args.tokens, args.batch
        )
        + args.prompt
        + 32
    ) % text.vocab_size
    reference = None
    results = []
    for backend in (("grouped", "split") if gemma else ("grouped",)):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        graph = DecodeGraph(
            model, past, args.batch, args.capacity, split_sliding=backend == "split"
        )
        graph.starts.zero_()
        times = []
        for repeat in range(args.repeats + 1):
            graph.cache.fill(past, rows, args.prompt)
            torch.cuda.synchronize()
            start = perf_counter()
            for i, tokens in enumerate(trace):
                logits = graph.replay(tokens, args.prompt + i)
            torch.cuda.synchronize()
            if repeat:
                times.append(perf_counter() - start)
        observed = logits.float().cpu()
        if reference is None:
            reference = observed
        difference = observed - reference
        seconds = statistics.median(times)
        results.append(
            {
                "sliding_decode_backend": backend if gemma else None,
                "global_decode_backend": "split" if gemma else "grouped",
                "median_seconds": seconds,
                "decoded_tokens_per_second": args.batch * args.tokens / seconds,
                "relative_l2_final_logits": difference.norm().item()
                / max(reference.norm().item(), 1.0e-30),
                "max_abs_final_logits": difference.abs().max().item(),
                "matching_final_argmax_rows": (
                    reference.argmax(-1) == observed.argmax(-1)
                )
                .sum()
                .item(),
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        )
        del graph, logits
    return {
        "gpu": torch.cuda.get_device_name(),
        "text_model": text.model_type,
        "text_parameters": sum(p.numel() for p in model.parameters()),
        "precision": "BF16",
        "batch": args.batch,
        "prompt_tokens": args.prompt,
        "forced_decode_tokens_per_row": args.tokens,
        "capacity": args.capacity,
        "timed_repeats": args.repeats,
        "measurements": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    with redirect_stdout(sys.stderr):
        receipt = run(parser.parse_args())
    print(json.dumps(receipt, indent=2))
