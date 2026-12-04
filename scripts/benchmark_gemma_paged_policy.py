"""Compare served Gemma 31B probabilities with the trainer and time fixed draws."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch


def pinned_rms_forward(module, inputs):
    state = inputs.float()
    normed = state * torch.pow(
        state.square().mean(-1, keepdim=True) + module.variance_epsilon, -0.5
    )
    if module.has_weight:
        normed = normed * module.weight.float()
    return normed.to(inputs.dtype)


def run(args):
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models import gemma4

    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    if text["model_type"] != "gemma4_text" or text["num_hidden_layers"] != 60:
        raise ValueError("This normalization comparison uses the 60-layer Gemma 31B")
    reference = torch.load(args.reference, weights_only=True)
    if args.native_groups and len(reference) != 8:
        raise ValueError("Expected four native prompt and continuation pairs")

    if args.native_groups:
        for (prompt, _), (extension, _) in zip(
            reference[::2], reference[1::2], strict=True
        ):
            if extension[:-8] != prompt or len(extension) != len(prompt) + 8:
                raise ValueError(
                    "Expected a native prompt followed by its eight-token extension"
                )

    if args.pinned_norm:

        class PinnedRMSNorm(gemma4.RMSNorm):
            forward = pinned_rms_forward

        gemma4.RMSNorm = PinnedRMSNorm
    llm = LLM(
        model=str(args.checkpoint),
        model_impl="vllm",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=16384,
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        skip_tokenizer_init=True,
        language_model_only=True,
        enforce_eager=True,
        kv_cache_memory_bytes=32 << 30,
        attention_config={"backend": "TRITON_ATTN"},
        ir_op_priority={"rms_norm": ["native"], "fused_add_rms_norm": ["native"]},
        generation_config="vllm",
        max_logprobs=-1,
        disable_log_stats=True,
    )

    def inspect_model(model):
        from collections import Counter

        backends = Counter(
            f"{layer.head_size}/{layer.attn_backend.get_name()}"
            for layer in model.modules()
            if hasattr(layer, "attn_backend") and hasattr(layer, "head_size")
        )
        norms = sum(
            type(layer).__name__ == "PinnedRMSNorm" for layer in model.modules()
        )
        return dict(backends), norms

    ((backends, norms),) = llm.apply_model(inspect_model)
    if backends != {"256/TRITON_ATTN": 50, "512/TRITON_ATTN": 10}:
        raise ValueError(f"Unexpected serving attention layers {backends}")
    if args.pinned_norm and norms < 60:
        raise ValueError(
            "The Gemma normalization patch did not reach the serving model"
        )
    checks, observed = [], []
    for ids, expected in reference:
        result = llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(max_tokens=1, temperature=0, logprobs=-1, detokenize=False),
            use_tqdm=False,
        )[0].outputs[0]
        actual = torch.tensor(
            [result.logprobs[0][i].logprob for i in range(expected.numel())]
        )
        if not torch.isfinite(actual).all():
            raise ValueError("Non-finite serving log probabilities")
        observed.append(actual)
        top = expected.topk(8).indices
        prior, served = (torch.log_softmax(x / 0.8, dim=-1) for x in (expected, actual))
        checks.append(
            dict(
                prefix=len(ids),
                argmax_match=top[0].item() == result.token_ids[0],
                max_top8=(actual - expected)[top].abs().max().item(),
                tv=(actual.exp() - expected.exp()).abs().sum().item() / 2,
                sampling_tv=(served.exp() - prior.exp()).abs().sum().item() / 2,
                sampling_kl=(prior.exp() * (prior - served)).sum().item(),
                independent_reference_disagreement=1
                - prior.exp().dot(prior.exp()).item(),
                independent_cross_backend_disagreement=1
                - prior.exp().dot(served.exp()).item(),
            )
        )
    if args.scores:
        torch.save(observed, args.scores)
    result = dict(
        checks=checks,
        max_top8=max(x["max_top8"] for x in checks),
        greedy=sum(x["argmax_match"] for x in checks),
        normalization="pinned" if args.pinned_norm else "native",
        attention_backends=backends,
        patched_norm_modules=norms,
        cache_gib=32,
        gpus=1,
        serving="vLLM eager BF16 Triton paged attention",
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.native_groups:
        # Each group starts at the exact same native reset prefix as in GRPO.
        # Clear inter-trial KV reuse. Within-trial prefix sharing stays enabled.
        prompts = [
            {"prompt_token_ids": ids} for ids, _ in reference[::2] for _ in range(8)
        ]
        elapsed = []
        for repetition in range(4):
            if llm.reset_prefix_cache() is False:
                raise RuntimeError("Unable to reset serving prefix cache")
            started = perf_counter()
            output = llm.generate(
                prompts,
                SamplingParams(
                    temperature=0.8,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=64,
                    min_tokens=64,
                    ignore_eos=True,
                    seed=8102 + repetition,
                    detokenize=False,
                ),
                use_tqdm=False,
            )
            seconds = perf_counter() - started
            tokens = sum(len(item.outputs[0].token_ids) for item in output)
            if tokens != 2048:
                raise ValueError("Incomplete fixed-work generation")
            if repetition:
                elapsed.append(seconds)
        result["fixed_generation"] = dict(
            prompts=4,
            draws_per_prompt=8,
            new_tokens_per_draw=64,
            generated_tokens=tokens,
            seconds=elapsed,
            generated_tokens_per_second=tokens / statistics.median(elapsed),
            includes_prefill=True,
            optimizer_updates=0,
        )
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--pinned-norm", action="store_true")
    parser.add_argument("--native-groups", action="store_true")
    run(parser.parse_args())
