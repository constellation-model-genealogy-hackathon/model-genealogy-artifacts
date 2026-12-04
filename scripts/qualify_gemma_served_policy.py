"""Compare a loopback inference server with the live BF16 Gemma text policy."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import requests
import torch

from genealogy_artifacts import posttrain_vllm_rollout as rollout
from genealogy_artifacts.posttrain_weights import (
    TensorFiles,
    construct_sharded_model,
    layout,
    read_config,
    read_parameter,
)


@torch.no_grad()
def reference(model):
    training = model.training
    rows = []
    try:
        model.eval()
        for index, length in enumerate((17, 89, 1027, 1283)):
            prompt = [
                (32 + 13 * i + 73 * index) % (model.config.vocab_size - 1)
                for i in range(length)
            ]
            inputs = torch.tensor([prompt], device=model.device)
            logits = model(inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
            rows.append((prompt, logits.float().log_softmax(-1).cpu()))
    finally:
        model.train(training)
    return rows


def compare(client, url, rows, *, full_vocab=False):
    checks = []
    for index, (prompt, reference_scores) in enumerate(rows):
        ids = reference_scores.topk(8).indices
        full = full_vocab and index in (0, 2)
        options = (
            {"logprobs": -1}
            if full
            else {
                "logprobs": len(ids),
                "logprob_token_ids": ids.tolist(),
            }
        )
        reply = rollout.request(
            client,
            url,
            "/v1/completions",
            json=dict(
                model="live-policy",
                prompt=prompt,
                max_tokens=1,
                temperature=0,
                top_p=1.0,
                top_k=-1,
                add_special_tokens=False,
                return_token_ids=True,
                return_tokens_as_token_ids=True,
                **options,
            ),
        )
        (choice,) = reply["choices"]
        if choice["prompt_token_ids"] != prompt:
            raise ValueError("The serving engine changed the reference prompt")
        scores = choice["logprobs"]["top_logprobs"][0]
        actual = torch.tensor([scores[f"token_id:{i}"] for i in ids.tolist()])
        difference = actual - reference_scores[ids]
        row = dict(
            prefix=len(prompt),
            reference_argmax=ids[0].item(),
            actual_argmax=choice["token_ids"][0],
            max_logprob_error=difference.abs().max().item(),
        )
        if full:
            observed = torch.tensor(
                [scores[f"token_id:{i}"] for i in range(reference_scores.numel())]
            )
            if not torch.isfinite(observed).all():
                raise ValueError("Non-finite serving log probability")
            probabilities = reference_scores.exp()
            row.update(
                full_vocab=observed.numel(),
                kl_reference_to_served=(probabilities * (reference_scores - observed))
                .sum()
                .item(),
                total_variation=(
                    (probabilities - observed.exp()).abs().sum() / 2
                ).item(),
            )
        checks.append(row)
    matches = sum(r["actual_argmax"] == r["reference_argmax"] for r in checks)
    maximum = max(r["max_logprob_error"] for r in checks)
    result = dict(
        checked_prefixes=len(rows),
        matching_argmax=matches,
        max_top8_logprob_error=maximum,
        checks=checks,
    )
    if (
        not all(math.isfinite(r["max_logprob_error"]) for r in checks)
        or maximum > 0.2
        or matches < len(rows) - 1
    ):
        raise ValueError(f"Live policy reference failed: {json.dumps(result)}")
    return result


@contextmanager
def checked_weight_updates():
    """Measure the sender and receiver inside each timed trainer update."""
    original_push, original_run = rollout.push_live_weights, rollout.concurrent_episodes
    rows = None

    def push(mesh, model, client, url, version):
        nonlocal rows
        rows = mesh.all(lambda: reference(model))
        original_push(mesh, model, client, url, version)

    def run(controller, batch, spec, seed, url):
        with requests.Session() as client:
            client.trust_env = False
            result = compare(client, url, rows)
        result["weight_version"] = str(seed)
        print(json.dumps({"event": "colocated_policy_reference", **result}), flush=True)
        items = original_run(controller, batch, spec, seed, url)
        controller.replica_metrics[0]["policy_reference"] = result
        return items

    with (
        patch.object(rollout, "push_live_weights", push),
        patch.object(rollout, "concurrent_episodes", run),
    ):
        yield


def main():
    from transformers.initialization import no_init_weights

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("reference")
    capture.add_argument("checkpoint", type=Path)
    capture.add_argument("out", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("--port", type=int, default=19887)
    args = parser.parse_args()
    if args.command == "reference":
        config = read_config(args.checkpoint)
        files = TensorFiles(args.checkpoint, config)
        config.transformers_weights = None
        with no_init_weights(), torch.device("cuda"):
            model = construct_sharded_model(config)
        model.tie_weights()
        with torch.no_grad():
            for tensor, names in layout(model, files):
                tensor.copy_(read_parameter(files, names, tensor.shape, tensor.dtype))
        torch.save(reference(model), args.out)
    else:
        with requests.Session() as client:
            client.trust_env = False
            rows = torch.load(args.reference, weights_only=True)
            print(
                json.dumps(
                    compare(
                        client, f"http://127.0.0.1:{args.port}", rows, full_vocab=True
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
