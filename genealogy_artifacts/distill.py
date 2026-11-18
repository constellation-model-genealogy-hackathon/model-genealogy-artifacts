"""Extract Apertus text weights, distill with Accelerate, and export blind models."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .frozen import checked_dataset
from .models import (
    checkpoint_fingerprint,
    export_blind,
    extract_command,
    load_text,
    save_delivery_weights,
    source_parity,
    verify_source,
)
from .qualification import (
    check_restart,
    check_restart_weights,
    qualify,
    read_benchmark,
    select_backend,
)
from .recipe import checksum, read_json, read_recipe, require_approval, write_json
from .starter import verify_export
from .synth import positive
from .tokenization import load_recipe_tokenizer
from .training import read_training_data, run_training


def common_tokenizer(command):
    command.add_argument("--tokenizer-cache", default="data/tokenizer")


def common_training(command):
    command.add_argument("--recipe", required=True)
    command.add_argument("--data", required=True)
    command.add_argument("--text-checkpoint", required=True)
    command.add_argument("--approved-recipe-sha256", required=True)
    command.add_argument("--attention", default="flash_attention_2")
    command.add_argument("--chunk-size", type=positive, default=256)
    common_tokenizer(command)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--recipes", default="configs/cohort-v1.yaml")
    commands = root.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--source-snapshot", required=True)
    extract.add_argument("--out", required=True)
    common_tokenizer(extract)
    parity = commands.add_parser("source-parity")
    parity.add_argument("--source-snapshot", required=True)
    parity.add_argument("--text-checkpoint", required=True)
    parity.add_argument("--device", default="cpu")
    parity.add_argument("--report", required=True)
    common_tokenizer(parity)
    train = commands.add_parser("train")
    common_training(train)
    train.add_argument("--backend", choices=["cpu", "zero3", "fsdp2"], required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--eval-data")
    train.add_argument("--eval-recipe", default="evaluation")
    train.add_argument("--resume")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--micro-batch-packs", type=positive, default=1)
    train.add_argument("--accumulation", type=positive, default=1)
    train.add_argument("--epochs", type=positive, default=1)
    train.add_argument("--steps", type=positive)
    train.add_argument("--stop-after", type=positive)
    train.add_argument("--checkpoint-every", type=positive, default=10)
    train.add_argument("--eval-every", type=positive, default=10)
    train.add_argument("--loss", choices=["dense", "chunked"], default="chunked")
    train.add_argument("--xielu", choices=["reference", "fused"], default="reference")
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--peak-tflops", type=float, default=989.0)
    numerical = commands.add_parser("qualify")
    common_training(numerical)
    numerical.add_argument("--examples", type=positive, default=2)
    numerical.add_argument("--test-fused-xielu", action="store_true")
    numerical.add_argument("--device", default="cuda")
    numerical.add_argument("--report", required=True)
    export = commands.add_parser("export")
    export.add_argument("--recipe", required=True)
    export.add_argument("--text-checkpoint")
    export.add_argument("--run")
    export.add_argument("--data")
    export.add_argument("--qualification-only", action="store_true")
    export.add_argument("--delivery", required=True)
    export.add_argument("--registry", required=True)
    export.add_argument("--approved-recipe-sha256", required=True)
    check_export = commands.add_parser("check-export")
    for field in ("starter", "model", "registry", "run", "report"):
        check_export.add_argument(f"--{field}", required=True)
    check_export.add_argument("--device", default="cpu")
    restart = commands.add_parser("check-restart")
    restart.add_argument("--reference", required=True)
    restart.add_argument("--resumed", required=True)
    restart.add_argument("--report", required=True)
    restart.add_argument("--source-parity")
    restart.add_argument("--export-check")
    compare = commands.add_parser("compare")
    for field in ("zero3", "fsdp2", "zero3-checks", "fsdp2-checks", "numerical"):
        compare.add_argument(f"--{field}", required=True)
    return root


def export_command(args, config, digest):
    recipe = config["recipes"][args.recipe]
    dataset = None
    if recipe["mix"]:
        if not args.run or not args.data or args.text_checkpoint:
            raise ValueError("Trained exports require a completed --run and its --data")
        run = read_benchmark(args.run)
        dataset = checked_dataset(args.data)
        if (
            not run["completed"]
            or run["contract"]["recipe"] != args.recipe
            or run["contract"]["recipe_sha256"] != digest
            or run["dataset_sha256"] != checksum(Path(args.data) / "dataset.json")
        ):
            raise ValueError("Run and dataset do not match the approved export")
        total = sum(step["supervised_tokens"] for step in run["history"])
        if total != dataset["supervised_tokens"] and not args.qualification_only:
            raise ValueError("Delivery requires the approved supervised-token exposure")
        checkpoint = Path(args.run) / "weights"
    else:
        if not args.text_checkpoint or args.run or args.data:
            raise ValueError(
                "Base exports require only the extracted --text-checkpoint"
            )
        checkpoint = Path(args.text_checkpoint)
        checkpoint_fingerprint(checkpoint, config, official=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            model = load_text(checkpoint, dtype=torch.bfloat16)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            save_delivery_weights(
                model, tokenizer, staging, model.state_dict(), torch.bfloat16
            )
            return export_blind(
                config,
                digest,
                args.recipe,
                staging,
                dataset,
                args.delivery,
                args.registry,
            )
    return export_blind(
        config,
        digest,
        args.recipe,
        checkpoint,
        dataset,
        args.delivery,
        args.registry,
    )


def main():
    root = parser()
    args = root.parse_args()
    try:
        if args.command == "compare":
            result = select_backend(
                read_benchmark(args.zero3),
                read_benchmark(args.fsdp2),
                read_json(args.zero3_checks),
                read_json(args.fsdp2_checks),
                read_json(args.numerical),
            )
            print(json.dumps(result, indent=2))
            return
        if args.command == "check-export":
            result = verify_export(
                args.starter,
                args.model,
                args.registry,
                args.run,
                args.device,
            )
            write_json(args.report, result)
            return
        if args.command == "check-restart":
            result = check_restart(
                read_benchmark(args.reference), read_benchmark(args.resumed)
            )
            result["max_restart_weight_diff"] = check_restart_weights(
                args.reference, args.resumed
            )
            if args.source_parity:
                source = read_json(args.source_parity)
                result["source_parity"] = (
                    source["status"] == "passed"
                    and source["initial_weights"]
                    == result["contract"]["initial_weights"]
                )
            if args.export_check:
                export_check = read_json(args.export_check)
                result["blind_export_load_and_score"] = (
                    export_check["status"] == "passed"
                    and export_check["backend"] == result["backend"]
                    and export_check["contract"] == result["contract"]
                )
            write_json(args.report, result)
            return
        config, digest = read_recipe(args.recipes)
        if args.command == "extract":
            extract_command(args, config)
            return
        if args.command == "source-parity":
            verify_source(args.source_snapshot, config)
            tokenizer, _ = load_recipe_tokenizer(config, args.tokenizer_cache)
            result = source_parity(
                args.source_snapshot, args.text_checkpoint, tokenizer, args.device
            )
            write_json(
                args.report,
                {
                    **result,
                    "status": "passed",
                    "initial_weights": checkpoint_fingerprint(
                        args.text_checkpoint, config, official=True
                    ),
                },
            )
            return
        require_approval(digest, args.approved_recipe_sha256)
        if args.command == "train":
            if args.peak_tflops <= 0 or args.learning_rate <= 0:
                raise ValueError("Peak FLOP/s and learning rate must be positive")
            if args.backend == "cpu" and (
                args.attention != "eager" or args.xielu != "reference"
            ):
                raise ValueError(
                    "CPU checks require --attention eager and reference xIELU"
                )
            if args.backend != "cpu" and not (
                args.attention.startswith("flash_attention_")
                or "flash-attn" in args.attention
            ):
                raise ValueError(
                    "Production batching requires a varlen FlashAttention backend"
                )
            args.initial_weights = checkpoint_fingerprint(
                args.text_checkpoint,
                config,
                official=args.backend != "cpu",
            )
            run_training(args, config, digest)
        elif args.command == "qualify":
            _, hashes = load_recipe_tokenizer(config, args.tokenizer_cache)
            report = read_training_data(args.data, config, digest, args.recipe, hashes)
            fingerprint = checkpoint_fingerprint(
                args.text_checkpoint, config, official=True
            )
            write_json(args.report, qualify(args, report, fingerprint))
        else:
            print(export_command(args, config, digest))
    except subprocess.CalledProcessError as error:
        root.exit(1, f"Starter check failed: {error.stderr}\n")
    except (ValueError, RuntimeError, KeyError, OSError, AssertionError) as error:
        root.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
