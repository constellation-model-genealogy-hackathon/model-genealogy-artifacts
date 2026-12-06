"""Extract Apertus text weights, distill with Accelerate, and export blind models."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from .attention import FLEX_FA4
from .benchmark import (
    TASKS,
    retry_benchmarks,
    run_benchmarks,
    score_saved_tau,
    serve_checkpoint,
)
from .cli_args import CHECKPOINT_SCOPES, checkpoint_interval, positive
from .recipe import checksum, read_json, read_recipe, require_approval, write_json


def common_tokenizer(command):
    command.add_argument("--tokenizer-cache", default="data/tokenizer")


def common_training(command, *, synthetic=False):
    command.add_argument("--recipe", required=not synthetic)
    command.add_argument("--data", required=not synthetic)
    command.add_argument("--text-checkpoint", required=True)
    command.add_argument("--approved-recipe-sha256", required=not synthetic)
    command.add_argument(
        "--attention",
        choices=(FLEX_FA4, "eager"),
        help="Use packed FlexAttention on CUDA or the eager reference on CPU",
    )
    command.add_argument("--chunk-size", type=positive, default=256)
    command.add_argument(
        "--static-model-replay",
        action="store_true",
        default=None,
        help="Use a fixed-shape whole-model Apertus training graph with root FSDP2",
    )
    command.add_argument(
        "--compiled-rmsnorm",
        action="store_true",
        help="Fuse the Apertus RMSNorm operations with TorchInductor",
    )
    command.add_argument(
        "--fused-loss-chunk-multiplier",
        type=positive,
        help="Multiply Liger's temporary logits budget above its default of 1",
    )
    common_tokenizer(command)


def lora_options(command):
    command.add_argument("--method", choices=("full", "lora"))
    command.add_argument("--lora-rank", type=positive)
    command.add_argument("--lora-alpha", type=float)
    command.add_argument("--lora-targets", nargs="+")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--recipes", default="configs/cohort-v1.yaml")
    commands = root.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--checkpoint", required=True)
    serve.add_argument("--adapter", help="Load a LoRA adapter on its pinned base")
    serve.add_argument("--model-alias")
    serve.add_argument("--port", type=positive, default=8000)
    serve.add_argument(
        "--device",
        choices=["cuda", "cpu", "auto"],
        default="cuda",
        help="Use auto to let Transformers place model layers across available devices",
    )
    serve.add_argument("--attention")
    serve.add_argument("--continuous-batching", action="store_true")
    serve.add_argument("--max-batch-tokens", type=positive)
    serve.add_argument("--cache-page-size", type=positive)
    serve.add_argument("--cache-memory-fraction", type=float)
    serve.add_argument("--compiled-xielu", action="store_true")
    serve.add_argument("--no-prefix-cache", action="store_true")
    serve.add_argument("--dry-run", action="store_true")
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("tasks", nargs="+", choices=list(TASKS))
    benchmark.add_argument("--model", required=True)
    benchmark.add_argument("--model-base-url")
    benchmark.add_argument("--inspect-chat-completions", action="store_true")
    benchmark.add_argument("--inspect-max-tokens", type=positive)
    benchmark.add_argument("--inspect-max-tasks", type=positive)
    benchmark.add_argument("--inspect-sample-id", action="append", default=[])
    benchmark.add_argument("--inspect-sandbox-prebuilt", action="store_true")
    benchmark.add_argument(
        "--inspect-checkpoint",
        help="Inspect checkpoint trigger or config path, e.g. turn:10",
    )
    benchmark.add_argument("--log-dir", required=True)
    benchmark.add_argument("--limit", type=positive)
    benchmark.add_argument("--max-connections", type=positive, default=32)
    benchmark.add_argument("--max-samples", type=positive, default=32)
    benchmark.add_argument("--max-sandboxes", type=positive)
    benchmark.add_argument("--dry-run", action="store_true")
    benchmark.add_argument("--omni-judge")
    benchmark.add_argument("--omni-judge-base-url")
    benchmark.add_argument("--gpqa-epochs", type=positive)
    benchmark.add_argument("--tau-workers", type=positive, default=1)
    benchmark.add_argument("--tau-agent-max-tokens", type=positive)
    benchmark.add_argument(
        "--tau-max-steps",
        type=positive,
        help="Limit simulation steps in an explicitly selected τ-bench smoke run",
    )
    benchmark.add_argument("--tau-data-dir")
    benchmark.add_argument("--tau-user-model")
    benchmark.add_argument("--tau-user-base-url")
    benchmark.add_argument("--tau-communicate-judge")
    benchmark.add_argument("--tau-communicate-judge-base-url")
    benchmark.add_argument("--tau-assertion-judge-base-url")
    benchmark.add_argument("--tau-domain", choices=["airline", "retail", "telecom"])
    benchmark.add_argument("--tau-task-id", action="append", default=[])
    benchmark.add_argument(
        "--tau-language", choices=["en", "es", "pt", "hi", "zh", "ko"]
    )
    benchmark.add_argument("--arena-checkout")
    benchmark.add_argument("--arena-python")
    benchmark.add_argument("--arena-endpoints")
    benchmark.add_argument("--arena-question-id", action="append", default=[])
    benchmark.add_argument(
        "--arena-phase", choices=["answers", "judge", "score"], default="answers"
    )
    benchmark.add_argument(
        "--arena-category",
        choices=["hard_prompt", "creative_writing"],
        default="hard_prompt",
    )
    retry_benchmark = commands.add_parser("benchmark-retry")
    retry_benchmark.add_argument("logs", nargs="+")
    retry_benchmark.add_argument("--max-connections", type=positive)
    retry_benchmark.add_argument("--max-samples", type=positive)
    retry_benchmark.add_argument("--max-sandboxes", type=positive)
    retry_benchmark.add_argument(
        "--inspect-checkpoint",
        help="Checkpoint trigger or config path from the original Inspect run",
    )
    retry_benchmark.add_argument("--dry-run", action="store_true")
    tau_score = commands.add_parser("benchmark-tau-score")
    tau_score.add_argument("--results", required=True, help="Saved matrix directory")
    tau_score.add_argument(
        "--tau-python", required=True, help="Python with the pinned tau2 installation"
    )
    tau_score.add_argument("--tau-data-dir")
    tau_score.add_argument("--report")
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
    common_training(train, synthetic=True)
    train.add_argument(
        "--backend",
        choices=["cpu", "cuda-local", "zero3", "zero2-local", "zero3-local", "fsdp2"],
        required=True,
    )
    train.add_argument("--out", required=True)
    train.add_argument(
        "--checkpoint-verify-workers",
        type=positive,
        default=1,
        help="Parallel SHA-256 workers for verifying the local model files",
    )
    train.add_argument(
        "--synthetic-packs", type=positive, help="Run local qualification"
    )
    train.add_argument(
        "--synthetic-length-profile",
        choices=["short", "mixed", "single", "long-target"],
        help=(
            "Use short sequences or include medium and long sequences "
            "in each qualification pack"
        ),
    )
    train.add_argument(
        "--synthetic-context",
        type=positive,
        help="Maximum input tokens per synthetic pack (default 4096)",
    )
    train.add_argument("--save-qualification-state", action="store_true")
    train.add_argument(
        "--qualification-weight-digest",
        action="store_true",
        help="Hash updated single-rank ZeRO-3 weights without writing a model export",
    )
    train.add_argument(
        "--qualification-intermediate-checkpoints",
        action="store_true",
        help="Save intermediate restart checkpoints and final weights for comparison",
    )
    train.add_argument(
        "--qualification-restart-reference",
        type=Path,
        help="Compare a synthetic resume with a reference run without a second export",
    )
    train.add_argument(
        "--qualification-skip-base-weight-load",
        action="store_true",
        help="Load ZeRO-3 weights from the restart state after config-only setup",
    )
    train.add_argument("--discard-cold-adam-state", action="store_true")
    train.add_argument(
        "--local-zero3-file-backed-adam",
        action=argparse.BooleanOptionalAction,
        help="Keep synthetic BF16 ZeRO-3 Adam moments in temporary shared files",
    )
    train.add_argument(
        "--local-zero3-file-backed-adam-gib",
        type=positive,
        help="Cap the number of GiB of Adam moments stored in temporary files",
    )
    train.add_argument(
        "--local-zero3-fused-cpu-adam",
        action="store_true",
        default=None,
        help="Fuse gradient clipping and BF16 CPU AdamW in local synthetic runs",
    )
    train.add_argument(
        "--local-zero3-cpu-adam-threads",
        type=positive,
        help="Set fused CPU AdamW and moment codec threads independently of PyTorch",
    )
    train.add_argument(
        "--local-zero3-compressed-adam",
        action=argparse.BooleanOptionalAction,
        help="Keep synthetic BF16 Adam moments losslessly compressed in RAM",
    )
    train.add_argument(
        "--local-zero3-chunk-local-adam",
        action="store_true",
        help="Qualify chunk-local warm updates for compressed CPU Adam moments",
    )
    train.add_argument(
        "--local-zero3-cuda-streamed-adam",
        action=argparse.BooleanOptionalAction,
        help="Stream compressed BF16 AdamW tiles through CUDA for synthetic ZeRO-3",
    )
    train.add_argument(
        "--local-zero3-adam-exponent-escape",
        action=argparse.BooleanOptionalAction,
        help="Store frequent BF16 Adam exponents in fewer bits on AVX-512 VBMI2 hosts",
    )
    train.add_argument(
        "--local-zero3-adam-implicit-sign",
        action=argparse.BooleanOptionalAction,
        help="Omit redundant BF16 Adam sign bits in blocks with all sign bits clear",
    )
    train.add_argument(
        "--local-zero3-adam-prefetch-mib",
        type=positive,
        help="Bound the read-ahead hint for compressed CPU Adam moments",
    )
    train.add_argument(
        "--local-zero3-adam-direct-pack",
        action="store_true",
        help="Write compressed Adam moments directly into their final buffer",
    )
    train.add_argument(
        "--local-zero3-adam-anonymous-moments",
        action="store_true",
        help="Use pageable anonymous mappings for in-RAM packed Adam tiles",
    )
    train.add_argument(
        "--local-zero3-adam-pin-moments-mib",
        type=positive,
        help="Pin streamed CUDA AdamW moments for subgroups within a dense-size budget",
    )
    train.add_argument(
        "--local-zero3-defer-first-adam-moments",
        action=argparse.BooleanOptionalAction,
        help="Reconstruct the first BF16 AdamW moments from one lossless gradient tile",
    )
    train.add_argument(
        "--local-zero3-compressed-adam-spill-gib",
        type=positive,
        help=(
            "Spill compressed Adam subgroups with up to this many "
            "dense GiB to temporary files"
        ),
    )
    lora_options(train)
    optimizer_precision = train.add_mutually_exclusive_group()
    optimizer_precision.add_argument("--local-bf16-optimizer", action="store_true")
    optimizer_precision.add_argument(
        "--local-bf16-master",
        action="store_true",
        help="Use BF16 offloaded master weights and gradients with FP32 Adam moments",
    )
    train.add_argument(
        "--local-reduce-bucket-elements",
        type=positive,
        help="Number of elements in each local ZeRO gradient reduction buffer",
    )
    train.add_argument(
        "--local-zero2-low-memory-grad-norm",
        action="store_true",
        help="Bound the temporary workspace for ZeRO-2 gradient clipping",
    )
    train.add_argument(
        "--local-zero2-direct-weight-copy",
        action="store_true",
        help="Copy pinned BF16 ZeRO-2 master weights directly to the GPU",
    )
    train.add_argument(
        "--local-zero3-subgroup-elements",
        type=positive,
        help="Target number of parameters per offloaded ZeRO-3 optimizer subgroup",
    )
    train.add_argument(
        "--local-zero3-share-bf16-weights",
        action="store_true",
        help="Share pinned BF16 parameter and optimizer weights from engine setup",
    )
    train.add_argument(
        "--local-zero3-direct-weight-load",
        action="store_true",
        help="Copy the verified checkpoint directly into local BF16 ZeRO-3 partitions",
    )
    train.add_argument(
        "--local-zero3-verify-during-load",
        action="store_true",
        help="Verify each shard's SHA-256 from the bytes copied during direct loading",
    )
    train.add_argument(
        "--local-zero3-share-bf16-gradients",
        action="store_true",
        help="Share pinned BF16 accumulation and optimizer gradients for dense SFT",
    )
    train.add_argument(
        "--local-zero3-gpu-gradients-mib",
        type=positive,
        help=(
            "GPU budget in MiB for whole BF16 gradient subgroups in synthetic training"
        ),
    )
    train.add_argument(
        "--local-zero3-gpu-cold-adam",
        action="store_true",
        help="Update GPU-resident gradient subgroups on CUDA in a cold-only run",
    )
    train.add_argument(
        "--local-zero3-gpu-adam-moments-mib",
        type=positive,
        help="GPU moment budget in MiB for CUDA AdamW on resident gradient subgroups",
    )
    train.add_argument(
        "--local-zero3-single-rank-reduction",
        action=argparse.BooleanOptionalAction,
        help="Bypass identity reduce-scatter on one local GPU for synthetic training",
    )
    train.add_argument(
        "--local-zero3-mapped-grad-accumulation",
        action=argparse.BooleanOptionalAction,
        help="Accumulate large BF16 gradients into pinned host memory on one local GPU",
    )
    train.add_argument(
        "--local-zero3-mapped-grad-boundary",
        action=argparse.BooleanOptionalAction,
        help="Also accumulate mapped gradients at the optimizer boundary",
    )
    train.add_argument(
        "--local-zero3-grad-staging-mib",
        type=positive,
        help="Bound the reusable CUDA buffer for host BF16 gradient accumulation",
    )
    train.add_argument(
        "--local-zero3-grad-staging-duplex",
        action=argparse.BooleanOptionalAction,
        help="Overlap host-to-device and device-to-host gradient staging transfers",
    )
    train.add_argument(
        "--local-zero3-packed-gradients",
        action=argparse.BooleanOptionalAction,
        help=(
            "Keep eligible local ZeRO-3 BF16 gradient subgroups in "
            "pinned packed storage"
        ),
    )
    train.add_argument(
        "--local-zero3-release-final-dense-gradients",
        action=argparse.BooleanOptionalAction,
        help=(
            "Release each pinned dense host gradient subgroup after "
            "its final AdamW update"
        ),
    )
    train.add_argument(
        "--local-zero3-packed-gradient-duplex",
        action=argparse.BooleanOptionalAction,
        help="Overlap packed BF16 gradient transfers and fuse decode with accumulation",
    )
    train.add_argument(
        "--local-zero3-packed-weights",
        action=argparse.BooleanOptionalAction,
        help="Qualify lossless packed BF16 weight offload with streamed AdamW",
    )
    train.add_argument(
        "--local-zero3-direct-pack-weight-load",
        action=argparse.BooleanOptionalAction,
        help="Build packed BF16 weights without a dense host checkpoint allocation",
    )
    train.add_argument(
        "--local-zero3-stream-ordered-fetch",
        action=argparse.BooleanOptionalAction,
        help="Use stream ordering for single-rank ZeRO-3 parameter prefetch",
    )
    train.add_argument(
        "--local-zero3-prefetch-elements",
        type=int,
        help="ZeRO-3 parameter prefetch bucket, in elements (0 disables prefetch)",
    )
    train.add_argument(
        "--local-zero3-live-elements",
        type=int,
        help="ZeRO-3 live parameter budget for prefetch, in elements",
    )
    train.add_argument(
        "--local-zero3-reuse-elements",
        type=int,
        help="Look-ahead distance for retaining a ZeRO-3 parameter, in elements",
    )
    train.add_argument(
        "--local-zero3-persist-param-elements",
        type=int,
        help="Maximum size of each ZeRO-3 parameter kept resident on the GPU",
    )
    train.add_argument(
        "--local-zero3-persist-total-elements",
        type=int,
        help="Total parameter elements kept resident on the GPU by ZeRO-3",
    )
    train.add_argument("--eval-data")
    train.add_argument("--eval-recipe", default="evaluation")
    train.add_argument("--resume")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--micro-batch-packs", type=positive, default=1)
    train.add_argument(
        "--packing", choices=["next-fit", "best-fit"], default="next-fit"
    )
    train.add_argument(
        "--pin-pack-memory",
        action=argparse.BooleanOptionalAction,
        help="Assemble batches directly in pinned host memory for CUDA transfers",
    )
    train.add_argument("--accumulation", type=positive, default=1)
    train.add_argument("--epochs", type=positive, default=1)
    train.add_argument("--steps", type=positive)
    train.add_argument("--stop-after", type=positive)
    train.add_argument("--checkpoint-every", type=positive, default=10)
    train.add_argument("--eval-every", type=positive, default=10)
    train.add_argument(
        "--loss", choices=["dense", "chunked", "fused"], default="chunked"
    )
    train.add_argument(
        "--xielu", choices=["reference", "fused", "compiled"], default="reference"
    )
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.add_argument(
        "--gradient-checkpointing-interval",
        type=checkpoint_interval,
        help="Positive N checkpoints every Nth layer from layer 1; -N skips each Nth",
    )
    train.add_argument(
        "--gradient-checkpointing-scope",
        choices=CHECKPOINT_SCOPES,
        help="Recompute the whole layer, a selected part, or use attention in gaps",
    )
    train.add_argument(
        "--local-zero3-offload-checkpoint-inputs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep whole-layer checkpoint inputs in pinned host memory",
    )
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--peak-tflops", type=float)
    train.add_argument("--profile-step", type=positive)
    train.add_argument(
        "--profile-microbatch",
        type=positive,
        help="Trace only this microbatch within --profile-step (one-based)",
    )
    train.add_argument(
        "--log-synthetic-microbatches-every",
        type=positive,
        help="Log cumulative timing during long synthetic updates",
    )
    numerical = commands.add_parser("qualify")
    common_training(numerical, synthetic=True)
    lora_options(numerical)
    numerical.add_argument("--examples", type=positive, default=2)
    numerical.add_argument(
        "--synthetic-parity",
        action="store_true",
        help="Compare deterministic mixed-length token IDs against eager attention",
    )
    numerical.add_argument("--test-fused-xielu", action="store_true")
    numerical.add_argument("--test-compiled-xielu", action="store_true")
    numerical.add_argument("--test-fused-loss", action="store_true")
    numerical.add_argument(
        "--gradient-checkpointing-scope",
        choices=CHECKPOINT_SCOPES,
    )
    numerical.add_argument(
        "--gradient-checkpointing-interval", type=checkpoint_interval, default=1
    )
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
    local = commands.add_parser("check-local-performance")
    for field in ("run", "checks", "numerical"):
        local.add_argument(f"--{field}", required=True)
    local.add_argument(
        "--data", help="Replay the timed schedule from its frozen dataset"
    )
    local.add_argument(
        "--window", nargs=2, type=positive, metavar=("FIRST_STEP", "LAST_STEP")
    )
    synthetic_compare = commands.add_parser("compare-synthetic-runs")
    for field in ("reference", "candidate"):
        synthetic_compare.add_argument(f"--{field}", required=True)
    synthetic_compare.add_argument("--report")
    compare = commands.add_parser("compare")
    for field in ("zero3", "fsdp2", "zero3-checks", "fsdp2-checks", "numerical"):
        compare.add_argument(f"--{field}", required=True)
    return root


def export_command(args, config, digest):
    from .frozen import checked_dataset
    from .models import (
        checkpoint_fingerprint,
        export_blind,
        load_text,
        save_delivery_weights,
    )
    from .qualification import read_benchmark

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
        import torch
        from transformers import AutoTokenizer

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
                disposable_checkpoint=True,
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
        if args.command == "serve":
            serve_checkpoint(args)
            return
        if args.command == "benchmark":
            run_benchmarks(args)
            return
        if args.command == "benchmark-retry":
            retry_benchmarks(args)
            return
        if args.command == "benchmark-tau-score":
            score_saved_tau(args)
            return
        if args.command == "compare-synthetic-runs":
            from .qualification import compare_synthetic_runs, read_benchmark

            result = compare_synthetic_runs(
                read_benchmark(args.reference), read_benchmark(args.candidate)
            )
            if args.report:
                write_json(args.report, result)
            print(json.dumps(result, indent=2))
            return
        if args.command == "check-local-performance":
            from .qualification import check_local_performance, read_benchmark

            result = check_local_performance(
                read_benchmark(args.run),
                read_json(args.checks),
                read_json(args.numerical),
                window=args.window,
                dataset=args.data,
            )
            print(json.dumps(result, indent=2))
            return
        if args.command == "compare":
            from .qualification import read_benchmark, select_backend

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
            from .starter import verify_export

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
            from .qualification import (
                check_restart,
                check_restart_weights,
                read_benchmark,
            )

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
                    and export_check.get("run_sha256") == result["run_sha256"]
                )
            write_json(args.report, result)
            return
        config, digest = read_recipe(args.recipes)
        if args.command == "extract":
            from .models import extract_command

            extract_command(args, config)
            return
        if args.command == "source-parity":
            from .models import checkpoint_fingerprint, source_parity, verify_source
            from .tokenization import load_recipe_tokenizer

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
        synthetic = args.command == "train" and args.synthetic_packs is not None
        if synthetic:
            if (
                args.recipe
                or args.data
                or args.eval_data
                or args.approved_recipe_sha256
            ):
                raise ValueError(
                    "Synthetic qualification uses only generated token IDs"
                )
            if args.backend not in {
                "zero2-local",
                "zero3-local",
                "cuda-local",
                "zero3",
                "fsdp2",
            }:
                raise ValueError(
                    "Synthetic qualification requires a local CUDA backend"
                )
            if (config["student"]["model"], config["student"]["revision"]) != (
                "swiss-ai/Apertus-v1.5-8B",
                "1519de0ae7f3d114879291810a58259966f64c99",
            ):
                raise ValueError(
                    "Use the pinned final Apertus for synthetic qualification"
                )
        elif args.command == "qualify" and args.synthetic_parity:
            if args.recipe or args.data or args.approved_recipe_sha256:
                raise ValueError("Synthetic parity uses only generated token IDs")
        else:
            require_approval(digest, args.approved_recipe_sha256)
            if args.command == "qualify" and not (args.recipe and args.data):
                raise ValueError("Qualification requires --recipe and --data")
            if args.command == "train" and (
                args.synthetic_length_profile is not None
                or args.synthetic_context is not None
            ):
                raise ValueError("Synthetic length options require --synthetic-packs")
            if args.command == "train" and not (args.recipe and args.data):
                raise ValueError("Cohort training requires --recipe and --data")
        if args.command == "train":
            from .training import LOCAL_BACKENDS, run_training

            if args.backend not in LOCAL_BACKENDS:
                if args.local_bf16_optimizer:
                    raise ValueError(
                        "--local-bf16-optimizer requires a local ZeRO backend"
                    )
                if args.local_bf16_master:
                    raise ValueError(
                        "--local-bf16-master requires a local ZeRO backend"
                    )
                if args.local_reduce_bucket_elements is not None:
                    raise ValueError(
                        "--local-reduce-bucket-elements requires a local ZeRO backend"
                    )
            if (
                args.peak_tflops is not None and args.peak_tflops <= 0
            ) or args.learning_rate <= 0:
                raise ValueError("Peak FLOP/s and learning rate must be positive")
            if args.backend == "cpu" and args.loss == "fused":
                raise ValueError("Fused loss requires a CUDA training backend")
            if args.backend == "cpu" and args.xielu != "reference":
                raise ValueError(
                    "CPU checks require --attention eager and reference xIELU"
                )
            run_training(args, config, digest)
        elif args.command == "qualify":
            from .models import checkpoint_fingerprint
            from .qualification import qualify
            from .tokenization import load_recipe_tokenizer
            from .training import read_training_data, training_attention

            backend = "cpu" if args.device.split(":")[0] == "cpu" else "cuda-local"
            args.attention = training_attention(backend, args.attention)

            report = dataset_sha256 = None
            if not args.synthetic_parity:
                _, hashes = load_recipe_tokenizer(config, args.tokenizer_cache)
                report, dataset_sha256 = read_training_data(
                    args.data, config, digest, args.recipe, hashes
                )
            fingerprint = checkpoint_fingerprint(
                args.text_checkpoint,
                config,
                official=not args.synthetic_parity,
                include_tokenizer=not args.synthetic_parity,
            )
            write_json(args.report, qualify(args, report, fingerprint, dataset_sha256))
        else:
            print(export_command(args, config, digest))
    except subprocess.CalledProcessError as error:
        detail = error.stderr or f"Child process exited with status {error.returncode}"
        root.exit(1, f"{args.command} failed: {detail}\n")
    except (ValueError, RuntimeError, KeyError, OSError, AssertionError) as error:
        root.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
