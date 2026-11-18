"""Full-weight TRL loss and Accelerate training with explicit global token means."""

import math
import os
import random
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator, DeepSpeedPlugin, FullyShardedDataParallelPlugin
from accelerate.utils import broadcast_object_list, set_seed
from transformers import get_scheduler
from trl.trainer.sft_trainer import _patch_chunked_ce_lm_head

from .frozen import checked_dataset
from .models import load_text, save_delivery_weights
from .packing import collate, prepare_packs
from .recipe import checksum, new_directory, read_json, write_json
from .tokenization import load_recipe_tokenizer


def setup_accelerator(args):
    plugins = {}
    if args.backend == "zero3":
        plugins["deepspeed_plugin"] = DeepSpeedPlugin(
            hf_ds_config={
                "bf16": {"enabled": True},
                "train_micro_batch_size_per_gpu": args.micro_batch_packs,
                "gradient_accumulation_steps": args.accumulation,
                "gradient_clipping": 1.0,
                "zero_optimization": {
                    "stage": 3,
                    "stage3_gather_16bit_weights_on_model_save": True,
                    "overlap_comm": True,
                    "contiguous_gradients": True,
                    "reduce_scatter": True,
                },
            },
            zero3_init_flag=True,
        )
    elif args.backend == "fsdp2":
        plugins["fsdp_plugin"] = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            reshard_after_forward=True,
            auto_wrap_policy="transformer_based_wrap",
            transformer_cls_names_to_wrap=["Apertus1p5TextDecoderLayer"],
            state_dict_type="SHARDED_STATE_DICT",
            cpu_ram_efficient_loading=True,
        )
    accelerator = Accelerator(
        cpu=args.backend == "cpu",
        mixed_precision="no" if args.backend == "cpu" else "bf16",
        gradient_accumulation_steps=args.accumulation,
        step_scheduler_with_optimizer=False,
        **plugins,
    )
    if args.backend != "cpu" and accelerator.num_processes != 8:
        raise ValueError("A production comparison requires an eight-process launch")
    if args.backend != "cpu" and (
        not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("The production comparison requires H100 GPUs")
    return accelerator


def read_training_data(directory, config, digest, name, hashes):
    report = checked_dataset(directory)
    if (
        report["recipe_sha256"] != digest
        or report["recipe"] != name
        or report["split"] != config["recipes"][name]["split"]
        or report["tokenizer"] != hashes
    ):
        raise ValueError("Frozen dataset is incompatible with the recipe or tokenizer")
    return report


def configure_loss(model, loss, chunk_size):
    if loss == "chunked":
        _patch_chunked_ce_lm_head(model, chunk_size=chunk_size)
    model.config.use_cache = False


def assert_xielu(model, mode):
    active = [
        module for module in model.modules() if hasattr(module, "_xielu_cuda_obj")
    ]
    if not active:
        raise ValueError("Expected Apertus xIELU layers")
    if mode == "fused" and any(module._xielu_cuda_obj is None for module in active):
        raise ValueError("Fused xIELU requested but the CUDA extension did not load")
    if mode == "reference":
        for module in active:
            module._xielu_cuda_obj = None
    return active


def optimizer_step(
    accelerator,
    model,
    optimizer,
    scheduler,
    data,
    step,
    args,
    width,
    denominator,
):
    position = step * width
    rank = accelerator.process_index
    world = accelerator.num_processes
    running = torch.zeros((), device=accelerator.device)
    for i in range(args.accumulation):
        start = position + (i * world + rank) * args.micro_batch_packs
        batch = collate(
            data.microbatch(start, args.micro_batch_packs),
            accelerator.device,
            args.attention,
        )
        with accelerator.accumulate(model):
            loss = model(**batch, num_items_in_batch=denominator).loss
            running += loss.detach().float()
            # Accelerate/DeepSpeed divide by GAS, and distributed gradients average
            # over ranks. Cancel both to apply one global supervised-token mean.
            accelerator.backward(loss * (world * args.accumulation))
            if accelerator.sync_gradients:
                if args.backend != "zero3":
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
    return accelerator.reduce(running, reduction="sum").item()


@torch.inference_mode()
def evaluate(accelerator, model, data, args):
    model.eval()
    world = accelerator.num_processes
    width = world * args.micro_batch_packs
    loss = torch.zeros((), device=accelerator.device)
    count = 0
    for step in range(data.steps(width)):
        position = step * width
        stats = data.statistics(position, width)
        count += stats["supervised_tokens"]
        rank_position = position + accelerator.process_index * args.micro_batch_packs
        batch = collate(
            data.microbatch(rank_position, args.micro_batch_packs),
            accelerator.device,
            args.attention,
        )
        loss += model(**batch, num_items_in_batch=1).loss.detach().float()
    model.train()
    return accelerator.reduce(loss, reduction="sum").item() / count


def checkpoint(accelerator, directory, metadata):
    if directory.exists():
        raise FileExistsError(directory)
    attempt = [uuid.uuid4().hex if accelerator.is_main_process else None]
    broadcast_object_list(attempt)
    staging = directory.with_name(f".{directory.name}.pending-{attempt[0]}")
    if accelerator.is_main_process:
        staging.mkdir()
    accelerator.wait_for_everyone()
    accelerator.save_state(staging)
    # Fail explicitly if restoring a rank's RNG fails. Accelerate's generic
    # restore logs a warning and continues when its RNG load fails.
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if accelerator.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(accelerator.device)
    torch.save(rng, staging / f"rng-rank-{accelerator.process_index:02d}.pt")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(staging / "position.json", metadata)
        staging.rename(directory)
    accelerator.wait_for_everyone()


def restore_rng(accelerator, directory):
    path = Path(directory) / f"rng-rank-{accelerator.process_index:02d}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if accelerator.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], accelerator.device)


def model_work(model):
    def count(parameter):
        return getattr(parameter, "ds_numel", parameter.numel())

    linear = sum(
        count(parameter)
        for name, parameter in model.named_parameters()
        if len(getattr(parameter, "ds_shape", parameter.shape)) == 2
        and name not in {"model.embed_tokens.weight", "lm_head.weight"}
    )
    cfg = model.config
    return {
        "decoder_linear_parameters": linear,
        "lm_head_parameters": count(model.lm_head.weight),
        "attention_width_times_layers": cfg.num_attention_heads
        * (getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        * cfg.num_hidden_layers,
    }


def export_training_weights(accelerator, model, tokenizer, path):
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        with new_directory(path) as staging:
            dtype = (
                torch.bfloat16 if accelerator.device.type == "cuda" else torch.float32
            )
            save_delivery_weights(
                accelerator.unwrap_model(model), tokenizer, staging, state, dtype
            )
    accelerator.wait_for_everyone()


def run_training(args, config, digest):
    start_time = time.perf_counter()
    output = Path(args.out)
    settings = config["recipes"][args.recipe]
    if settings["split"] == "evaluation" or not settings["mix"]:
        raise ValueError("Choose a trained cohort recipe")
    accelerator = setup_accelerator(args)
    set_seed(args.seed)
    tokenizer, hashes = load_recipe_tokenizer(config, args.tokenizer_cache)
    report = read_training_data(args.data, config, digest, args.recipe, hashes)
    if args.backend != "cpu" and not args.eval_data:
        raise ValueError("A production run requires the frozen evaluation dataset")
    load_at = time.perf_counter()
    model = load_text(
        args.text_checkpoint,
        dtype="float32" if args.backend == "cpu" else "auto",
        attn_implementation=args.attention,
    )
    if args.backend != "cpu":
        if model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32:
            raise ValueError("A production comparison must use Apertus 1.5 8B")
    assert_xielu(model, args.xielu)
    configure_loss(model, args.loss, args.chunk_size)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    work = model_work(model)
    vocab = (model.config.vocab_size, model.lm_head.out_features)
    data = prepare_packs(args.data, report, settings["context"], args.seed, *vocab)
    eval_data = None
    if args.eval_data:
        eval_report = read_training_data(
            args.eval_data, config, digest, args.eval_recipe, hashes
        )
        if eval_report["split"] != "evaluation":
            raise ValueError("Evaluation must use the reserved family split")
        eval_data = prepare_packs(
            args.eval_data,
            eval_report,
            config["recipes"][args.eval_recipe]["context"],
            args.seed,
            *vocab,
        )
    world = accelerator.num_processes
    width = world * args.micro_batch_packs * args.accumulation
    data.packs *= args.epochs
    total_steps = data.steps(width)
    if args.steps is not None:
        if args.steps > total_steps:
            raise ValueError(
                f"Data supports {total_steps} optimizer steps, requested {args.steps}"
            )
        total_steps = args.steps
    contract = {
        "epochs": args.epochs,
        "recipe": args.recipe,
        "recipe_sha256": digest,
        "data_schedule": data.digest,
        "evaluation_schedule": eval_data.digest if eval_data else None,
        "initial_weights": args.initial_weights,
        "world_size": world,
        "micro_batch_packs": args.micro_batch_packs,
        "accumulation": args.accumulation,
        "seed": args.seed,
        "steps": total_steps,
        "attention": args.attention,
        "loss": args.loss,
        "chunk_size": args.chunk_size,
        "xielu": args.xielu,
        "gradient_checkpointing": args.gradient_checkpointing,
        "learning_rate": args.learning_rate,
        "checkpoint_every": args.checkpoint_every,
        "eval_every": args.eval_every,
        "context": settings["context"],
        "gpu": torch.cuda.get_device_name()
        if accelerator.device.type == "cuda"
        else None,
        "torch_version": str(torch.__version__),
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, fused=args.backend != "cpu"
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    scheduler = get_scheduler(
        "cosine_with_min_lr",
        optimizer,
        num_warmup_steps=int(total_steps * 0.03),
        num_training_steps=total_steps,
        scheduler_specific_kwargs={"min_lr_rate": 0.1},
    )
    accelerator.register_for_checkpointing(scheduler)
    if accelerator.is_main_process:
        if args.resume:
            output.mkdir(parents=True, exist_ok=True)
        else:
            output.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    start_step = 0
    history = []
    if args.resume:
        position = read_json(Path(args.resume) / "position.json")
        start_step = position["next_step"]
        if (
            position["contract"] != contract
            or position["backend"] != args.backend
            or not 0 <= start_step <= total_steps
            or position["next_pack"] != start_step * width
            or position["next_request_id"] != data.next_request(start_step * width)
        ):
            raise ValueError(
                "Checkpoint does not match the training position or contract"
            )
        accelerator.load_state(args.resume, load_kwargs={"weights_only": False})
        restore_rng(accelerator, args.resume)
        history = position["history"]
    stop = (
        min(total_steps, start_step + args.stop_after)
        if args.stop_after
        else total_steps
    )
    if accelerator.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    setup_end = time.perf_counter()
    training_seconds = evaluation_seconds = checkpoint_seconds = 0.0
    tokens = Counter()
    model.train()
    for step in range(start_step, stop):
        begin = time.perf_counter()
        stats = data.statistics(step * width, width)
        result = optimizer_step(
            accelerator,
            model,
            optimizer,
            scheduler,
            data,
            step,
            args,
            width,
            stats["supervised_tokens"],
        )
        if not math.isfinite(result):
            raise RuntimeError(f"Nonfinite loss at optimizer step {step + 1}")
        training_seconds += time.perf_counter() - begin
        tokens.update(stats)
        event = {"step": step + 1, "loss": result, **stats}
        history.append(event)
        if eval_data and ((step + 1) % args.eval_every == 0 or step + 1 == total_steps):
            begin = time.perf_counter()
            event["eval_loss"] = evaluate(accelerator, model, eval_data, args)
            evaluation_seconds += time.perf_counter() - begin
        if (step + 1) % args.checkpoint_every == 0 or step + 1 == stop:
            begin = time.perf_counter()
            checkpoint(
                accelerator,
                output / f"checkpoint-{step + 1:06d}",
                {
                    "contract": contract,
                    "backend": args.backend,
                    "history": history,
                    "next_step": step + 1,
                    "next_pack": (step + 1) * width,
                    "next_request_id": data.next_request((step + 1) * width),
                },
            )
            checkpoint_seconds += time.perf_counter() - begin
    if stop == total_steps:
        export_training_weights(accelerator, model, tokenizer, output / "weights")
    accelerator.wait_for_everyone()
    elapsed = time.perf_counter() - start_time
    peak_allocated = peak_reserved = 0
    if accelerator.device.type == "cuda":
        peaks = torch.tensor(
            [[torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]],
            device=accelerator.device,
        )
        peak_allocated, peak_reserved = (
            accelerator.gather(peaks).max(dim=0).values.tolist()
        )
    useful = (
        6 * work["decoder_linear_parameters"] * tokens["input_tokens"]
        + 6 * work["lm_head_parameters"] * tokens["supervised_tokens"]
        + 12 * work["attention_width_times_layers"] * tokens["causal_attention_pairs"]
    )
    peak = world * args.peak_tflops * 1e12
    result = {
        "contract": contract,
        "backend": args.backend,
        "start_step": start_step,
        "next_step": stop,
        "completed": stop == total_steps,
        "history": history,
        "dataset_sha256": checksum(Path(args.data) / "dataset.json"),
        "tokens_this_run": dict(tokens),
        "useful_training_flops": useful,
        "peak_bf16_tflops_per_device": args.peak_tflops,
        "useful_mfu_training": useful / (peak * training_seconds)
        if training_seconds
        else 0.0,
        "useful_mfu_end_to_end": useful / (peak * elapsed),
        "supervised_tokens_per_second_end_to_end": tokens["supervised_tokens"]
        / elapsed,
        "supervised_tokens_per_second_training": (
            tokens["supervised_tokens"] / training_seconds if training_seconds else 0
        ),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "wall_seconds": {
            "total": elapsed,
            "setup": setup_end - start_time,
            "data_validation_and_tokenizer": load_at - start_time,
            "training": training_seconds,
            "evaluation": evaluation_seconds,
            "checkpointing": checkpoint_seconds,
            "export_and_finalization": time.perf_counter()
            - setup_end
            - training_seconds
            - evaluation_seconds
            - checkpoint_seconds,
        },
    }
    if accelerator.is_main_process:
        pending = output / ".run.json.pending"
        write_json(pending, result)
        os.replace(pending, output / "run.json")
    accelerator.end_training()
