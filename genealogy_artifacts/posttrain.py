"""Run, evaluate, and resume a staged local SFT/RL recipe."""

import argparse
import fcntl
import json
import random
import tempfile
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from .attention import fa4_runtime
from .lora import (
    adapter_parameters,
    attach_lora,
    base_identity,
    initial_adapter_factors,
    save_adapter,
)
from .posttrain_cache import (
    load_model_tokenizer,
    load_sources,
    open_cache,
    prepare_cache,
    tokenizer_identity,
    tokenizer_path,
)
from .posttrain_data import (
    check_source_count,
    source_identity,
    stage_batches,
    validate_source_counts,
)
from .posttrain_recipe import (
    SFT_KINDS,
    read_posttrain_recipe,
    source_schedule,
    stage_draws,
    validate_backend,
)
from .posttrain_rollouts import environment_contracts, rollout
from .posttrain_updates import (
    packed_sft_window,
    schedule_lr,
    sft_attention,
    sft_minibatches,
    sft_nll,
    slices,
    update_rl,
    update_sft,
)
from .recipe import checksum, new_directory, read_json, write_json


def load_base_policy(settings, device):
    path = settings["checkpoint"]
    tokenizer = load_model_tokenizer(settings)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    # Full stage exports save new weights under the standard filenames.
    if getattr(model.config, "transformers_weights", None) is not None:
        model.config.transformers_weights = None
    if settings["activation_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, tokenizer


def load_policy(settings, device):
    model, tokenizer = load_base_policy(settings, device)
    lora = settings.get("lora") if settings.get("method") != "full" else None
    if lora is not None:
        attach_lora(model, lora)
        if "rank" in lora:
            # Preserve the original initialization for direct callers of load_policy.
            for parameter in adapter_parameters(model).values():
                parameter.data = parameter.data.float()
    return model, tokenizer


def atomic_save(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as scratch:
        temporary = Path(scratch) / path.name
        torch.save(value, temporary)
        temporary.replace(path)


def save_state(path, contract, params, initial, stage, step, report, optimizer=None):
    atomic_save(
        path,
        {
            "contract": contract,
            "params": {name: param.detach().cpu() for name, param in params.items()},
            "lora_initial": {
                name: value.detach().cpu() for name, value in initial.items()
            },
            "stage": stage,
            "step": step,
            "report": report,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "python_rng": random.getstate(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None,
        },
    )


def restore_state(state, params):
    if params.keys() != state["params"].keys():
        raise ValueError("Resume trainable parameters differ from the model layout")
    with torch.no_grad():
        for name, value in state["params"].items():
            if value.shape != params[name].shape or value.dtype != params[name].dtype:
                raise ValueError(
                    f"Resume tensor differs from the model layout at {name}"
                )
            params[name].copy_(value)
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])


def evaluate(model, tokenizer, recipe, datasets, *, phase):
    python_rng = random.getstate()
    devices = [model.device] if model.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            return evaluate_cases(model, tokenizer, recipe, datasets, phase)
    finally:
        random.setstate(python_rng)


@torch.no_grad()
def evaluate_sft(model, tokenizer, tasks, spec):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=model.device)
    with sft_attention(model):
        batches = (
            sft_minibatches(
                tasks, spec["batch_size"], spec["context"], example=lambda x: x
            )
            if model.device.type == "cuda"
            else slices(tasks, spec["batch_size"])
        )
        for rows in batches:
            nll = sft_nll(model, tokenizer, rows)
            totals += torch.stack((nll.double().sum(), totals.new_tensor(nll.numel())))
    return sft_metrics(tasks, *totals.tolist())


def sft_metrics(tasks, nll, tokens):
    if not tokens or not torch.isfinite(torch.tensor(nll, dtype=torch.float64)):
        raise ValueError("Supervised evaluation has zero tokens or nonfinite NLL")
    return {
        "task_ids": [task.key for task in tasks],
        "count": len(tasks),
        "supervised_tokens": int(tokens),
        "mean_nll": nll / tokens,
    }


def evaluation_metrics(rows):
    case_ids, rewards, truncated, generated = zip(*rows, strict=True)
    return {
        "task_ids": list(case_ids),
        "scores": list(rewards),
        "count": len(rows),
        "mean_reward": sum(rewards) / len(rows),
        "successes": sum(reward == 1 for reward in rewards),
        "truncated": sum(truncated),
        "generated_tokens": sum(generated),
    }


def evaluate_cases(
    model,
    tokenizer,
    recipe,
    datasets,
    phase,
    *,
    rollout_fn=rollout,
    sft_fn=evaluate_sft,
):
    metrics = {}
    for name, spec in recipe.evaluations.items():
        count = min(spec["limit"], len(datasets[name]))
        tasks = [datasets[name][i] for i in range(count)]
        print(
            json.dumps(
                {
                    "event": "evaluation_started",
                    "phase": phase,
                    "dataset": name,
                    "count": count,
                }
            ),
            flush=True,
        )
        if recipe.datasets[name]["kind"] in SFT_KINDS:
            metrics[name] = sft_fn(model, tokenizer, tasks, spec)
            print(
                json.dumps(
                    {
                        "event": "evaluation_finished",
                        "phase": phase,
                        "dataset": name,
                        "mean_nll": metrics[name]["mean_nll"],
                        "supervised_tokens": metrics[name]["supervised_tokens"],
                    }
                ),
                flush=True,
            )
            continue
        trajectories = rollout_fn(
            model,
            tokenizer,
            tasks,
            {**spec, "rollout_batch_size": spec["batch_size"]},
            temperature=0,
            seed=recipe.seed,
        )
        metrics[name] = evaluation_metrics(
            [
                (task.key, item.reward, item.truncated, sum(item.mask))
                for task, item in zip(tasks, trajectories, strict=True)
            ]
        )
        print(
            json.dumps(
                {
                    "event": "evaluation_finished",
                    "phase": phase,
                    "dataset": name,
                    "count": count,
                    "successes": metrics[name]["successes"],
                    "mean_reward": metrics[name]["mean_reward"],
                    "truncated": metrics[name]["truncated"],
                }
            ),
            flush=True,
        )
    return metrics


def evaluation_changes(before, after):
    changes = {}
    for name, metrics in after.items():
        earlier = before[name]
        if metrics["task_ids"] != earlier["task_ids"]:
            raise ValueError(f"Evaluation cases changed for {name}")
        if "mean_nll" in metrics:
            changes[name] = {
                "mean_nll_delta": metrics["mean_nll"] - earlier["mean_nll"]
            }
            continue
        pairs = list(zip(earlier["scores"], metrics["scores"], strict=True))
        changes[name] = {
            "mean_reward_delta": metrics["mean_reward"] - earlier["mean_reward"],
            "improved": sum(right > left for left, right in pairs),
            "regressed": sum(right < left for left, right in pairs),
        }
    return changes


def aggregate(records):
    totals = {}
    for record in records:
        for dataset, metrics in record["sources"].items():
            destination = totals.setdefault(dataset, Counter())
            destination.update(metrics)
    return {name: dict(totals[name]) for name in totals}


def export_stage(path, model, tokenizer, recipe, contract, stage, stage_report):
    if path.exists():
        if read_json(path / "report.json") != stage_report:
            raise ValueError(f"Stage artifact does not match the checkpoint: {path}")
        return
    with new_directory(path) as staging:
        if recipe.model["lora"] is not None:
            save_adapter(
                model,
                staging,
                {
                    **recipe.model["lora"],
                    "base_checkpoint": recipe.model["checkpoint"],
                    "base": contract["base"],
                    "recipe": recipe.digest,
                    "stage": stage,
                },
            )
        else:
            model.save_pretrained(staging)
            tokenizer.save_pretrained(staging)
        write_json(staging / "report.json", stage_report)


def log_stage_quotas(stage, sources, schedule, start, *, resumed):
    counts = Counter(schedule)
    consumed = Counter(schedule[: stage_draws(stage, start)])
    quotas = {}
    for name in stage["mix"]:
        rows, draws = len(sources[name]), counts[name]
        full_epochs, partial_rows = divmod(draws, rows)
        remaining = draws - consumed[name]
        quota = {
            "rows": rows,
            "draws": draws,
            "full_epochs": full_epochs,
            "partial_rows": partial_rows,
            "epochs": draws / rows,
        }
        if resumed:
            quota["draws_remaining"] = remaining
        if stage["kind"] == "rl":
            quota["rollouts"] = draws * stage["samples_per_prompt"]
            if resumed:
                quota["rollouts_remaining"] = remaining * stage["samples_per_prompt"]
        quotas[name] = quota
    print(
        json.dumps(
            {
                "event": "stage_dataset_quotas",
                "stage": stage["name"],
                "draw_unit": "prompts" if stage["kind"] == "rl" else "examples",
                "datasets": quotas,
            }
        ),
        flush=True,
    )


def run_locked(recipe, path, *, resume, device, sft_cache=None):
    checkpoint = path / "resume.pt"
    if resume != checkpoint.is_file():
        raise ValueError(
            "Use --resume with an existing run checkpoint or choose a new output"
        )
    validate_source_counts(recipe.datasets)
    if device.type == "cuda" and (
        any(stage["kind"] == "sft" for stage in recipe.stages)
        or any(
            recipe.datasets[name]["kind"] in SFT_KINDS for name in recipe.evaluations
        )
    ):
        packed_sft_window(
            AutoConfig.from_pretrained(
                recipe.model["checkpoint"], local_files_only=True
            )
        )
        fa4_runtime(device)
    worker_contract = environment_contracts(recipe.datasets)
    installed = {}
    for package in (
        "torch",
        "transformers",
        "flash-attn-4",
        "liger-kernel",
        "reasoning-gym",
        "math-verify",
        "ifbench",
        "verifiable-instructions",
    ):
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    package_path = Path(__file__).parent
    contract = {
        "recipe": recipe.digest,
        "runtime": installed,
        "implementation": {
            file.name: checksum(file)
            for file in sorted(
                [
                    *package_path.glob("posttrain*.py"),
                    *(
                        package_path / name
                        for name in (
                            "lora.py",
                            "attention.py",
                            "packing.py",
                            "fused_loss.py",
                        )
                    ),
                ]
            )
        },
        "base": base_identity(recipe.model["checkpoint"]),
        "datasets": {
            name: source_identity(source) for name, source in recipe.datasets.items()
        },
        "environment_workers": worker_contract,
        "device": str(device),
    }
    tokenizer = load_model_tokenizer(recipe.model)
    cache, cached = (
        open_cache(recipe, sft_cache, tokenizer) if sft_cache else (None, None)
    )
    template_date = (
        cache["contract"]["template_date"]
        if cache
        else datetime.now(UTC).date().isoformat()
    )
    contract.update(
        tokenizer=tokenizer_identity(tokenizer_path(recipe), tokenizer),
        sft_cache=cache,
        template_date=template_date,
    )
    random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    load = load_base_policy if resume else load_policy
    if resume:
        # Recover the template date before rendering any uncached data.
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=False
        )
        if not cache:
            template_date = state["contract"].get("template_date", template_date)
            contract["template_date"] = template_date
    sources = load_sources(recipe, tokenizer, template_date, cached)
    model, tokenizer = load(recipe.model, device)
    if resume:
        if state["contract"] != contract:
            raise ValueError(
                "Resume checkpoint does not match the recipe, model, or datasets"
            )
        if recipe.model["lora"] is not None:
            attach_lora(model, recipe.model["lora"], initial=state["lora_initial"])
    for name, source in recipe.datasets.items():
        if "num_samples" in source:
            check_source_count(name, source, len(sources[name]))
    initial = initial_adapter_factors(model)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    live = list(params.values())
    resume_optimizer = None
    if resume:
        restore_state(state, params)
        report = state["report"]
        stage_cursor, step_cursor = state["stage"], state["step"]
        resume_optimizer = state["optimizer"]
        del state
    else:
        report = {
            "recipe_sha256": recipe.digest,
            "initial_evaluation": evaluate(
                model, tokenizer, recipe, sources, phase="initial"
            ),
            "stages": {},
        }
        stage_cursor, step_cursor = 0, 0
        save_state(checkpoint, contract, params, initial, 0, 0, report)
    for i, stage in enumerate(recipe.stages[stage_cursor:], start=stage_cursor):
        name = stage["name"]
        start = step_cursor if i == stage_cursor else 0
        stage_seed = recipe.seed + i
        schedule = source_schedule(stage["mix"], stage_draws(stage), stage_seed)
        log_stage_quotas(stage, sources, schedule, start, resumed=resume)
        stage_report = report["stages"].setdefault(
            name, {"kind": stage["kind"], "steps": []}
        )
        optimizer = torch.optim.AdamW(
            live, lr=stage["lr"], weight_decay=stage["weight_decay"]
        )
        if start:
            optimizer.load_state_dict(resume_optimizer)
            resume_optimizer = None
        for step, batch in enumerate(
            stage_batches(stage, sources, stage_seed, start, schedule=schedule), start
        ):
            if step in stage.get("export_at", ()):
                export_stage(
                    path / "intermediate-checkpoints" / name / f"step-{step:06d}",
                    model,
                    tokenizer,
                    recipe,
                    contract,
                    name,
                    stage_report,
                )
            lr = schedule_lr(stage, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if stage["kind"] == "sft":
                metrics = update_sft(model, tokenizer, stage, batch, optimizer, live)
            else:
                metrics = update_rl(
                    model,
                    tokenizer,
                    stage,
                    batch,
                    optimizer,
                    live,
                    seed=(stage_seed + 1) * 1_000_000
                    + step * stage["batch_size"] * stage["samples_per_prompt"],
                )
            entry = {"stage": name, "step": step + 1, "lr": lr, **metrics}
            stage_report["steps"].append(entry)
            print(json.dumps(entry), flush=True)
            step_number = step + 1
            evaluation_due = step_number in stage.get("evaluate_at", ())
            if evaluation_due:
                evaluations = stage_report.setdefault("intermediate_evaluations", {})
                evaluations[str(step_number)] = evaluate(
                    model,
                    tokenizer,
                    recipe,
                    sources,
                    phase=f"{name}/{step_number}",
                )
            if (
                evaluation_due
                or step_number in stage.get("export_at", ())
                or (
                    stage["checkpoint_every"]
                    and step_number % stage["checkpoint_every"] == 0
                )
            ):
                save_state(
                    checkpoint,
                    contract,
                    params,
                    initial,
                    i,
                    step_number,
                    report,
                    optimizer,
                )
        save_state(
            checkpoint, contract, params, initial, i, stage["steps"], report, optimizer
        )
        stage_report["totals"] = aggregate(stage_report["steps"])
        stage_report["evaluation"] = evaluate(
            model, tokenizer, recipe, sources, phase=name
        )
        previous_eval = (
            report["stages"][recipe.stages[i - 1]["name"]]["evaluation"]
            if i
            else report["initial_evaluation"]
        )
        stage_report["evaluation_vs_previous"] = evaluation_changes(
            previous_eval, stage_report["evaluation"]
        )
        export_stage(
            path / name, model, tokenizer, recipe, contract, name, stage_report
        )
        save_state(checkpoint, contract, params, initial, i + 1, 0, report)
        write_json(path / "report.json", report)
    write_json(path / "report.json", report)
    return report


def validate_deferred_evaluation(recipe, backend):
    if (
        backend != "zero3"
        or len(recipe.stages) != 1
        or recipe.stages[0].get("rollout_backend")
        not in {"replicated_envscaler", "tensor_parallel_envscaler"}
        or not recipe.evaluations
        or any(
            recipe.datasets[name]["kind"] != "envscaler" for name in recipe.evaluations
        )
    ):
        raise ValueError(
            "Deferred evaluation requires one native ZeRO-3 EnvScaler continuation"
        )


def validate_heldout_skip(recipe, backend, defer_initial_evaluation):
    if (
        backend != "zero3"
        or defer_initial_evaluation
        or len(recipe.stages) != 1
        or recipe.stages[0]["kind"] != "rl"
        or any(
            recipe.datasets[name]["kind"] != "envscaler" for name in recipe.evaluations
        )
    ):
        raise ValueError(
            "Skipping held-out evaluations requires one ZeRO-3 EnvScaler RL stage"
        )


def run(
    recipe,
    output,
    *,
    resume=False,
    device="cuda",
    backend="single",
    optimizer_placement="cpu",
    sft_cache=None,
    node_local_output=False,
    defer_initial_evaluation=False,
    skip_heldout_evaluations=False,
):
    if skip_heldout_evaluations:
        validate_heldout_skip(recipe, backend, defer_initial_evaluation)
    if defer_initial_evaluation:
        validate_deferred_evaluation(recipe, backend)
    if node_local_output and backend != "zero3":
        raise ValueError("Node-local shards require ZeRO-3")
    validate_backend(recipe, backend, optimizer_placement=optimizer_placement)
    if backend == "zero3":
        from .posttrain_zero3 import run_zero3

        return run_zero3(
            recipe,
            output,
            resume=resume,
            device=str(device),
            node_local_output=node_local_output,
            defer_initial_evaluation=defer_initial_evaluation,
            skip_heldout_evaluations=skip_heldout_evaluations,
            optimizer_placement=optimizer_placement,
            sft_cache=sft_cache,
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(
            recipe,
            output,
            resume=resume,
            device=torch.device(device),
            sft_cache=sft_cache,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--node-local-output",
        action="store_true",
        help="Write ZeRO shards on owning hosts and portable exports on rank zero",
    )
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument(
        "--skip-heldout-evaluations",
        action="store_true",
        help="Omit opening and final evaluations and record their disposition",
    )
    evaluation.add_argument(
        "--defer-initial-evaluation",
        action="store_true",
        help="Evaluate the immutable Apertus parent after the last optimizer update",
    )
    parser.add_argument("--backend", choices=("single", "zero3"), default="single")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--prepare-sft-cache", type=Path, metavar="DIR")
    parser.add_argument("--sft-cache", type=Path, metavar="DIR")
    parser.add_argument(
        "--optimizer-placement",
        choices=("cpu", "cpu_shared_grad", "hybrid"),
        default="cpu",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    recipe = read_posttrain_recipe(args.recipe)
    if args.skip_heldout_evaluations:
        validate_heldout_skip(recipe, args.backend, args.defer_initial_evaluation)
    if args.defer_initial_evaluation:
        validate_deferred_evaluation(recipe, args.backend)
    if args.prepare_sft_cache:
        if args.out or args.resume or args.sft_cache:
            parser.error("--prepare-sft-cache is a standalone offline mode")
        manifest = prepare_cache(recipe, args.prepare_sft_cache)
        print(json.dumps(manifest["datasets"], indent=2))
        if any(stats["over_context"] for stats in manifest["datasets"].values()):
            parser.exit(1, f"See {args.prepare_sft_cache / 'over-context.jsonl'}\n")
    elif args.validate:
        if args.sft_cache:
            open_cache(recipe, args.sft_cache, load_model_tokenizer(recipe.model))
        validate_backend(
            recipe, args.backend, optimizer_placement=args.optimizer_placement
        )
        validate_source_counts(recipe.datasets)
        print(recipe.digest)
    elif args.out:
        run(
            recipe,
            args.out,
            resume=args.resume,
            device=args.device,
            backend=args.backend,
            optimizer_placement=args.optimizer_placement,
            sft_cache=args.sft_cache,
            node_local_output=args.node_local_output,
            defer_initial_evaluation=args.defer_initial_evaluation,
            skip_heldout_evaluations=args.skip_heldout_evaluations,
        )
    else:
        parser.error("--out is required unless using --validate")


if __name__ == "__main__":
    main()
