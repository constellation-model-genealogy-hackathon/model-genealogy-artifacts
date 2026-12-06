"""Pipeline SFT with the frozen sampler, per-stage schedules and portable exports."""

import fcntl
import gc
import json
import os
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from .llama_pipeline import DecoderPipeline
from .pipeline_parallel import edge_channels
from .posttrain import aggregate
from .posttrain_cache import load_model_tokenizer, load_sources, open_cache
from .posttrain_data import stage_batches
from .posttrain_mfu import dense_bf16_peak, sft_flops
from .posttrain_updates import schedule_lr
from .posttrain_zero3 import (
    Mesh,
    device_resources,
    export_fingerprint,
    run_contract,
    seed_rank,
)
from .recipe import checksum, identity, read_json, write_json


def run_pipeline(
    recipe,
    output,
    *,
    device,
    resume,
    sft_cache,
    optimizer_placement="cpu",
    backend="pipeline",
):
    if str(device) != "cuda" or "LOCAL_RANK" not in os.environ:
        raise ValueError("The pipeline requires torchrun with one CUDA device per rank")
    if os.environ["WORLD_SIZE"] != os.environ["LOCAL_WORLD_SIZE"]:
        raise ValueError("The SFT pipeline requires shared single-node scratch")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=timedelta(minutes=20)
    )
    mesh = Mesh()
    path = Path(output).resolve()
    with ExitStack() as stack:

        def lock():
            path.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context((path / ".lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        mesh.root(lock)
        result = train(
            recipe,
            path,
            mesh,
            resume,
            sft_cache,
            optimizer_placement=optimizer_placement,
            backend=backend,
        )
    # Orderly NCCL shutdown waits for peer work. On a rank-local exception
    # let torchrun see the failure and terminate peers blocked in a receive.
    dist.destroy_process_group()
    return result


def train(
    recipe,
    path,
    mesh,
    resume,
    sft_cache,
    *,
    optimizer_placement="cpu",
    backend="pipeline",
):
    pointer = path / f"resume-{backend}.json"
    contract = mesh.root(run_contract, recipe, mesh.world)
    contract.update(backend=backend, checkpoint_mode="stage_weights_only")
    if backend == "tensor":
        from .gemma_tensor.attention import kernel_sources
        from .gemma_tensor.stage import GemmaTensorStage

        stage_type = GemmaTensorStage
        contract["gemma_attention_kernel_sources"] = mesh.root(
            kernel_sources, torch.cuda.get_device_capability()[0]
        )
        for module_path in Path(__file__).with_name("gemma_tensor").glob("*.py"):
            contract["implementation"]["gemma_tensor/" + module_path.name] = checksum(
                module_path
            )
    else:
        stage_type = DecoderPipeline
    for module in (
        "llama_pipeline",
        "pipeline_parallel",
        "pipeline_adam",
        "pipeline_activations",
    ):
        file = Path(__file__).with_name(module + ".py")
        contract["implementation"][file.name] = checksum(file)
    if optimizer_placement != "cpu":
        contract["optimizer_placement"] = optimizer_placement
    if any(stage.get("native_sink_fa4") for stage in recipe.stages):
        for module in ("gpt_grouped_experts", "gpt_expert_activation"):
            file = Path(__file__).with_name(module + ".py")
            contract["implementation"][file.name] = checksum(file)
    for flag, module in (
        ("joined_qkv", "gpt_joined_attention"),
        ("quack_routed_experts", "gpt_quack_experts"),
    ):
        if any(stage.get(flag) for stage in recipe.stages):
            file = Path(__file__).with_name(module + ".py")
            contract["implementation"][file.name] = checksum(file)
    if any(stage.get("pipeline_fused_host_adam") for stage in recipe.stages):
        for name in (
            "pipeline_host_step.py",
            "fused_cpu_adam.py",
            "fused_cpu_adam.cpp",
        ):
            contract["implementation"][name] = checksum(Path(__file__).with_name(name))
    initial_date = datetime.now(UTC).date().isoformat()
    tokenizer = mesh.all(load_model_tokenizer, recipe.model)
    datasets = None

    def open_inputs():
        nonlocal datasets
        cached = None
        date = initial_date
        if sft_cache is not None:
            manifest, cached = open_cache(recipe, sft_cache, tokenizer)
            contract["sft_cache"] = identity(manifest)
            date = manifest["contract"]["template_date"]
        if resume:
            date = read_json(pointer)["template_date"]
        datasets = load_sources(recipe, tokenizer, date, cached)
        return date, contract

    def check_directory():
        if pointer.exists() != resume:
            raise ValueError("Use --resume for an existing pipeline run")
        if not resume and any(p.name != ".lock" for p in path.iterdir()):
            raise ValueError("A new pipeline run needs an empty output directory")

    mesh.root(check_directory)
    date, contract = mesh.root(open_inputs)
    state = (
        mesh.root(read_json, pointer)
        if resume
        else {
            "contract": contract,
            "template_date": date,
            "stage": 0,
            "exports": {},
            "report": {
                "recipe_sha256": recipe.digest,
                "stages": {},
                "intermediate_exports": {},
                "stage_active_seconds": {},
                "stage_end_to_end_mfu": {},
            },
        }
    )
    if state["contract"] != contract:
        raise ValueError("The pipeline checkpoint belongs to different training inputs")
    report = state["report"]
    expected = [stage["name"] for stage in recipe.stages[: state["stage"]]]
    if not 0 <= state["stage"] <= len(recipe.stages) or set(expected) != set(
        state["exports"]
    ):
        raise ValueError("Invalid committed pipeline stage position")
    if not resume:
        mesh.root(_publish, path, state)

    def verify(directory, fingerprint):
        if export_fingerprint(directory) != fingerprint:
            raise ValueError(f"Committed export changed: {directory}")

    if state["stage"]:
        prior = recipe.stages[state["stage"] - 1]["name"]
        mesh.root(verify, path / prior, state["exports"][prior])
    if state["stage"] == len(recipe.stages):
        return report
    channels = (
        None
        if backend == "tensor"
        else edge_channels(torch.device("cuda", torch.cuda.current_device()))
    )
    devices = mesh.broadcast(mesh.gather(device_resources()))
    peak = dense_bf16_peak(devices)
    resident = None
    for stage_index in range(state["stage"], len(recipe.stages)):
        stage = recipe.stages[stage_index]
        name = stage["name"]
        initializer = (
            recipe.model["checkpoint"]
            if not stage_index
            else path / recipe.stages[stage_index - 1]["name"]
        )

        # A crash can occur after the atomic export rename and before the state pointer.
        def recover_finished():
            endpoint = path / name
            if not endpoint.exists():
                return None
            fingerprint = verified_export(endpoint, recipe.digest, name, stage["steps"])
            completed = read_json(endpoint / "report.json")
            if len(completed["steps"]) != stage["steps"]:
                raise ValueError("Incomplete committed pipeline stage")
            for step in stage.get("export_at", ()):
                rel = f"intermediate-checkpoints/{name}/step-{step:06d}"
                milestone = verified_export(path / rel, recipe.digest, name, step)
                if report["intermediate_exports"].get(rel) != milestone:
                    raise ValueError(
                        "Committed endpoint has an unrecorded intermediate"
                    )
            return fingerprint, completed

        recovered = mesh.root(recover_finished) if resume else None
        if recovered is not None:
            resident = None
            state["exports"][name], report["stages"][name] = recovered
            state["stage"] = stage_index + 1
            mesh.root(_publish, path, state)
            continue
        seed_rank(recipe.seed + stage_index * mesh.world + mesh.rank)
        start = perf_counter()
        runtime = {**stage, "optimizer_placement": optimizer_placement}
        if resident is None:
            model = mesh.all(stage_type, initializer, mesh, channels, runtime)
        else:
            model, resident = resident, None
            mesh.all(model.start_next_stage, runtime)
        initialization_seconds = perf_counter() - start
        result = {
            "kind": "sft",
            "steps": [],
            "work_model": model.work,
            "topology": devices,
            "packed_attention": "native FA4 with learned sinks"
            if stage.get("native_sink_fa4")
            else "native variable-length FA4",
            "optimizer_placement": optimizer_placement,
            "initialization_seconds": initialization_seconds,
        }
        if backend == "tensor":
            result.update(
                packed_attention=model.runtime, tensor_parallel=stage["tensor_parallel"]
            )
        else:
            result["pipeline_stage_ends"] = stage["pipeline_stage_ends"]
        report["stages"][name] = result
        batches = (
            stage_batches(stage, datasets, recipe.seed + stage_index)
            if mesh.rank == 0
            else None
        )
        for index in range(stage["steps"]):
            dist.barrier()
            torch.cuda.synchronize()
            begin = perf_counter()
            batch = mesh.root(lambda: next(batches))
            lr = schedule_lr(stage, index)
            if backend == "tensor":
                torch.cuda.reset_peak_memory_stats()
            stats = model.update(batch, tokenizer.pad_token_id or 0, lr)
            torch.cuda.synchronize()
            wall = torch.tensor(
                perf_counter() - begin, device=model.device, dtype=torch.float64
            )
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)
            seconds = wall.item()
            flops = sft_flops(
                model.work,
                stats["input_tokens"],
                stats["target_tokens"],
                stats["packing"],
            )
            record = {
                "step": index + 1,
                "lr": lr,
                "step_seconds_before_checkpoint": seconds,
                "supervised_tokens_per_second": stats["target_tokens"] / seconds,
                "useful_flops": flops,
                **stats,
            }
            if backend == "tensor":
                record["input_tokens_per_second"] = stats["input_tokens"] / seconds
                record["peak_allocated_bytes"] = mesh.gather(
                    torch.cuda.max_memory_allocated()
                )
            if peak:
                fp8_flops = stats.get("fp8_flops", 0)
                if fp8_flops:
                    record["bf16_equivalent_mfu"] = flops / (seconds * peak)
                record["useful_mfu"] = (flops - fp8_flops / 2) / (seconds * peak)
            result["steps"].append(record)
            if mesh.rank == 0:
                print(json.dumps({"stage": name, **record}), flush=True)
            if index + 1 in stage.get("export_at", ()):
                rel = f"intermediate-checkpoints/{name}/step-{index + 1:06d}"
                fingerprint = _export(
                    path / rel, model, tokenizer, result, recipe.digest, name, index + 1
                )
                committed = report["intermediate_exports"].get(rel)
                if committed is not None and committed != fingerprint:
                    raise ValueError(
                        "Intermediate export differs from its saved fingerprint"
                    )
                report["intermediate_exports"][rel] = fingerprint
                mesh.root(_publish, path, state)
        result["totals"] = aggregate(result["steps"])
        export_start = perf_counter()
        state["exports"][name] = _export(
            path / name, model, tokenizer, result, recipe.digest, name, stage["steps"]
        )
        state["stage"] = stage_index + 1
        report.setdefault("stage_export_seconds", {})[name] = (
            perf_counter() - export_start
        )
        elapsed = perf_counter() - start
        report["stage_active_seconds"][name] = elapsed
        if peak:
            report["stage_end_to_end_mfu"][name] = sum(
                r["useful_flops"] - r.get("fp8_flops", 0) / 2 for r in result["steps"]
            ) / (peak * elapsed)
        mesh.root(_publish, path, state)
        if backend == "pipeline" and stage_index + 1 < len(recipe.stages):
            following = {
                **recipe.stages[stage_index + 1],
                "optimizer_placement": optimizer_placement,
            }
            if isinstance(model, DecoderPipeline) and model.can_continue(following):
                resident = model
        del model
        if resident is None:
            gc.collect()
            torch.cuda.empty_cache()
    return report


def _publish(path, state):
    from .posttrain_hybrid import sync_directory, sync_file

    for name, value in (
        ("report.json", state["report"]),
        (f"resume-{state['contract']['backend']}.json", state),
    ):
        temp = path / (name + ".next")
        write_json(temp, value)
        sync_file(temp)
        temp.replace(path / name)
    sync_directory(path)


def verified_export(path, digest, name, step):
    payload = read_json(path / "export-provenance.json")
    fingerprint = payload.pop("fingerprint")
    if (
        payload != {"recipe": digest, "stage": name, "step": step}
        or export_fingerprint(path) != fingerprint
    ):
        raise ValueError(f"Existing export differs from its pipeline receipt: {path}")
    return fingerprint


def _export(path, model, tokenizer, report, digest, name, step):
    if model.mesh.root(path.exists):
        return model.mesh.root(verified_export, path, digest, name, step)
    provenance = {"recipe": digest, "stage": name, "step": step}
    return model.export(path, tokenizer, report, provenance)
