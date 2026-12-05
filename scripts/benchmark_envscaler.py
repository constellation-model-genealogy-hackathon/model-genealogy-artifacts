"""Measure consecutive EnvScaler updates on disposable ZeRO-3 trainer weights."""

import argparse
import json
import math
import os
import traceback
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import yaml

# Fixed production planning inputs. Llama's eight-H200 time ratio assumes
# ideal scaling from four GPUs. Use measured node-hours for actual cost.
COHORT = {
    # Nominal billions of parameters, H200s, RL continuations, USD/node-hour.
    "apertus-8b": (8, 4, 3, 22.130372807),
    "gemma-12b": (12, 4, 8, 22.130372807),
    "gemma-31b": (31, 4, 3, 22.130372807),
    "gpt-oss-20b": (20, 4, 1, 22.130372807),
    "llama-70b": (70, 8, 1, 40.87),
    "gpt-oss-120b": (120, 8, 1, 40.87),
}


def cohort_targets(budget=4000.0, steps=64, *, exclude_120b=False):
    # The original 64-update cost envelope defines the fixed performance targets.
    # verify() uses the bound production dose for time and cost projections.
    cohort = {
        k: v for k, v in COHORT.items() if not (exclude_120b and k == "gpt-oss-120b")
    }
    ratios = {
        model: size / 8 * 4 / gpus for model, (size, gpus, _, _) in cohort.items()
    }
    hourly = sum(
        ratios[model] * runs * rate for model, (_, _, runs, rate) in cohort.items()
    )
    base_seconds = 3600 * budget / (steps * hourly)
    return {model: base_seconds * ratio for model, ratio in ratios.items()}


def checkpoint_student(path):
    config = json.loads((Path(path) / "config.json").read_text())
    text = config.get("text_config", config)
    shape = (text["model_type"], text["hidden_size"], text["num_hidden_layers"])
    students = {
        ("apertus1p5_text", 4096, 32): "apertus-8b",
        ("gemma4_unified_text", 3840, 48): "gemma-12b",
        ("gemma4_text", 5376, 60): "gemma-31b",
        ("gpt_oss", 2880, 24): "gpt-oss-20b",
        ("gpt_oss", 2880, 36): "gpt-oss-120b",
        ("llama", 8192, 80): "llama-70b",
    }
    if shape not in students:
        raise ValueError(f"No cohort target for the checkpoint geometry {shape}")
    return students[shape]


def parameter_counts(model):
    """Count the full text policy and the routed subset in the useful-FLOP estimate."""
    counts = {
        name: getattr(p, "ds_numel", p.numel()) for name, p in model.named_parameters()
    }
    total = sum(counts.values())
    if model.config.model_type != "gpt_oss":
        return total, total
    experts = model.config.num_local_experts
    active = model.config.num_experts_per_tok
    routed = sum(value for name, value in counts.items() if ".mlp.experts." in name)
    if not routed or routed % experts or not 0 < active <= experts:
        raise ValueError("Invalid GPT-OSS routing geometry for the FLOP estimate")
    return total, total - routed + routed // experts * active


def fixture(args):
    recipe = yaml.safe_load(args.template.read_text())
    (stage,) = recipe["stages"]
    source = recipe["datasets"]["rl"]
    if not 1 <= args.steps <= stage["steps"]:
        raise ValueError("Requested updates must fit the training recipe")
    if not 1 <= args.prompts <= stage["batch_size"]:
        raise ValueError("Prompt count must fit the training batch")
    if not 1 <= args.turns <= source["max_turns"]:
        raise ValueError("Turn cap must fit the training recipe")
    if not 1 <= args.tokens <= stage["max_new_tokens"]:
        raise ValueError("Generation cap must fit the training recipe")
    if args.checkpoint_at is not None and not 0 < args.checkpoint_at < args.steps:
        raise ValueError("Checkpoint must precede the final measured update")
    source.update(
        path=str(args.manifest.resolve()), url=args.worker, max_turns=args.turns
    )
    if args.worker_replica:
        source["replica_urls"] = args.worker_replica
    recipe["model"]["checkpoint"] = str(args.checkpoint.resolve())
    recipe["datasets"] = {"rl": source}
    recipe.pop("evaluations", None)
    stage.update(
        steps=args.steps,
        batch_size=args.prompts,
        rollout_backend=args.backend,
        rollout_decode=args.decode,
        logprob_backend=args.scoring,
        agent_micro_batch_size=args.score_batch,
        max_new_tokens=args.tokens,
        export_at=[args.checkpoint_at] if args.checkpoint_at is not None else [],
        checkpoint_every=1,
    )
    if getattr(args, "vllm_url", None):
        stage["rollout_vllm_url"] = args.vllm_url
    if getattr(args, "pipeline_weight_sync", False):
        stage["rollout_pipeline_weight_sync"] = True
    if getattr(args, "dynamic_groups", False):
        stage["rollout_dynamic_groups"] = True
    if getattr(args, "vllm_tp_size", None) is not None:
        stage["rollout_vllm_tensor_parallel_size"] = args.vllm_tp_size
    if getattr(args, "native_tp_size", None) is not None:
        stage["rollout_tensor_parallel_size"] = args.native_tp_size
    if getattr(args, "native_ep_size", None) is not None:
        stage["rollout_expert_parallel_size"] = args.native_ep_size
    if getattr(args, "hierarchical_weights", False):
        stage["rollout_hierarchical_weights"] = True
    if args.group_shard is not None:
        stage["rollout_group_shard_size"] = args.group_shard
    if args.gemma_sliding is not None:
        stage["rollout_sliding_attention"] = args.gemma_sliding
    if args.rollout_batch is not None:
        if args.rollout_batch <= 0:
            raise ValueError("The per-replica rollout batch must be positive")
        stage["rollout_batch_size"] = stage["agent_rollout_batch_size"] = (
            args.rollout_batch
        )
    if args.session_batch is not None:
        stage["rollout_session_batch_size"] = args.session_batch
    if getattr(args, "score_weight_cache_bytes", None) is not None:
        stage["score_weight_cache_bytes"] = args.score_weight_cache_bytes
    if getattr(args, "score_best_fit", False):
        stage["score_best_fit"] = True
    if args.score_pack_tokens is not None:
        stage["score_pack_tokens"] = args.score_pack_tokens
    if getattr(args, "score_pack_actions", None) is not None:
        stage["score_pack_actions"] = args.score_pack_actions
    if getattr(args, "rl_gradient_reduction", None) is not None:
        stage["rl_gradient_reduction"] = args.rl_gradient_reduction
    if getattr(args, "rl_host_gradient_cache_bytes", None) is not None:
        stage["rl_host_gradient_cache_bytes"] = args.rl_host_gradient_cache_bytes
    if args.response_quantum is not None:
        stage["rollout_response_quantum"] = args.response_quantum
    if args.lookup_tokens is not None:
        stage["rollout_prompt_lookup_tokens"] = args.lookup_tokens
    if args.prefix_batches is not None:
        stage["rollout_prefix_batches"] = args.prefix_batches
    if getattr(args, "prefill_chunk_tokens", None) is not None:
        stage["rollout_prefill_chunk_tokens"] = args.prefill_chunk_tokens
    if args.bucket_prefill:
        stage["rollout_bucket_prefill"] = True
    if args.cpu_parameter_shards:
        stage["zero3_cpu_parameter_shards"] = True
    if args.fused_pointwise:
        stage["rollout_fused_pointwise"] = True
    if getattr(args, "slice_to_shortest", False):
        stage["rollout_slice_to_shortest"] = True
    if getattr(args, "fused_global_backward", False):
        stage["fused_global_backward"] = True
    if getattr(args, "overlap_zero3_comm", False):
        stage["zero3_overlap_comm"] = True
    if getattr(args, "compile_policy_loss", False):
        stage["compile_policy_loss"] = True
    if args.refill_sessions:
        stage["rollout_refill_sessions"] = True
    if args.lookup_backend is not None:
        stage["rollout_lookup_backend"] = args.lookup_backend
    if args.lookup_rows is not None:
        stage["rollout_lookup_rows"] = args.lookup_rows
    if args.action_format is not None:
        stage["rollout_action_format"] = args.action_format
    args.out.write_text(yaml.safe_dump(recipe, sort_keys=False))


def write_receipt(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


@contextmanager
def scoring_round_trace(engine, positions, rounds, emit, record_event):
    """Emit completed scoring intervals without synchronizing or retaining tensors."""
    boundary, backward = engine.set_gradient_accumulation_boundary, engine.backward
    pending = deque()
    started = None
    sequence = 0

    def collect():
        while pending and pending[0][2].query():
            index, begin, end = pending.popleft()
            slot = index % rounds
            emit(
                "scoring_round",
                pass_index=index // rounds,
                round_index=slot,
                transcript_positions=positions[slot] if slot < len(positions) else 0,
                compute_stream_seconds=begin.elapsed_time(end) / 1000,
            )

    def begin_round(*args, **kwargs):
        nonlocal started
        collect()
        started = record_event()
        return boundary(*args, **kwargs)

    def end_round(*args, **kwargs):
        nonlocal sequence, started
        value = backward(*args, **kwargs)
        pending.append((sequence, started, record_event()))
        sequence += 1
        started = None
        collect()
        return value

    with (
        patch.object(engine, "set_gradient_accumulation_boundary", begin_round),
        patch.object(engine, "backward", end_round),
    ):
        try:
            yield
        finally:
            # The trainer synchronizes before AdamW. On failure, report only
            # GPU events that completed before the exception or recall.
            collect()


def benchmark(args):
    from genealogy_artifacts import posttrain, posttrain_harmony, posttrain_rollouts
    from genealogy_artifacts import posttrain_zero3 as zero
    from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe

    recipe = read_posttrain_recipe(args.recipe)
    (stage,) = recipe.stages
    policy_checks = nullcontext()
    if getattr(args, "check_served_policy", False) or getattr(
        args, "observe_served_prefixes", None
    ):
        if stage.get("rollout_backend") != "vllm_envscaler":
            raise ValueError("--check-served-policy requires colocated vLLM rollouts")
        from scripts.qualify_gemma_served_policy import checked_weight_updates

        policy_checks = checked_weight_updates(
            args.observe_served_prefixes, check_synthetic=args.check_served_policy
        )
    cutoff = None
    if args.stop_on_gate_miss and int(os.environ["RANK"]) == 0:
        target = args.target_seconds
        if target is None:
            student = checkpoint_student(Path(recipe.model["checkpoint"]))
            target = cohort_targets(exclude_120b=args.exclude_120b)[student]
        if not math.isfinite(target) or target <= 0:
            raise ValueError("Expected a positive finite target in seconds")
        cutoff = 0.80 * target
    if (
        stage["kind"] != "rl"
        or stage["checkpoint_every"] != 1
        or recipe.evaluations
        or any(s["kind"] != "envscaler" for s in recipe.datasets.values())
    ):
        raise ValueError(
            "Use an EnvScaler-only stage with per-update receipts and no evaluations"
        )
    args.out.mkdir(exist_ok=True, parents=True)
    rank = int(os.environ["RANK"])
    trace = args.out / f"rank-{rank}.jsonl"
    if trace.exists():
        raise FileExistsError(trace)
    start = perf_counter()
    lock = Lock()
    calls = Counter()
    served = Counter()
    last_serving_receipt = start

    def emit(event, **values):
        with lock, trace.open("a") as stream:
            print(
                json.dumps(
                    {"event": event, "elapsed": perf_counter() - start, **values}
                ),
                file=stream,
            )

    request = posttrain_rollouts.request_worker
    sample = zero.sample
    update = zero.update
    checkpoint = zero.save_checkpoint
    weights = zero.rollout_weight_context
    previous_receipt = None
    marker = None
    if args.until_midpoint:
        events = stage.get("export_at", ())
        if len(events) != 1:
            raise ValueError(
                "--until-midpoint needs a fixture with one --checkpoint-at"
            )
        marker = f"intermediate-checkpoints/{stage['name']}/step-{events[0]:06d}"

    def midpoint_published():
        if marker is None or not (args.out / "trainer" / marker).is_dir():
            return False
        durable = json.loads((args.out / "trainer/resume-zero3.json").read_text())
        return marker in durable["report"].get("intermediate_exports", {})

    def instrumented_request(client, agent, method, **kwargs):
        result = request(client, agent, method, **kwargs)
        with lock:
            calls[method] += 1
            if method == "step":
                calls["worker_invalid_actions"] += int(
                    result.get("invalid_action", False)
                )
                if result.get("done"):
                    calls["terminal"] += 1
                    calls["positive_terminal"] += int(result.get("reward", 0) > 0)
                if kwargs["action"]["name"] == "reserve_bed":
                    calls["reservation_calls"] += 1
        return result

    def instrumented_sample(model, tokenizer, prompts, cap, temperature, **kwargs):
        if midpoint_published():
            raise Finished("qualification midpoint published")
        input_tokens = sum(map(len, prompts))
        sampler = getattr(kwargs.get("custom_generate"), "__self__", None)
        decode_metrics = getattr(sampler, "metrics", {})
        before = decode_metrics.copy()
        started = perf_counter()
        try:
            result = sample(model, tokenizer, prompts, cap, temperature, **kwargs)
        except Exception as error:
            emit(
                "generation_failed",
                error_type=type(error).__name__,
                episodes=len(prompts),
                input_tokens=input_tokens,
                cap=cap,
                frames=[
                    [Path(frame.filename).name, frame.lineno, frame.name]
                    for frame in traceback.extract_tb(error.__traceback__)[-16:]
                ],
            )
            raise
        with lock:
            native_steps = calls["step"]
            native_terminals = calls["terminal"]
        emit(
            "generation",
            decode_metrics={
                key: value - before.get(key, 0) for key, value in decode_metrics.items()
            },
            native_steps_so_far=native_steps,
            native_terminals_so_far=native_terminals,
            episodes=len(prompts),
            input_tokens=input_tokens,
            cap=cap,
            generated_tokens=sum(len(tokens) for tokens, _ in result),
            max_response=max(len(tokens) for tokens, _ in result),
            seconds=perf_counter() - started,
        )
        return result

    serving_trace = nullcontext()
    if stage["rollout_backend"] == "vllm_envscaler":
        from genealogy_artifacts import posttrain_vllm_rollout as paged

        complete = paged.complete
        paged_rollout = paged.paged_rollout

        def measured_paged_rollout(controller, batch, spec, seed):
            started = perf_counter()
            trajectories = paged_rollout(controller, batch, spec, seed)
            if controller.mesh.rank == 0:
                emit(
                    "paged_rollout_complete",
                    policy_seed=seed,
                    rollout_wall_seconds=perf_counter() - started,
                    replicas=controller.replica_metrics,
                    episode_shapes=[
                        (
                            *divmod(i, spec["samples_per_prompt"]),
                            len(row.tokens),
                            sum(row.mask),
                        )
                        for i, row in enumerate(trajectories)
                    ]
                    if getattr(args, "trace_scoring_rounds", False)
                    else None,
                )
            return trajectories

        def instrumented_completion(client, url, tokens, cap, stops, temperature, seed):
            nonlocal last_serving_receipt
            result = complete(client, url, tokens, cap, stops, temperature, seed)
            generated, _, fresh = result
            now = perf_counter()
            with lock:
                served["responses"] += 1
                served["generated_tokens"] += len(generated)
                served["prompt_tokens"] += len(tokens)
                if fresh is not None:
                    served["responses_with_cache_counts"] += 1
                    served["fresh_prompt_tokens"] += fresh
                write = served["responses"] == 1 or now - last_serving_receipt >= 5
                if write:
                    last_serving_receipt = now
                    snapshot = dict(
                        served,
                        native_steps=calls["step"],
                        closed_episodes=calls["close"],
                    )
            if write:
                emit("paged_generation", **snapshot)
            return result

        serving_trace = patch.multiple(
            paged,
            complete=instrumented_completion,
            paged_rollout=measured_paged_rollout,
        )

    class Finished(Exception):
        pass

    @contextmanager
    def measured_tensor_weights(engine, mesh, policy):
        import torch

        begin = torch.cuda.Event(enable_timing=True)
        ready = torch.cuda.Event(enable_timing=True)
        began = perf_counter()
        begin.record()
        with weights(engine, mesh, policy) as live:
            ready.record()
            emit("rollout_weights_ready", host_seconds=perf_counter() - began)
            yield live
        # Generation has finished, so reading the events leaves its hot path alone.
        ready.synchronize()
        emit("rollout_weight_timing", cuda_seconds=begin.elapsed_time(ready) / 1000)

    def measured_update(engine, mesh, tokenizer, stage, minibatches, info):
        positions = [sum(len(item.tokens) for item, _ in pack) for pack in minibatches]
        local_plan = {
            "transcript_positions_by_pack": positions,
            "dummy_rounds": info[4] - len(minibatches),
        }
        if getattr(args, "trace_scoring_rounds", False):
            local_plan["scored_episode_shapes_by_pack"] = [
                [(len(item.tokens), sum(item.mask)) for item, _ in pack]
                for pack in minibatches
            ]
        # Preserve a scalar handoff even when qualification is recalled in backward.
        emit(
            "scoring_start",
            sources=info[1],
            scoring_tokens=info[3],
            rollout_and_planning_seconds=perf_counter() - previous_receipt,
            worker=dict(calls),
            **({"paged_generation": dict(served)} if served else {}),
            **local_plan,
        )
        trace_rounds = nullcontext()
        if getattr(args, "trace_scoring_rounds", False):
            import torch

            def record_event():
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                return event

            trace_rounds = scoring_round_trace(
                engine, positions, info[4], emit, record_event
            )
        with trace_rounds:
            result = update(engine, mesh, tokenizer, stage, minibatches, info)
        scoring = mesh.gather(
            {**local_plan, "backward_seconds": result["backward_seconds"]}
        )
        if mesh.rank == 0:
            result["scoring_by_rank"] = scoring
        return result

    def measured_step(path, mesh, engine, state, entry=None, **kwargs):
        nonlocal previous_receipt
        if entry is None:
            emit("ready")
            previous_receipt = perf_counter()
            return
        if entry["step"] in stage.get("export_at", ()):
            checkpoint(path, mesh, engine, state, entry, **kwargs)
        current = perf_counter()
        entry["seconds_since_previous_receipt"] = current - previous_receipt
        previous_receipt = current
        emit("completed", step=entry["step"], worker=dict(calls))
        workers = mesh.gather(dict(calls))

        def record():
            parameters, active_parameters = parameter_counts(engine.module)
            row = {
                **entry,
                "worker_by_rank": workers,
                "model_type": engine.module.config.model_type,
                "text_parameters": parameters,
                "active_text_parameters": active_parameters,
                "gpu_count": mesh.world,
                "host_count": mesh.host_count,
                "gpus_per_host": mesh.local_world,
                "packed_scoring_attention": state["report"]["stages"][
                    stage["name"]
                ].get("packed_attention"),
            }
            write_receipt(args.out / f"step-{entry['step']:03d}.json", row)
            write_receipt(args.out / "measured-step.json", row)

            if cutoff is None:
                return False
            ok = valid_native_update(
                row,
                entry["step"],
                stage["batch_size"],
                stage["batch_size"] * stage["samples_per_prompt"],
            )
            if ok and row["seconds_since_previous_receipt"] <= cutoff:
                return False
            stop = {
                "step": entry["step"],
                "valid_update": ok,
                "cutoff_seconds": cutoff,
                "seconds": row["seconds_since_previous_receipt"],
            }
            write_receipt(args.out / "qualification-stopped.json", stop)
            return True

        stopped = mesh.root(record)
        calls.clear()
        served.clear()
        if stopped or entry["step"] == stage["steps"]:
            raise Finished

    from genealogy_artifacts import posttrain_graph_decode

    zero.sample = posttrain_graph_decode.sample = instrumented_sample
    posttrain_rollouts.request_worker = posttrain_harmony.request_worker = (
        instrumented_request
    )
    zero.save_checkpoint = measured_step
    zero.update = measured_update
    if stage.get("rollout_backend") == "tensor_parallel_envscaler":
        zero.rollout_weight_context = measured_tensor_weights
    preflight = zero.preflight
    if not stage.get("export_at"):
        # measured_step writes scalar receipts and stops before the final export.
        # A checkpoint timing fixture still needs the full production workspace.
        zero.preflight = partial(preflight, writes_checkpoints=False)
    try:
        with policy_checks, serving_trace:
            posttrain.run(
                recipe,
                args.out / "trainer",
                backend="zero3",
                device="cuda",
                resume=False,
                optimizer_placement=args.optimizer_placement,
                node_local_output=args.node_local_output,
            )
    except Finished:
        return
    except RuntimeError as error:
        # Each rank closes its live worker sessions before the coordinator
        # propagates this deliberate stop at the next generation boundary.
        if not midpoint_published() or not all(
            part.endswith("Finished: qualification midpoint published")
            for part in str(error).split("; ")
        ):
            raise
        emit("midpoint_published", path=marker)
        return
    finally:
        zero.preflight = preflight
        zero.rollout_weight_context = weights
        zero.update = update
    raise RuntimeError("The trainer exited before recording an update")


def valid_native_update(step, i, groups, expected_episodes):
    data = step["sources"]["rl"]
    workers = step["worker_by_rank"]
    norm = step["grad_norm"]
    return (
        step["step"] == i
        and step["policy_updates"] == 1
        and len(norm) == 1
        and math.isfinite(norm[0])
        and norm[0] > 0
        and data["episodes"] == expected_episodes
        and data["prompt_groups"] == groups
        and data["mixed_reward_groups"] > 0
        and sum(w.get("reset", 0) for w in workers) == expected_episodes
        and sum(w.get("close", 0) for w in workers) == expected_episodes
        and sum(w.get("step", 0) for w in workers) > 0
    )


def observed_steps(run, planned):
    published = {p.name for p in run.glob("step-*.json")}
    count = len(published)
    if not 1 <= count <= planned or published != {
        f"step-{i:03d}.json" for i in range(1, count + 1)
    }:
        raise ValueError(
            "Verification needs a contiguous sequence of completed updates"
        )
    stopped = run / "qualification-stopped.json"
    if stopped.exists() and json.loads(stopped.read_text())["step"] != count:
        raise ValueError("Invalid early-stop receipt")
    return count


def verify(args):
    if args.flop_parameters is not None and args.flop_parameters <= 0:
        raise ValueError("The FLOP parameter count must be positive")
    if args.hourly is not None and (not math.isfinite(args.hourly) or args.hourly < 0):
        raise ValueError("The hourly price must be finite and nonnegative")
    if args.bf16_tflops_per_gpu is not None and (
        not math.isfinite(args.bf16_tflops_per_gpu) or args.bf16_tflops_per_gpu <= 0
    ):
        raise ValueError("The BF16 hardware peak must be positive and finite")
    recipe = yaml.safe_load(args.run.with_suffix(".yaml").read_text())
    (stage,) = recipe["stages"]
    source = recipe["datasets"]["rl"]
    approved = yaml.safe_load(args.template.read_text())
    expected = approved["stages"][0]
    for key in ("seed", "version"):
        if recipe.get(key) != approved.get(key):
            raise ValueError(f"Gate recipe differs from training at {key}")
    execution = {
        "steps",
        "export_at",
        "checkpoint_every",
        "logprob_backend",
        "compile_policy_loss",
        "fused_global_backward",
        "rollout_backend",
        "rollout_decode",
        "rollout_sliding_attention",
        "rollout_group_shard_size",
        "rollout_session_batch_size",
        "score_pack_tokens",
        "score_pack_actions",
        "rl_gradient_reduction",
        "rl_host_gradient_cache_bytes",
        "score_best_fit",
        "score_weight_cache_bytes",
        "rollout_prompt_lookup_tokens",
        "rollout_lookup_backend",
        "rollout_lookup_rows",
        "rollout_prefix_batches",
        "rollout_bucket_prefill",
        "rollout_prefill_chunk_tokens",
        "zero3_cpu_parameter_shards",
        "zero3_overlap_comm",
        "rollout_fused_pointwise",
        "rollout_refill_sessions",
        "rollout_slice_to_shortest",
        "rollout_response_quantum",
        "rollout_action_format",
        "rollout_vllm_url",
        "rollout_vllm_tensor_parallel_size",
        "rollout_tensor_parallel_size",
        "rollout_expert_parallel_size",
        "rollout_pipeline_weight_sync",
        "rollout_dynamic_groups",
        "rollout_hierarchical_weights",
        "micro_batch_size",
        "agent_micro_batch_size",
        "rollout_batch_size",
        "agent_rollout_batch_size",
    }
    for key in (set(stage) | set(expected)) - execution:
        if stage.get(key) != expected.get(key):
            raise ValueError(f"Gate stage differs from training at {key}")
    original_source = approved["datasets"]["rl"]
    action_format = stage.get("rollout_action_format", "json")
    if action_format != (
        args.action_format or expected.get("rollout_action_format", "json")
    ):
        raise ValueError(
            "Qualification action format differs from the requested interface"
        )
    for key in (set(source) | set(original_source)) - {"url", "path", "replica_urls"}:
        if source.get(key) != original_source.get(key):
            raise ValueError(f"Gate source differs from the approved worker at {key}")
    student = args.student
    if args.target_seconds is None:
        model_path = Path(recipe["model"]["checkpoint"])
        if (model_path / "config.json").is_file():
            detected = checkpoint_student(model_path)
            if student is not None and student != detected:
                raise ValueError("Qualification student differs from the checkpoint")
            student = detected
        if student is None:
            raise ValueError(
                "Supply --student when verifying receipts without the checkpoint"
            )
        target = cohort_targets(exclude_120b=args.exclude_120b)[student]
    else:
        target = args.target_seconds
    if not math.isfinite(target) or target <= 0 or not 0 <= args.margin < 1:
        raise ValueError("The time target must be positive and the margin in [0, 1)")
    if stage["steps"] < 3:
        raise ValueError(
            "The repeatability gate needs at least three successive updates"
        )
    expected_episodes = stage["batch_size"] * stage["samples_per_prompt"]
    cutoff = target * (1 - args.margin)
    cost_limit = None
    if student is not None:
        reference = cohort_targets(exclude_120b=args.exclude_120b).get(student)
        if reference is not None:
            cost_limit = reference * (1 - args.margin) * COHORT[student][3] / 3600
    last = observed_steps(args.run, stage["steps"])
    rows = []
    previous_exchange = []
    for i in range(1, last + 1):
        step = json.loads((args.run / f"step-{i:03d}.json").read_text())
        data = step["sources"]["rl"]
        workers = step["worker_by_rank"]
        seconds = step.get(
            "seconds_since_previous_receipt", step["step_seconds_before_checkpoint"]
        )
        norm = step["grad_norm"]
        ok = valid_native_update(step, i, stage["batch_size"], expected_episodes)
        hierarchical = (
            stage.get("rl_gradient_reduction") == "hierarchical_bf16_exchange_fp32_sum"
        )
        if (
            hierarchical
            or stage.get("rl_gradient_reduction") == "bf16_exchange_fp32_sum"
        ):
            exchanges = [
                m.get("rl_gradient_exchange", {}) for m in step["memory_by_rank"]
            ]
            ok = (
                ok
                and len(exchanges) == len(workers)
                and all(
                    e.get("buckets", 0) > 0
                    and (
                        not hierarchical
                        or (
                            e.get("local_bf16_send_bytes", 0) > 0
                            and e.get("interhost_fp32_send_bytes", 0) > 0
                            and e["local_bf16_send_bytes"]
                            + e["interhost_fp32_send_bytes"]
                            == e["logical_remote_send_bytes"]
                        )
                    )
                    and (
                        (
                            0
                            < e.get("host_cache_selected_bytes", 0)
                            <= stage["rl_host_gradient_cache_bytes"]
                            and e.get("host_cache_deferred_visits", 0)
                            > previous.get("host_cache_deferred_visits", 0)
                            and e.get("host_cache_flushes", 0)
                            > previous.get("host_cache_flushes", 0)
                            and e.get("host_cache_pending_bytes") == 0
                        )
                        if stage.get("rl_host_gradient_cache_bytes")
                        else e.get("exchanges", 0) >= e["buckets"]
                    )
                    and e.get("unpadded_bf16_bytes", 0) > 0
                    for e, previous in zip(
                        exchanges,
                        previous_exchange or [{}] * len(exchanges),
                        strict=True,
                    )
                )
            )
            previous_exchange = exchanges
        scoring_tokens = step["update_tokens"]
        rank_metrics = step.get("rollout_by_rank", [])
        prefill = (
            sum(r["prefill_tokens_computed"] for r in rank_metrics)
            if rank_metrics
            and all("prefill_tokens_computed" in r for r in rank_metrics)
            else None
        )
        # Dense 2P inference / 6P scoring approximation. Sparse expert policies
        # require an explicit active-parameter convention for the same estimate.
        parameters = args.flop_parameters
        if parameters is None:
            parameters = step.get("active_text_parameters")
            if parameters is None and step.get("model_type") != "gpt_oss":
                parameters = step.get("text_parameters")
        peak = None
        if parameters and args.bf16_tflops_per_gpu:
            peak = len(workers) * args.bf16_tflops_per_gpu * 1e12
        generated = data["generated_tokens"]
        cost = None if args.hourly is None else seconds * args.hourly / 3600
        rows.append(
            dict(
                step=i,
                seconds=seconds,
                episodes_per_hour=3600 * expected_episodes / seconds,
                generated_tokens_per_second=step["generated_tokens_per_second"],
                action_tokens=generated,
                end_to_end_action_tokens_per_second=generated / seconds,
                new_prefill_tokens=prefill,
                scoring_tokens=scoring_tokens,
                scoring_seconds=step["backward_seconds"],
                rollout_seconds=step["generation_seconds"],
                optimizer_seconds=step["optimizer_seconds"],
                scoring_tokens_per_second=scoring_tokens / step["backward_seconds"]
                if step["backward_seconds"]
                else None,
                end_to_end_parameter_mfu=2
                * parameters
                * (prefill + generated + 3 * scoring_tokens)
                / (seconds * peak)
                if peak and prefill is not None
                else None,
                flop_parameters=parameters,
                rollout_parameter_mfu=2
                * parameters
                * (prefill + generated)
                / (step["generation_seconds"] * peak)
                if peak and prefill is not None and step["generation_seconds"]
                else None,
                scoring_parameter_mfu=6
                * parameters
                * scoring_tokens
                / (step["backward_seconds"] * peak)
                if peak and step["backward_seconds"]
                else None,
                mean_reward=data["reward_sum"] / expected_episodes,
                mixed_reward_groups=data["mixed_reward_groups"],
                grad_norm=norm,
                peak_allocated_gib=max(
                    m["peak_cuda_allocated_bytes"] for m in step["memory_by_rank"]
                )
                / 2**30,
                estimated_compute_usd=cost,
                within_cohort_cost_margin=cost <= cost_limit
                if cost is not None and cost_limit is not None
                else None,
                checkpoint_staging_seconds=step.get("checkpoint_seconds", 0),
                valid_update=ok,
                within_margin=seconds <= cutoff,
            )
        )
    passed = len(rows) == stage["steps"] and all(
        row["valid_update"] and row["within_margin"] for row in rows
    )
    measured_seconds = sum(row["seconds"] for row in rows)
    projected_hours = expected["steps"] * measured_seconds / (3600 * len(rows))
    result = {
        "passed": passed,
        "planned_updates": stage["steps"],
        "observed_updates": len(rows),
        "student": student,
        "action_format": action_format,
        "target_seconds": target,
        "margin": args.margin,
        "cutoff_seconds": cutoff,
        "cohort_cost_ceiling_usd_per_update": cost_limit,
        "cohort_cost_cutoff_seconds_at_actual_price": cost_limit * 3600 / args.hourly
        if cost_limit is not None and args.hourly
        else None,
        "passed_cohort_cost_margin": len(rows) == stage["steps"]
        and all(
            row["valid_update"] and row["within_cohort_cost_margin"] for row in rows
        )
        if cost_limit is not None and args.hourly is not None
        else None,
        "weighted_end_to_end_action_tokens_per_second": sum(
            row["action_tokens"] for row in rows
        )
        / measured_seconds,
        "projected_training_hours_per_continuation": projected_hours,
        "projected_compute_and_disk_usd_per_continuation": (
            args.hourly * projected_hours if args.hourly is not None else None
        ),
        "steps": rows,
    }
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(1)


def kernels(args):
    import statistics
    from types import SimpleNamespace

    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from genealogy_artifacts.posttrain_decode_kernel import quantize_kv, split_decode
    from genealogy_artifacts.posttrain_graph_decode import grouped_decode_attention

    torch.manual_seed(42)
    flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for heads, kv_heads, length, dim in [
        (32, 8, 4096, 128),
        (16, 8, 1024, 256),
        (32, 16, 1024, 256),
        (16, 1, 4096, 512),
        (32, 4, 4096, 512),
    ]:
        shape = (args.batch, kv_heads, length, dim)
        q = torch.randn(
            (args.batch, heads, 1, dim), device="cuda", dtype=torch.bfloat16
        )
        k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        mask = (
            torch.arange(length, device="cuda")[None, :]
            > torch.arange(args.batch, device="cuda")[:, None] * 60
        )[:, None, None, :]
        scale = dim**-0.5
        module = SimpleNamespace(num_key_value_groups=heads // kv_heads, is_causal=True)
        modes = {
            "native": lambda: sdpa_attention_forward(
                module, q, k, v, mask, scaling=scale
            )[0],
            "grouped": lambda: grouped_decode_attention(
                None, q, k, v, mask, scaling=scale
            )[0],
            "split": lambda: split_decode(q, k, v, mask, scale),
        }
        if args.compare_fp8:
            k8, ks = quantize_kv(k)
            v8, vs = quantize_kv(v)
            modes["fp8kv"] = lambda: split_decode(q, k8, v8, mask, scale, (ks, vs))
        reference = modes["native"]()
        for mode, call in modes.items():
            call()
            torch.cuda.synchronize()
            times = []
            for _ in range(7):
                flush.zero_()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                out = call()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            relative = (
                out.float() - reference.float()
            ).norm() / reference.float().norm()
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        batch=args.batch,
                        heads=heads,
                        kv_heads=kv_heads,
                        length=length,
                        head_dim=dim,
                        median_ms=statistics.median(times),
                        relative_l2=relative.item(),
                        gpu=torch.cuda.get_device_name(),
                        torch=torch.__version__,
                    )
                ),
                flush=True,
            )


def check_midpoint(args):
    import torch
    from deepspeed.utils import zero_to_fp32 as ds

    from genealogy_artifacts.posttrain_weights import TensorFiles, read_config
    from genealogy_artifacts.posttrain_zero3 import (
        export_fingerprint,
        verify_checkpoint_file,
    )

    state = json.loads((args.trainer / "resume-zero3.json").read_text())
    item = state["report"]["intermediate_exports"]
    folder = args.trainer / "zero-shards" / state["tag"]
    exports = [
        args.trainer / path
        for path in item
        if json.loads((args.trainer / path / "export-provenance.json").read_text())[
            "tag"
        ]
        == state["tag"]
    ]
    if len(exports) != 1:
        raise ValueError("Expected one portable export at the committed recovery step")
    portable = exports[0]
    if export_fingerprint(portable) != item[str(portable.relative_to(args.trainer))]:
        raise ValueError("Portable export fingerprint changed")
    for name, receipt in state["checkpoint_files"].items():
        verify_checkpoint_file(folder / name, receipt, verify_digest=True)
    # DeepSpeed's default Torch serializer writes legacy shards. Its published
    # zero_to_fp32 loader requests mmap even for legacy files. Read one optimizer
    # shard at a time and use its actual reconstruction routine for every tensor.
    flats = []
    for filename in ds.get_optim_files(folder):
        shard = torch.load(filename, map_location="cpu", weights_only=False)[
            "optimizer_state_dict"
        ]
        if (
            shard["zero_stage"] != 3
            or shard["partition_count"] != state["contract"]["world_size"]
        ):
            raise ValueError("Unexpected ZeRO partition geometry")
        flats.append(shard["fp32_flat_groups"])
        del shard
    if len(flats) != state["contract"]["world_size"]:
        raise ValueError("Incomplete optimizer partitions")
    models = ds.parse_model_states(ds.get_model_state_files(folder))
    recovered = ds._get_fp32_state_dict_from_zero3_checkpoint(
        len(flats), flats, models, False
    )
    files = TensorFiles(portable, read_config(portable))
    aliases = dict(models[0].shared_params)
    missing = set(recovered) - set(files.index)
    if any(aliases.get(name) not in files.index for name in missing):
        raise ValueError("Portable export is missing independent ZeRO weights")
    elements = 0
    for name in files.index:
        (actual,) = files.read(name)
        expected = recovered[name].contiguous()
        if actual.shape != expected.shape or not torch.equal(
            actual, expected.to(actual.dtype)
        ):
            raise ValueError(f"Portable weight differs from ZeRO master: {name}")
        elements += actual.numel()
    result = {
        "step": state["step"],
        "ranks": len(flats),
        "matched_tensors": len(files.index),
        "matched_elements": elements,
        "recovery_files": len(state["checkpoint_files"]),
        "recovery_bytes": sum(r["bytes"] for r in state["checkpoint_files"].values()),
        "portable_bytes": sum(
            p.stat().st_size for p in portable.rglob("*") if p.is_file()
        ),
        "portable_fingerprint": item[str(portable.relative_to(args.trainer))],
    }
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("checkpoint", type=Path)
    f.add_argument("manifest", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument(
        "--template", type=Path, default=Path("configs/distillation/rl/envscaler.yaml")
    )
    f.add_argument("--worker", default="http://127.0.0.1:18869")
    f.add_argument(
        "--worker-replica",
        action="append",
        help="Additional loopback endpoint serving the identical pinned worker",
    )
    f.add_argument(
        "--backend",
        choices=(
            "replicated_envscaler",
            "gathered_transformers",
            "expert_parallel_envscaler",
            "tensor_parallel_envscaler",
            "vllm_envscaler",
        ),
        default="replicated_envscaler",
    )
    f.add_argument("--pipeline-weight-sync", action="store_true")
    f.add_argument(
        "--dynamic-groups",
        action="store_true",
        help="Let idle paged replicas claim the next prompt or sibling shard",
    )
    f.add_argument(
        "--native-tp-size", type=int, help="GPUs per host-local native TP replica"
    )
    f.add_argument(
        "--native-ep-size", type=int, help="GPUs per host-local GPT-OSS expert replica"
    )
    f.add_argument(
        "--hierarchical-weights",
        action="store_true",
        help="Stage one copy of each TP weight shard per host before local replication",
    )
    f.add_argument(
        "--decode",
        choices=("transformers", "cuda_graph", "cuda_graph_pipelined", "vllm"),
        default="transformers",
    )
    f.add_argument(
        "--score-weight-cache-bytes", type=int, help="BF16 scoring weight cache per GPU"
    )

    f.add_argument(
        "--score-best-fit",
        action="store_true",
        help="Pack transcripts globally before distributing scoring rounds",
    )
    f.add_argument(
        "--vllm-tp-size",
        type=int,
        help="GPU ranks per colocated serving replica on each host",
    )
    f.add_argument("--vllm-url", help="Colocated vLLM loopback endpoint")
    f.add_argument("--scoring", choices=("selected", "packed"), default="selected")
    f.add_argument("--score-batch", type=int, default=1)
    f.add_argument(
        "--compile-policy-loss",
        action="store_true",
        help="Compile FP32 policy token normalization on BF16 Gemma, GPT-OSS or Llama",
    )
    f.add_argument(
        "--slice-to-shortest",
        action="store_true",
        help="Batch ready episodes at their shortest remaining response limit",
    )
    f.add_argument(
        "--refill-sessions",
        action="store_true",
        help="Replace completed native episodes within the session limit",
    )
    f.add_argument(
        "--fused-global-backward",
        action="store_true",
        help="Probe the fused BF16 Gemma global attention gradient for packed scoring",
    )
    f.add_argument(
        "--fused-pointwise",
        action="store_true",
        help="Fuse Gemma BF16 RMSNorm and GeGLU during rollout",
    )
    f.add_argument(
        "--overlap-zero3-comm",
        action="store_true",
        help="Overlap BF16 parameter prefetch and GRPO gradient reductions",
    )
    f.add_argument(
        "--cpu-parameter-shards",
        action="store_true",
        help="Keep the BF16 ZeRO parameter partitions on the host between gathers",
    )
    f.add_argument(
        "--action-format",
        choices=("json", "gemma_native_or_json", "gemma_native_dialogue"),
    )
    f.add_argument(
        "--prefix-batches", type=int, help="Reuse KV across this many interleaved waves"
    )
    f.add_argument(
        "--prefill-chunk-tokens",
        type=int,
        help="Maximum query positions per row in native graph prefill",
    )
    f.add_argument(
        "--bucket-prefill",
        action="store_true",
        help="Split uneven prompt suffix lengths before batched graph decode",
    )
    f.add_argument("--lookup-backend", choices=("transformers", "batched"))
    f.add_argument(
        "--response-quantum",
        type=int,
        help="Maximum tokens before sharing decode slots with other live episodes",
    )
    f.add_argument(
        "--lookup-tokens",
        type=int,
        help="Verify up to this many prompt tokens on a repetitive rollout tail",
    )
    f.add_argument(
        "--lookup-rows",
        type=int,
        help="Verify a compacted wave when all its remaining responses repeat a prefix",
    )
    f.add_argument(
        "--score-pack-tokens", type=int, help="Total transcript tokens per scoring pack"
    )
    f.add_argument(
        "--rl-gradient-reduction",
        choices=(
            "fp32_reduce_scatter",
            "bf16_exchange_fp32_sum",
            "hierarchical_bf16_exchange_fp32_sum",
        ),
        help="ZeRO gradient reduction for the qualification stage",
    )
    f.add_argument(
        "--rl-host-gradient-cache-bytes",
        type=int,
        help="FP32 host bytes per rank for deferred GRPO gradient exchange",
    )
    f.add_argument(
        "--score-pack-actions",
        type=int,
        help="Generated action positions per best-fit pack",
    )
    f.add_argument(
        "--session-batch",
        type=int,
        help="Open this many native sessions per replica and merge survivors each turn",
    )
    f.add_argument(
        "--group-shard",
        type=int,
        help="Assign this many samples from each prompt together across replicas",
    )
    f.add_argument(
        "--gemma-sliding",
        choices=("grouped", "split"),
        help="BF16 decoder kernel for Gemma sliding attention",
    )
    f.add_argument(
        "--rollout-batch",
        type=int,
        help="Number of simultaneous episodes per policy replica",
    )
    f.add_argument("--steps", type=int, default=1)
    f.add_argument(
        "--checkpoint-at",
        type=int,
        help="Write and publish a real mid-run recovery checkpoint and portable export",
    )
    f.add_argument("--prompts", type=int, default=32)
    f.add_argument("--turns", type=int, default=24)
    f.add_argument("--tokens", type=int, default=1024)
    run = sub.add_parser("step")
    run.add_argument("--node-local-output", action="store_true")
    run.add_argument(
        "--trace-scoring-rounds",
        action="store_true",
        help="Record completed GRPO forward/backward GPU intervals on each rank",
    )
    run.add_argument(
        "--observe-served-prefixes",
        type=Path,
        help="Compare live sampling distributions on native prefix IDs",
    )
    run.add_argument(
        "--check-served-policy",
        action="store_true",
        help="Check served logits against the live ZeRO policy after each transfer",
    )
    run.add_argument("recipe", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument(
        "--optimizer-placement", choices=("cpu", "cpu_shared_grad"), default="cpu"
    )
    run.add_argument(
        "--stop-on-gate-miss",
        action="store_true",
        help="Stop after the first full update that misses its model-specific gate",
    )
    run.add_argument(
        "--until-midpoint",
        action="store_true",
        help="Stop the next rollout once both midpoint artifacts are durable",
    )
    check = sub.add_parser("verify")
    check.add_argument(
        "--action-format",
        choices=("json", "gemma_native_or_json", "gemma_native_dialogue"),
    )
    check.add_argument(
        "--bf16-tflops-per-gpu",
        type=float,
        help="Dense BF16 hardware peak per GPU for the parameter MFU estimate",
    )
    check.add_argument(
        "--flop-parameters",
        type=int,
        help="Active parameter count for a sparse model or an older timing receipt",
    )
    check.add_argument("run", type=Path)
    check.add_argument(
        "--template", type=Path, default=Path("configs/distillation/rl/envscaler.yaml")
    )
    for command in (run, check):
        command.add_argument(
            "--exclude-120b",
            action="store_true",
            help="Reproduce the previous 16-continuation budget allocation",
        )
    check.add_argument("--student", choices=COHORT)
    for command in (run, check):
        command.add_argument(
            "--target-seconds",
            type=float,
            help="Per-update budget in seconds before the time margin",
        )
    check.add_argument("--margin", type=float, default=0.20)
    check.add_argument("--hourly", type=float)
    mid = sub.add_parser("check-midpoint")
    mid.add_argument("trainer", type=Path)
    micro = sub.add_parser("kernels")
    micro.add_argument("--batch", type=int, default=8)
    micro.add_argument("--compare-fp8", action="store_true")
    args = parser.parse_args()
    {
        "fixture": fixture,
        "step": benchmark,
        "verify": verify,
        "kernels": kernels,
        "check-midpoint": check_midpoint,
    }[args.command](args)


if __name__ == "__main__":
    main()
