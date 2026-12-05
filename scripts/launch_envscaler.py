"""Pin the optimized trainer once per fresh RL job, bind its recipe, and run it."""

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BRANCH = "refs/heads/codex/envscaler-rl-throughput"
PROFILE = Path("configs/distillation/rl/execution.yaml")
PRODUCTION = Path("configs/distillation/rl/envscaler.yaml")
CONTENTS = (
    "genealogy_artifacts",
    "scripts",
    str(PROFILE),
    str(PRODUCTION),
    "uv.lock",
    "pyproject.toml",
)
NATIVE = {
    "replicated_envscaler",
    "tensor_parallel_envscaler",
    "expert_parallel_envscaler",
}


def stage(output):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    # Fetch by the observed commit so concurrent fetches cannot change this job's pin.
    commit = git("ls-remote", "--exit-code", "origin", BRANCH).decode().split()[0]
    if subprocess.run(["git", "cat-file", "-e", commit], cwd=ROOT).returncode:
        git("fetch", "origin", commit)
    source = git("archive", commit, "--", *CONTENTS)
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        files = {
            entry.name: hashlib.sha256(archive.extractfile(entry).read()).hexdigest()
            for entry in archive
            if entry.isfile()
        }
    if (
        not {"scripts/launch_envscaler.py", str(PROFILE), str(PRODUCTION)}
        <= files.keys()
    ):
        raise ValueError("The published RL branch lacks the fresh-launch runtime")
    receipt = json.dumps({"commit": commit, "files": files}, sort_keys=True).encode()
    with tempfile.NamedTemporaryFile(dir=output.parent) as pending:
        with gzip.GzipFile(
            fileobj=pending, mode="wb", filename="", mtime=0
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                with tarfile.open(fileobj=io.BytesIO(source)) as archive:
                    for entry in archive:
                        bundle.addfile(
                            entry,
                            archive.extractfile(entry) if entry.isfile() else None,
                        )
                info = tarfile.TarInfo("rl-release.json")
                info.size = len(receipt)
                bundle.addfile(info, io.BytesIO(receipt))
        pending.flush()
        os.link(pending.name, output)
    print(
        json.dumps(
            {
                "commit": commit,
                "release": hashlib.sha256(receipt).hexdigest(),
                "archive": str(output),
            },
            indent=2,
        )
    )


def verify_release(pin):
    receipt = (ROOT / "rl-release.json").read_bytes()
    if hashlib.sha256(receipt).hexdigest() != pin:
        raise ValueError("RL release differs from the job's pinned digest")
    manifest = json.loads(receipt)
    for name, expected in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"RL runtime file differs from its pin: {name}")
    return manifest["commit"]


def future_student(checkpoint, requested, *, allow_pending):
    from scripts.benchmark_envscaler import checkpoint_student

    if allow_pending and not (Path(checkpoint) / "config.json").is_file() and requested:
        student = requested
    else:
        student = checkpoint_student(checkpoint)
        if requested and requested != student:
            raise ValueError(f"Expected {requested}, found {student} at {checkpoint}")
    if student == "llama-70b":
        raise ValueError("Llama RL was removed from the production campaign")
    return student


def schedule():
    import yaml

    stage = yaml.safe_load((ROOT / PRODUCTION).read_text())["stages"][0]
    return {key: stage[key] for key in ("steps", "checkpoint_every", "export_at")}


def checked_stage(recipe, student):
    if len(recipe.stages) != 1 or recipe.stages[0]["kind"] != "rl":
        raise ValueError("Expected a single EnvScaler continuation stage")
    stage = recipe.stages[0]
    required = schedule()
    if student == "gpt-oss-20b" and stage.get("checkpoint_every") == 1:
        required["checkpoint_every"] = 1
    if any(stage.get(k) != v for k, v in required.items()):
        raise ValueError(
            "Fresh production runs require 16 updates and exports at 8 and 16"
        )
    if len(recipe.evaluations) != 1 or any(
        spec["limit"] != 299 or recipe.datasets[name].get("partition") != "evaluation"
        for name, spec in recipe.evaluations.items()
    ):
        raise ValueError("Fresh production runs require the 299 held-out cases")
    if any(recipe.datasets[name]["kind"] != "envscaler" for name in stage["mix"]):
        raise ValueError("Expected the bound EnvScaler training partition")
    backend = stage.get("rollout_backend")
    if backend in NATIVE:
        fast_decode = stage.get("rollout_decode") in {
            "cuda_graph",
            "cuda_graph_pipelined",
        }
    else:
        fast_decode = (
            backend == "vllm_envscaler" and stage.get("rollout_decode") == "vllm"
        )
    if not fast_decode or stage.get("logprob_backend") != "packed":
        raise ValueError(
            f"{student} needs optimized rollout and packed scoring; use bind"
        )
    return stage


def bind(args):
    import yaml

    from genealogy_artifacts.posttrain_recipe import (
        UniqueYaml,
        read_posttrain_recipe,
        validate_backend,
    )

    recipe = read_posttrain_recipe(args.recipe)
    student = future_student(
        recipe.model["checkpoint"], args.student, allow_pending=True
    )
    if len(recipe.stages) != 1 or recipe.stages[0]["kind"] != "rl":
        raise ValueError("Expected a single RL stage")
    if args.output.parent.resolve() != args.recipe.parent.resolve():
        raise ValueError(
            "Place the new recipe beside its input to preserve relative paths"
        )
    raw = yaml.load(args.recipe.read_text(), Loader=UniqueYaml)
    stage_spec = raw["stages"][0]
    stage_spec.update(schedule())
    if args.native_every_step:
        if student != "gpt-oss-20b":
            raise ValueError("Per-update native production saves apply to GPT-OSS 20B")
        stage_spec["checkpoint_every"] = 1
    backend = stage_spec.get("rollout_backend", "transformers")
    profile = yaml.safe_load((ROOT / PROFILE).read_text())[student]
    if backend not in NATIVE | {"vllm_envscaler"}:
        stage_spec.update(profile)
    else:
        stage_spec["logprob_backend"] = "packed"
        if (
            backend in NATIVE
            and stage_spec.get("rollout_decode", "transformers") == "transformers"
        ):
            stage_spec["rollout_decode"] = profile["rollout_decode"]
    if args.apertus_closed_thought:
        if student != "apertus-8b":
            raise ValueError("Closed-thought JSON applies only to Apertus")
        stage_spec["rollout_action_format"] = "apertus_closed_thought_json"
    if args.h100 and student == "apertus-8b":
        stage_spec["agent_rollout_batch_size"] = min(
            recipe.stages[0]["agent_rollout_batch_size"], 4
        )
        if "rollout_session_batch_size" in stage_spec:
            stage_spec["rollout_session_batch_size"] = min(
                stage_spec["rollout_session_batch_size"], 4
            )
    if (
        args.h100
        and student == "gpt-oss-20b"
        and stage_spec["rollout_backend"] == "replicated_envscaler"
    ):
        stage_spec["agent_rollout_batch_size"] = min(
            stage_spec["agent_rollout_batch_size"], 4
        )
        stage_spec["rollout_session_batch_size"] = stage_spec[
            "agent_rollout_batch_size"
        ]
        stage_spec["rollout_prefill_chunk_tokens"] = 128
        if "score_weight_cache_bytes" in stage_spec:
            stage_spec["score_weight_cache_bytes"] = min(
                stage_spec["score_weight_cache_bytes"], 1 << 30
            )
    if args.h100 and "score_weight_cache_bytes" in stage_spec:
        stage_spec["score_weight_cache_bytes"] = min(
            stage_spec["score_weight_cache_bytes"], 8 << 30
        )
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, suffix=".yaml"
    ) as draft:
        yaml.safe_dump(raw, draft, sort_keys=False)
        draft.flush()
        bound = read_posttrain_recipe(draft.name)
        validate_backend(bound, "zero3", optimizer_placement=args.optimizer_placement)
        settings = checked_stage(bound, student)
        os.link(draft.name, args.output)
    print(
        json.dumps(
            {
                "student": student,
                "recipe": bound.digest,
                "backend": settings["rollout_backend"],
                "decode": settings["rollout_decode"],
                "scoring": settings["logprob_backend"],
            }
        )
    )


def run(args):
    commit = verify_release(args.release)
    from genealogy_artifacts import posttrain

    recipe = posttrain.read_posttrain_recipe(args.recipe)
    student = future_student(
        recipe.model["checkpoint"], args.student, allow_pending=args.validate
    )
    settings = checked_stage(recipe, student)
    if args.out and student == "apertus-8b":
        import torch

        device = torch.cuda.get_device_properties(int(os.environ["LOCAL_RANK"]))
        live_width = settings.get(
            "rollout_session_batch_size", settings["agent_rollout_batch_size"]
        )
        if "H100" in device.name and device.total_memory <= 82 << 30 and live_width > 4:
            raise ValueError("Bind the four-wide 80 GiB Apertus recipe with --h100")
    os.environ["GENEALOGY_RL_RELEASE"] = args.release
    if int(os.getenv("LOCAL_RANK", "0")) == 0:
        print(
            json.dumps(
                {
                    "event": "envscaler_launch",
                    "commit": commit,
                    "release": args.release,
                    "rank": int(os.getenv("RANK", "0")),
                    "student": student,
                    "recipe": recipe.digest,
                    "execution": {
                        k: v
                        for k, v in settings.items()
                        if k.startswith(
                            (
                                "rollout_",
                                "score_",
                                "rl_gradient_",
                                "agent_",
                                "logprob_",
                                "compile_policy_",
                            )
                        )
                    },
                }
            ),
            flush=True,
        )
    sys.argv = [
        "posttrain",
        str(args.recipe),
        "--backend",
        "zero3",
        "--optimizer-placement",
        args.optimizer_placement,
    ]
    if args.validate:
        sys.argv.append("--validate")
    else:
        sys.argv.extend(["--out", str(args.out)])
    if args.node_local_output:
        sys.argv.append("--node-local-output")
    if args.resume:
        sys.argv.append("--resume")
    if args.defer_initial_evaluation and student not in {
        "apertus-8b",
        "gpt-oss-20b",
        "gemma-31b",
    }:
        raise ValueError(
            "Deferred production evaluation supports Apertus, GPT-OSS 20B and Gemma 31B"
        )
    if args.skip_heldout_evaluations:
        sys.argv.append("--skip-heldout-evaluations")
    elif (
        student == "apertus-8b" or args.defer_initial_evaluation
    ) and recipe.evaluations:
        sys.argv.append("--defer-initial-evaluation")
    posttrain.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    release = sub.add_parser(
        "stage", help="Package the remote optimized branch for one new job"
    )
    release.add_argument("output", type=Path)
    binder = sub.add_parser(
        "bind", help="Write a new sibling recipe using family execution settings"
    )
    binder.add_argument("recipe", type=Path)
    binder.add_argument("output", type=Path)
    binder.add_argument(
        "--h100", action="store_true", help="Use the 80 GiB execution limits"
    )
    binder.add_argument(
        "--native-every-step",
        action="store_true",
        help="Save GPT-OSS 20B's native optimizer state after every update",
    )
    binder.add_argument(
        "--apertus-closed-thought",
        action="store_true",
        help="Use approved closed-thought JSON in training and both evaluations",
    )
    launch = sub.add_parser(
        "run", help="Verify the release and enter the ordinary ZeRO-3 trainer"
    )
    launch.add_argument("recipe", type=Path)
    launch.add_argument(
        "--release",
        required=True,
        help="One receipt digest distributed by the controller",
    )
    mode = launch.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--validate", action="store_true")
    launch.add_argument("--node-local-output", action="store_true")
    launch.add_argument("--resume", action="store_true")
    evaluation = launch.add_mutually_exclusive_group()
    evaluation.add_argument(
        "--skip-heldout-evaluations",
        action="store_true",
        help="Omit opening and final held-out runs on this continuation",
    )
    evaluation.add_argument(
        "--defer-initial-evaluation",
        action="store_true",
        help="Evaluate the authenticated frozen SFT parent after GRPO",
    )
    for command in (binder, launch):
        command.add_argument(
            "--student",
            choices=(
                "apertus-8b",
                "gemma-12b",
                "gemma-31b",
                "gpt-oss-20b",
                "gpt-oss-120b",
            ),
            help="Plan before parent delivery. Training verifies its geometry.",
        )
        command.add_argument(
            "--optimizer-placement", choices=("cpu", "cpu_shared_grad"), default="cpu"
        )
    args = parser.parse_args()
    if args.mode == "stage":
        stage(args.output)
    elif args.mode == "bind":
        bind(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
