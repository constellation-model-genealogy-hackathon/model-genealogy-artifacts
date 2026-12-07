"""Plan, prepare, and run the same transfer evaluations across checkpoints."""

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from genealogy_artifacts.benchmark import (
    inspect_command,
    inspect_header_is_complete,
    run_inspect,
    serve_command,
)
from genealogy_artifacts.distill import parser, positive
from genealogy_artifacts.recipe import read_json, write_json
from genealogy_artifacts.transfer_checkpoints import (
    LABEL,
    MAX_NEW_TOKENS,
    checkpoint_directory,
    plan,
    prepare,
    verify_prepared,
)

BENCHMARKS = {"bfcl-multi-turn": 800, "ifbench": 300, "gpqa-diamond": 198}


@contextmanager
def serve(command, port, base_url, alias, log):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
    with (
        log.open("w") as output,
        subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT) as server,
    ):
        try:
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Model server exited. See {log}")
                try:
                    models = requests.get(f"{base_url}/models", timeout=2)
                    if models.ok and any(
                        model["id"] == alias for model in models.json()["data"]
                    ):
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Model server did not become ready. See {log}")
            yield
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def evaluation_commands(args, label, alias, base_url):
    for task in BENCHMARKS:
        options = [
            "benchmark",
            task,
            "--model",
            f"openai/{alias}",
            "--model-base-url",
            base_url,
            "--inspect-chat-completions",
            "--inspect-max-tokens",
            str(MAX_NEW_TOKENS),
            "--max-connections",
            str(args.connections),
            "--max-samples",
            str(args.connections),
            "--log-dir",
            str(args.out / label / task),
        ]
        if task == "gpqa-diamond":
            options.extend(["--gpqa-epochs", "1"])
        if args.smoke:
            options.extend(["--limit", "1"])
        command = inspect_command(parser().parse_args(options), [task])
        command[0] = args.inspect
        yield task, [*command, "--temperature", "0", "--seed", "8102"]


def score_header(inspect, log, count):
    output = subprocess.check_output(
        [inspect, "log", "dump", "--header-only", log], text=True
    )
    header = json.loads(output)
    if not inspect_header_is_complete(header) or (
        header["results"]["completed_samples"] != count
    ):
        raise ValueError(f"Expected {count} scored cases in {log}")
    ids = [row["sample_id"] for row in header["reductions"][0]["samples"]]
    if None in ids or len(set(ids)) != count:
        raise ValueError(f"Expected {count} unique case IDs in {log}")
    return {
        "log": log,
        "cases": count,
        "scores": header["results"]["scores"],
        "sample_ids": sorted(str(sample_id) for sample_id in ids),
    }


def evaluate(args, models):
    base_url = f"http://127.0.0.1:{args.port}/v1"
    if not args.dry_run:
        if not shutil.which(args.inspect):
            raise FileNotFoundError(f"Inspect executable not found: {args.inspect}")
        for label, model in models.items():
            verify_prepared(checkpoint_directory(args.root, label, model), model)
        args.out.mkdir(parents=True, exist_ok=False)
        os.environ["OPENAI_API_KEY"] = "local"
    results = {}
    reference_ids = {}
    for number, label in enumerate(models, 1):
        alias = f"student-{number}"
        serving = [
            "serve",
            "--checkpoint",
            str(checkpoint_directory(args.root, label, models[label])),
            "--model-alias",
            alias,
            "--device",
            args.device,
            "--port",
            str(args.port),
        ]
        commands = list(evaluation_commands(args, label, alias, base_url))
        if args.dry_run:
            print(
                shlex.join(
                    [sys.executable, "-m", "genealogy_artifacts.distill", *serving]
                )
            )
            for _, command in commands:
                print(shlex.join(command))
            continue
        results[label] = {}
        server_log = args.out / f"{label}-server.log"
        command = serve_command(parser().parse_args(serving))
        with serve(command, args.port, base_url, alias, server_log):
            for task, command in commands:
                log = run_inspect(command, expected_logs=1)[0]["location"]
                count = 1 if args.smoke else BENCHMARKS[task]
                result = score_header(args.inspect, log, count)
                sample_ids = result["sample_ids"]
                if reference_ids.setdefault(task, sample_ids) != sample_ids:
                    raise ValueError(f"Case IDs differ for {label} on {task}")
                results[label][task] = result
    if not args.dry_run:
        write_json(
            args.out / "summary.json",
            {"checkpoints": models, "smoke": args.smoke, "results": results},
        )


def select_models(manifest, only):
    models = read_json(manifest)["models"]
    if not models or any(not LABEL.fullmatch(label) for label in models):
        raise ValueError(f"No valid model selection in {manifest}")
    if missing := set(only) - models.keys():
        raise ValueError(f"Unknown model labels: {', '.join(sorted(missing))}")
    return {label: models[label] for label in only} if only else models


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=lambda value: Path(value).resolve())
    cli.add_argument("--manifest", type=Path, help="Defaults to ROOT/models.json")
    commands = cli.add_subparsers(dest="command", required=True)
    plan_args = commands.add_parser("plan", help="Discover and pin the model selection")
    plan_args.add_argument("--collection", action="append", default=[])
    plan_args.add_argument(
        "--model", action="append", default=[], metavar="LABEL=SOURCE"
    )
    plan_args.add_argument(
        "--metadata", action="append", default=[], metavar="LABEL=SOURCE"
    )
    prep = commands.add_parser(
        "prepare", help="Download and index selected checkpoints"
    )
    run = commands.add_parser("run", help="Serve and score each selected checkpoint")
    for command in (prep, run):
        command.add_argument("--only", action="append", default=[], metavar="LABEL")
    run.add_argument("--out", required=True, type=lambda value: Path(value).resolve())
    run.add_argument("--inspect", default="inspect", help="Inspect executable")
    run.add_argument("--device", choices=["cuda", "auto", "cpu"], default="cuda")
    run.add_argument("--port", type=positive, default=8000)
    run.add_argument("--connections", type=positive, default=1)
    run.add_argument(
        "--smoke", action="store_true", help="Score one case per benchmark"
    )
    run.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    manifest = args.manifest or args.root / "models.json"
    if args.command == "plan":
        if manifest.exists():
            raise FileExistsError(f"Choose a new manifest path: {manifest}")
        models = plan(args.collection, args.model, args.metadata)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=manifest.parent) as directory:
            staged = Path(directory) / "models.json"
            staged.write_text(json.dumps({"models": models}, indent=2) + "\n")
            manifest.hardlink_to(staged)
        known_sizes = [model["weight_bytes"] for model in models.values()]
        capacity = sum(size for size in known_sizes if size is not None)
        print(
            f"Pinned {len(models)} models ({capacity / 1e9:.1f} GB known) in {manifest}"
        )
        return
    models = select_models(manifest, args.only)
    if args.command == "prepare":
        prepare(args.root, models)
    else:
        evaluate(args, models)


if __name__ == "__main__":
    main()
