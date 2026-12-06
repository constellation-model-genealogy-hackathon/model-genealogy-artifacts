"""Publish retained model checkpoints under independent opaque Hugging Face IDs."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import httpx
import yaml
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    get_hf_file_metadata,
    hf_hub_url,
)
from huggingface_hub.errors import RepositoryNotFoundError

from .checkpoint_payload import export_shards, model_schema, write_payload
from .posttrain_recipe import read_posttrain_recipe
from .recipe import checksum, identity, read_json, write_json

TITLE = "Upload weights"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MODIFICATION_NOTICE = b"Checkpoint files have been modified.\n\n"
CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "distillation"


def release_license():
    content = (CONFIGS / "Apache-2.0.txt").read_bytes()
    if hashlib.sha256(content).hexdigest() != LICENSE_SHA256:
        raise ValueError("Distribution license differs from the reviewed copy")
    return MODIFICATION_NOTICE + content


def save_record(path, record):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        write_json(temporary, record)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def remote_files(info):
    return {
        f.rfilename: (f.lfs.sha256 if f.lfs else f.blob_id)
        for f in info.siblings
        if f.rfilename != ".gitattributes"
    }


def remote_state(api, record):
    repo = record["repo"]
    info = api.repo_info(repo, files_metadata=True)
    commits = api.list_repo_commits(repo)
    if not commits or commits[0].commit_id != info.sha:
        raise ValueError("Inconsistent Hub revision")
    # Only the initial Hub commit and this publisher's single commit may exist.
    if (
        len(commits) > 2
        or commits[-1].commit_id != record["initial"]
        or (
            len(commits) == 2
            and (commits[0].title != TITLE or (commits[0].message or "").strip())
        )
    ):
        raise ValueError("Unexpected Hub commit history")
    refs = api.list_repo_refs(repo, include_pull_requests=True)
    if (
        refs.tags
        or refs.pull_requests
        or refs.converts
        or [branch.name for branch in refs.branches] != ["main"]
    ):
        raise ValueError("Unexpected public-facing refs")
    attrs = next(
        (f.blob_id for f in info.siblings if f.rfilename == ".gitattributes"), None
    )
    if attrs != record["attributes"] or info.gated or info.card_data:
        raise ValueError("Unexpected Hub repository metadata")
    return info


def ensure_repo(api, record, path):
    if "initial" in record:
        return
    repo = record["repo"]
    try:
        info = api.repo_info(repo, files_metadata=True)
    except RepositoryNotFoundError:
        api.create_repo(repo, private=True, exist_ok=False)
        info = api.repo_info(repo, files_metadata=True)
    commits = api.list_repo_commits(repo)
    if (
        not info.private
        or remote_files(info)
        or len(commits) != 1
        or commits[0].commit_id != info.sha
        or commits[0].title.lower() != "initial commit"
        or (commits[0].message or "").strip()
    ):
        raise ValueError("Reserved Hub destination is not a fresh private repo")
    record["initial"] = info.sha
    record["attributes"] = next((f.blob_id for f in info.siblings), None)
    save_record(path, record)


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def deliver(api, record, path, make_shards, scratch, public, remote_weights=None):
    ensure_repo(api, record, path)
    repo = record["repo"]
    info = remote_state(api, record)
    if info.sha == record["initial"]:
        deadline = record.get("temporary_release_until")
        if remote_files(info) or (
            not info.private and not (public and deadline and record.get("files"))
        ):
            raise ValueError("Expected an empty, reserved checkpoint repository")
        with TemporaryDirectory(dir=scratch) as staging:
            if remote_weights is None:
                # A retry must produce the same bytes as its first attempt.
                reuse = record.setdefault(
                    "reuse_validated_weights", "files" not in record
                )
                files = write_payload(
                    make_shards(), Path(staging), reuse_validated=reuse
                )
                ops = [
                    CommitOperationAdd(f"weights-{i:05d}.safetensors", p)
                    for i, p in enumerate(files, 1)
                ]
            else:
                ops = remote_weights.operations()
                names = [op.path_in_repo for op in ops]
                if not names or names != [
                    f"weights-{i:05d}.safetensors" for i in range(1, len(ops) + 1)
                ]:
                    raise ValueError("Invalid sanitized weight file inventory")
            # The Hub SDK reads an entire local shard on the first digest access.
            with ThreadPoolExecutor(max_workers=min(4, len(ops))) as workers:
                expected = dict(
                    workers.map(
                        lambda op: (op.path_in_repo, op.upload_info.sha256.hex()), ops
                    )
                )
            legal = release_license()
            ops.append(CommitOperationAdd("LICENSE", legal))
            expected["LICENSE"] = git_blob(legal)
            if record.get("files", expected) != expected:
                raise ValueError("Payload changed across upload attempts")
            record["files"] = expected
            save_record(path, record)
            if deadline:
                if datetime.now(UTC) >= datetime.fromisoformat(deadline):
                    raise ValueError("Temporary public release window has ended")
                # The full sanitized payload has been hashed locally. Open the
                # empty repository so the single atomic commit uses public quota.
                if info.private:
                    api.update_repo_settings(repo, private=False)
                info = remote_state(api, record)
                if info.private or info.sha != record["initial"] or remote_files(info):
                    raise ValueError("Reserved public checkpoint destination changed")
            if remote_weights is not None:
                remote_weights.preupload(api, repo, ops[:-1])
                if {
                    op.path_in_repo: op.upload_info.sha256.hex()
                    for op in ops[:-1]
                    if op._is_uploaded and op._upload_mode == "lfs"
                } != {
                    name: digest
                    for name, digest in expected.items()
                    if name != "LICENSE"
                }:
                    raise ValueError(
                        "Uploaded weight references differ from the audited payload"
                    )
            api.create_commit(
                repo,
                operations=ops,
                commit_message=TITLE,
                commit_description="",
                parent_commit=record["initial"],
            )
        info = remote_state(api, record)
    if not record.get("files") or remote_files(info) != record["files"]:
        raise ValueError("Hub file inventory or file digest differs from clean payload")
    if record["files"].get("LICENSE") != git_blob(release_license()):
        raise ValueError("Existing upload has a different staging license file")
    if not public and not info.private:
        raise ValueError("A blinded private staging repo is already visible")
    if public:
        if info.private:
            api.update_repo_settings(repo, private=False)
        anon = api.repo_info(repo, token=False, files_metadata=True)
        if (
            anon.private
            or anon.gated
            or anon.sha != info.sha
            or remote_files(anon) != record["files"]
        ):
            raise ValueError("Anonymous Hub inventory differs from audited checkpoint")
        shard = next(name for name in record["files"] if name.endswith(".safetensors"))
        url = hf_hub_url(repo, shard, revision=anon.sha, endpoint=api.endpoint)
        if get_hf_file_metadata(url, token=False).etag != record["files"][shard]:
            raise ValueError("Signed-out download differs from the audited weight file")
    record.update(commit=info.sha, public=public)
    if record.get("temporary_release_until") and "published_at" not in record:
        commit = api.list_repo_commits(repo)[0]
        published = getattr(commit, "created_at", None) or datetime.now(UTC)
        record["published_at"] = published.isoformat()
    save_record(path, record)


def publish(
    api,
    registry,
    scratch,
    namespace,
    key,
    fingerprint,
    make_shards,
    public,
    *,
    temporary_release_until=None,
    remote_weights=None,
):
    registry.mkdir(mode=0o700, parents=True, exist_ok=True)
    if registry.stat().st_mode & 0o077:
        raise ValueError("Checkpoint ID registry must be organizer-only (mode 0700)")
    if temporary_release_until and not public:
        raise ValueError("Temporary public release requires a public destination")
    governing_license = (
        "apache-2.0" if public and not temporary_release_until else "llama3.1"
    )
    stem = identity(key)
    path = registry / (stem + ".json")
    with (registry / (stem + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            record = read_json(path)
            if (
                record["source"] != key
                or record["fingerprint"] != fingerprint
                or record["governing_license"] != governing_license
                or record.get("temporary_release_until") != temporary_release_until
                or not re.fullmatch(
                    re.escape(namespace) + "/[a-f0-9]{32}", record["repo"]
                )
            ):
                raise ValueError("Checkpoint differs from its private release record")
        else:
            record = dict(
                source=key,
                fingerprint=fingerprint,
                governing_license=governing_license,
                repo=f"{namespace}/{uuid.uuid4().hex}",
            )
            if temporary_release_until:
                record["temporary_release_until"] = temporary_release_until
            save_record(path, record)
        for attempt in range(3):
            try:
                deliver(api, record, path, make_shards, scratch, public, remote_weights)
                break
            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status != 429 and status < 500:
                        raise
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
    # A configured organizer checkout can index completed releases separately
    # from training and weight publication. Only the verified revision is queued.
    outputs = CONFIGS.parents[1] / "outputs"
    inbox = outputs / ".checkpoint-collection-inbox"
    if (
        record.get("public")
        and namespace == "henryac"
        and getattr(api, "endpoint", None) == "https://huggingface.co"
        and registry.resolve().is_relative_to(outputs.resolve())
        and inbox.is_dir()
    ):
        try:
            save_record(
                inbox / (stem + ".json"),
                {
                    "repo": record["repo"],
                    "commit": record["commit"],
                    "public": True,
                    "registry": str(registry.resolve()),
                },
            )
        except OSError as error:
            print(
                f"Collection receipt pending for {record['repo']}: {error}",
                file=sys.stderr,
            )
    return record


def retained(recipe, state):
    if state["contract"]["recipe"] != recipe.digest:
        raise ValueError("Resume pointer belongs to a different recipe")
    stages = [s["name"] for s in recipe.stages]
    milestones = {
        f"intermediate-checkpoints/{s['name']}/step-{n:06d}"
        for s in recipe.stages
        for n in s.get("export_at", [])
    }
    final = state["exports"]
    intermediate = state["report"].get("intermediate_exports", {})
    if type(state["stage"]) is not int or not 0 <= state["stage"] <= len(stages):
        raise ValueError("Invalid curriculum position")
    done = state["stage"] == len(stages)
    if (
        set(final) != set(stages[: state["stage"]])
        or not intermediate.keys() <= milestones
        or (done and intermediate.keys() != milestones)
    ):
        raise ValueError("Retained checkpoint paths differ from the bound recipe")
    return {**intermediate, **final}, done


def trained_shards(directory, recipe, relative, fingerprint, schema):
    from .posttrain_zero3 import export_fingerprint

    path = directory / relative
    if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
        raise ValueError("Checkpoint path escapes the run")
    receipt = read_json(path / "export-provenance.json")
    if (
        receipt["recipe"] != recipe.digest
        or receipt["fingerprint"] != fingerprint
        or export_fingerprint(path) != fingerprint
    ):
        raise ValueError("Committed portable export failed fingerprint verification")
    return export_shards(path, schema(recipe.model["checkpoint"]))


def watch(args, policy, api):
    recipe = read_posttrain_recipe(args.recipe)
    if recipe.model["lora"] is not None:
        raise ValueError("Expected a full-weight checkpoint")
    config = (Path(recipe.model["checkpoint"]) / "config.json").read_bytes()
    config_digest = hashlib.sha256(config).hexdigest()
    family = json.loads(config)["model_type"]
    public = public_release(policy, family)
    recipe_sha256 = checksum(args.recipe) if family == "llama" else None
    pointer = args.run / f"resume-{sft_backend(recipe.stages[0])}.json"
    schema = lru_cache(maxsize=1)(model_schema)
    verified = {}
    while True:
        done = False
        if pointer.exists():
            state = read_json(pointer)
            if state["contract"]["base"]["config.json"] != config_digest:
                raise ValueError(
                    "Initializer configuration differs from trainer receipt"
                )
            exports, done = retained(recipe, state)
            for relative, fingerprint in exports.items():
                if relative in verified:
                    if verified[relative] != fingerprint:
                        raise ValueError("Committed checkpoint was replaced")
                    continue

                shards = partial(
                    trained_shards, args.run, recipe, relative, fingerprint, schema
                )
                deadline = temporary_llama_release(
                    policy, family, recipe_sha256, relative
                )
                begin = time.monotonic()
                record = publish(
                    api,
                    args.registry,
                    args.scratch,
                    policy["namespace"],
                    [recipe.digest, relative],
                    fingerprint,
                    shards,
                    public or bool(deadline),
                    temporary_release_until=deadline,
                )
                verified[relative] = fingerprint
                print(
                    json.dumps(
                        {
                            "event": "checkpoint_verified",
                            "repo": record["repo"],
                            "elapsed_seconds": time.monotonic() - begin,
                        }
                    ),
                    flush=True,
                )
        elif not args.watch:
            raise FileNotFoundError(pointer)
        if done or not args.watch:
            break
        time.sleep(15)


def temporary_llama_release(policy, family, recipe_sha256, stage):
    grant = policy.get("temporary_public_llama_sft")
    if (
        family == "llama"
        and grant
        and (
            recipe_sha256 == grant["recipe_sha256"]
            or recipe_sha256 in grant.get("execution_recipe_sha256", ())
        )
        and stage in grant["stages"]
    ):
        return grant["rename_by_utc"]
    return None


def public_release(policy, family):
    mode = policy["families"][family]
    if mode == "private_llama_staging" and family == "llama":
        return False
    if mode == "public_apache" and family in {
        "gpt_oss",
        "apertus1p5_text",
        "gemma4_text",
        "gemma4_unified_text",
        "gemma4",
        "gemma4_unified",
    }:
        return True
    raise ValueError("Unknown or incompatible checkpoint release policy")


def control(args, policy, api):
    student = yaml.safe_load(args.student.read_text())
    revision = next(
        c["revision"] for c in student["controls"] if c["model_id"] == args.control
    )
    info = api.model_info(args.control, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError("Control revision changed")
    hashes = {
        f.rfilename: f.lfs.sha256
        for f in info.siblings
        if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", f.rfilename) and f.lfs
    }
    count = len(hashes)
    expected = {
        f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)
    }
    if not hashes or (set(hashes) != {"model.safetensors"} and set(hashes) != expected):
        raise ValueError("Pinned control is missing one or more model shards")

    def shards():
        result = {}
        for name, digest in hashes.items():
            path = args.snapshot / name
            if checksum(path) != digest:
                raise ValueError(
                    "Control weights differ from the pinned upstream revision"
                )
            result[path] = None  # The entire shard is covered by the upstream digest.
        return result

    if not args.control.startswith("google/gemma-4-"):
        raise ValueError("Expected a configured Gemma control")
    publish(
        api,
        args.registry,
        args.scratch,
        policy["namespace"],
        [args.control, revision],
        identity(hashes),
        shards,
        public_release(policy, "gemma4"),
    )


def sft_backend(stage):
    if "tensor_parallel" in stage:
        return "tensor"
    return "pipeline" if "pipeline_stage_ends" in stage else "zero3"


def train(args):
    """Observe production exports without putting Hub requests on the GPU workers."""
    observer = [
        sys.executable,
        "-m",
        "genealogy_artifacts.checkpoint_hub",
        "--registry",
        str(args.registry),
        "--scratch",
        str(args.scratch),
        "run",
        "--recipe",
        str(args.recipe),
        "--run",
        str(args.run),
    ]
    stages = read_posttrain_recipe(args.recipe).stages
    backend = sft_backend(stages[0])
    trainer = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(args.gpus),
        "--module",
        "genealogy_artifacts.posttrain",
        str(args.recipe),
        "--out",
        str(args.run),
        "--backend",
        backend,
        "--optimizer-placement",
        args.optimizer_placement,
    ]
    if all(stage["kind"] == "sft" for stage in stages):
        trainer.append("--stage-weights-only")
    if args.resume:
        trainer.append("--resume")
    if args.sft_cache:
        trainer += ["--sft-cache", str(args.sft_cache)]
    begin = time.monotonic()
    with subprocess.Popen([*observer, "--watch"]) as process:
        try:
            subprocess.run(trainer, check=True)
            training_finished = time.monotonic()
            if process.wait() != 0:
                # Retry only the observer. The trainer has already finished.
                subprocess.run(observer, check=True)
            finished = time.monotonic()
            print(
                json.dumps(
                    {
                        "event": "training_and_uploads_complete",
                        "training_seconds": training_finished - begin,
                        "final_upload_tail_seconds": finished - training_finished,
                        "wall_seconds": finished - begin,
                    }
                ),
                flush=True,
            )
        finally:
            if process.poll() is None:
                process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("--recipe", type=Path, required=True)
    run.add_argument("--run", type=Path, required=True)
    run.add_argument("--watch", action="store_true")
    production = modes.add_parser("train")
    production.add_argument("--recipe", type=Path, required=True)
    production.add_argument("--run", type=Path, required=True)
    production.add_argument("--gpus", type=int, required=True)
    production.add_argument(
        "--optimizer-placement", choices=("cpu", "hybrid", "gpu"), default="cpu"
    )
    production.add_argument("--sft-cache", type=Path)
    production.add_argument("--resume", action="store_true")
    original = modes.add_parser("control")
    original.add_argument("--student", type=Path, required=True)
    original.add_argument("--control", required=True)
    original.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        if args.gpus < 1:
            parser.error("--gpus must be positive")
        train(args)
        return
    policy = yaml.safe_load((CONFIGS / "common.yaml").read_text())["checkpoint_release"]
    api = HfApi(endpoint="https://huggingface.co")
    if args.mode == "run":
        # Let TemporaryDirectory release scratch even if the trainer fails mid-upload.
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
        watch(args, policy, api)
    else:
        control(args, policy, api)


if __name__ == "__main__":
    main()
