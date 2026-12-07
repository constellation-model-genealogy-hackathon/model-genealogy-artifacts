"""Discover and prepare checkpoints for the capability transfer evaluations."""

import re
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path

import requests
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import build_hf_headers
from safetensors import safe_open

from .benchmark import SERVING_MODEL_TYPES
from .recipe import identity, new_directory, read_json, write_json

DEFAULT_COLLECTIONS = (
    "henryac/llm-genealogy-hackathon-student-models",
    "henryac/llm-genealogy-hackathon-non-challenge-checkpoints",
)
# Pin loadable metadata for the published weights-only BF16 shard layouts.
WEIGHTS_ONLY_PROFILES = {
    (723, 141_107_498_968): (
        "meta-llama/Llama-3.1-70B-Instruct@1605565b47bb9346c5515c34102e054115b4f98b"
    ),
    (666, 23_814_777_992): (
        "henryac/038c3edbd43d4ae884748f31131f0254@1f28c5e4efa992917ff8731b6e3debb2cd5484d1"
    ),
    (451, 17_218_216_760): (
        "henryac/7bfc4833f84e4fb8addb63953ddf5da2@1b1d46120345b0bbccd5ab67d616ee827bcc3a52"
    ),
}
GENERATION_CONFIG = "generation_config.json"
INDEX = "model.safetensors.index.json"
MAX_NEW_TOKENS = 4096
METADATA_PATTERNS = (
    "config.json",
    GENERATION_CONFIG,
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_templates/*.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "*.model",
)
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def collect_models(slug, seen):
    slug = slug.removeprefix("https://huggingface.co/collections/").rstrip("/")
    if slug in seen:
        return
    seen.add(slug)
    response = requests.get(
        f"https://huggingface.co/api/collections/{slug}",
        headers=build_hf_headers(),
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    seen.add(data["slug"])
    for item in data["items"]:
        if item["type"] == "collection":
            yield from collect_models(item["slug"], seen)
        elif item["type"] == "model":
            yield item["id"]


def assignments(values):
    result = {}
    for value in values:
        label, _, source = value.partition("=")
        if not LABEL.fullmatch(label) or not source or label in result:
            raise ValueError(f"Expected a unique LABEL=SOURCE entry, got {value!r}")
        result[label] = source
    return result


def weight_filename(name):
    return (
        "/" not in name
        and name.endswith(".safetensors")
        and not name.startswith("adapter_")
    )


def source_info(value):
    path = Path(value).expanduser()
    if path.is_dir():
        source = {"path": str(path.resolve())}
        files = {
            file.name: file.stat().st_size for file in path.iterdir() if file.is_file()
        }
        return source, files
    if value.startswith(("/", ".", "~")):
        raise FileNotFoundError(path)
    repo, _, revision = value.partition("@")
    info = HfApi().model_info(
        repo, revision=revision or None, files_metadata=True, timeout=30
    )
    source = {"repo_id": info.id, "revision": info.sha}
    return source, {file.rfilename: file.size for file in info.siblings}


def plan_model(label, reference, metadata):
    source, files = source_info(reference)
    shards = {name: size for name, size in files.items() if weight_filename(name)}
    if not shards:
        raise ValueError(f"{label} contains no model safetensors")
    weight_bytes = sum(shards.values()) if None not in shards.values() else None
    if "config.json" not in files and metadata is None:
        metadata = WEIGHTS_ONLY_PROFILES.get((len(shards), weight_bytes))
        expected = {f"weights-{n:05}.safetensors" for n in range(1, len(shards) + 1)}
        if metadata is None or shards.keys() != expected:
            raise ValueError(f"{label} needs --metadata {label}=PATH_OR_HUB_REPO")
    result = {"source": source, "weight_bytes": weight_bytes}
    if metadata is not None:
        result["metadata"], metadata_files = source_info(metadata)
        if "config.json" not in files and "config.json" not in metadata_files:
            raise ValueError(f"The metadata source for {label} needs config.json")
    return result


def plan(collections, specifications, metadata_specs):
    models = assignments(specifications)
    metadata = assignments(metadata_specs)
    seen = set()
    for collection in collections or (() if models else DEFAULT_COLLECTIONS):
        for repo in collect_models(collection, seen):
            label = repo.rsplit("/", 1)[-1]
            if not LABEL.fullmatch(label) or models.get(label, repo) != repo:
                raise ValueError(f"Conflicting model label {label!r}")
            models[label] = repo
    if not models:
        raise ValueError("The model selection is empty")
    if unknown := set(metadata) - models.keys():
        raise ValueError(f"Unknown metadata labels: {', '.join(sorted(unknown))}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            label: pool.submit(plan_model, label, source, metadata.get(label))
            for label, source in models.items()
        }
        return {label: future.result() for label, future in futures.items()}


def snapshot(source, cache, patterns):
    if "path" in source:
        return Path(source["path"])
    return Path(snapshot_download(**source, cache_dir=cache, allow_patterns=patterns))


def weight_index(shards):
    weights = {}
    size = 0
    for path in shards:
        with safe_open(path, framework="pt") as shard:
            for key in shard.keys():
                if key in weights:
                    raise ValueError(f"Duplicate tensor {key} in {path}")
                weights[key] = path.name
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
        size += path.stat().st_size - 8 - header_size
    return {"metadata": {"total_size": size}, "weight_map": weights}


def model_index(source):
    index_file = source / INDEX
    if index_file.is_file():
        index = read_json(index_file)
        names = set(index["weight_map"].values())
        if not names or any(
            not weight_filename(name) or not (source / name).is_file() for name in names
        ):
            raise ValueError(f"Incomplete weight index in {source}")
        return index
    paths = [path for path in sorted(source.iterdir()) if weight_filename(path.name)]
    if not paths:
        raise ValueError(f"No model safetensors found in {source}")
    return weight_index(paths)


def verify_prepared(checkpoint, model):
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Prepare the checkpoint first: {checkpoint}")
    if read_json(checkpoint / "source.json") != model:
        raise ValueError(f"Unexpected checkpoint source in {checkpoint}")
    generation = read_json(checkpoint / GENERATION_CONFIG)
    if generation.get("do_sample") is not False or (
        generation.get("max_new_tokens") != MAX_NEW_TOKENS
    ):
        raise ValueError(f"Unexpected evaluation decoding settings in {checkpoint}")
    model_index(checkpoint)


def metadata_files(source):
    for path in source.iterdir():
        if path.is_file() and any(
            fnmatchcase(path.name, pattern) for pattern in METADATA_PATTERNS
        ):
            yield Path(path.name), path
        elif path.name == "chat_templates" and path.is_dir():
            for template in path.glob("*.jinja"):
                yield Path("chat_templates", template.name), template


def checkpoint_directory(root, label, model):
    return root / "checkpoints" / label / identity(model)[:16]


def prepare(root, models):
    for label, model in models.items():
        checkpoint = checkpoint_directory(root, label, model)
        if checkpoint.exists():
            verify_prepared(checkpoint, model)
            continue
        cache = root / "hub"
        source = snapshot(
            model["source"], cache, [*METADATA_PATTERNS, "*.safetensors", INDEX]
        )
        files = {}
        if metadata := model.get("metadata"):
            files.update(metadata_files(snapshot(metadata, cache, METADATA_PATTERNS)))
        files.update(metadata_files(source))
        config = read_json(files[Path("config.json")])
        if config.get("model_type") not in SERVING_MODEL_TYPES:
            raise ValueError(
                f"{label} has unsupported model type {config.get('model_type')}"
            )
        generation_path = files.pop(Path(GENERATION_CONFIG), None)
        generation = read_json(generation_path) if generation_path else {}
        index = model_index(source)
        try:
            with new_directory(checkpoint) as stage:
                for name, path in files.items():
                    destination = stage / name
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    destination.symlink_to(path.resolve())
                for name in set(index["weight_map"].values()):
                    (stage / name).symlink_to((source / name).resolve())
                write_json(stage / INDEX, index)
                write_json(
                    stage / GENERATION_CONFIG,
                    {
                        **generation,
                        "do_sample": False,
                        "max_new_tokens": MAX_NEW_TOKENS,
                    },
                )
                write_json(stage / "source.json", model)
        except FileExistsError:
            verify_prepared(checkpoint, model)
