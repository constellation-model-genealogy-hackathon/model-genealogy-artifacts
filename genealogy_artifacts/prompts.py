"""Deterministic source adaptation, family assignment, and request manifests."""

import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .recipe import (
    SPLITS,
    allocate,
    canonical,
    checksum,
    identity,
    new_directory,
    read_json,
    write_json,
)

FORMAT_INSTRUCTIONS = {
    "final_only": 'Return a JSON object with the string field "final" only.',
    "reasoning_and_final": (
        'Return a JSON object with the string fields "reasoning" and "final". '
        "Write a short explanation for the reader in reasoning."
    ),
}
ANSWER_INSTRUCTIONS = {
    "numeric": "Put only the final number in final.",
    "text": "Put only the short answer in final.",
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def family_split(family_id, partition):
    bucket = int(identity([partition["salt"], family_id])[:16], 16) % 100
    for split in SPLITS:
        bucket -= partition[split]
        if bucket < 0:
            return split
    raise ValueError("Invalid split partition")


def adapt(source, row, row_index):
    adapter = source["adapter"]
    if adapter == "columns":
        columns = source["columns"]
        prompt = row[columns["question"]]
        final = row[columns["answer"]]
        reasoning = row[columns["reasoning"]] if "reasoning" in columns else None
        if not (
            isinstance(prompt, str)
            and prompt.strip()
            and isinstance(final, str)
            and final.strip()
        ):
            return None
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("Reference reasoning must be text")
        prompt = prompt.strip()
        reasoning = reasoning or ""
    elif adapter == "gsm8k":
        prompt = row["question"].strip()
        reasoning, final = row["answer"].rsplit("####", 1)
        reasoning = re.sub(r"<<[^>]*>>", "", reasoning).strip()
    elif adapter == "sciq":
        prompt = row["question"].strip()
        reasoning, final = row["support"], row["correct_answer"]
    else:
        raise ValueError(f"Unknown adapter {source['adapter']}")
    family_id = identity(normalized(prompt))
    key = [source["dataset"], source["revision"], source["file"], row_index, prompt]
    return {
        "prompt_id": identity(key),
        "family_id": family_id,
        "source_row": row_index,
        "question": prompt,
        "reference_reasoning": reasoning.strip(),
        "reference_final": final.strip(),
    }


def prompt_pool(source, partition, split, require_reasoning):
    path = hf_hub_download(
        source["dataset"],
        source["file"],
        repo_type="dataset",
        revision=source["revision"],
    )
    seen = set()
    index = 0
    columns = (
        sorted(set(source["columns"].values()))
        if source["adapter"] == "columns"
        else ["question", "answer"]
        if source["adapter"] == "gsm8k"
        else ["question", "support", "correct_answer"]
    )
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
        for raw in batch.to_pylist():
            prompt = adapt(source, raw, index)
            index += 1
            if prompt is None:
                continue
            family = prompt["family_id"]
            if family in seen or family_split(family, partition) != split:
                continue
            if require_reasoning and not prompt["reference_reasoning"]:
                continue
            seen.add(family)
            yield prompt


def request_row(config, recipe, domain, teacher, prompt):
    fmt = recipe["response_format"]
    source = config["sources"][domain]
    message = (
        prompt["question"]
        + "\n\n"
        + FORMAT_INSTRUCTIONS[fmt]
        + " "
        + ANSWER_INSTRUCTIONS[source["verifier"]]
    )
    route = config["teachers"].get(teacher)
    route_identity = (
        None
        if route is None
        else {key: value for key, value in route.items() if key != "api_key_env"}
    )
    request_id = identity([prompt["prompt_id"], message, teacher, route_identity])
    return dict(
        prompt,
        domain=domain,
        teacher=teacher,
        request_id=request_id,
        message=message,
        split=recipe["split"],
        response_format=fmt,
        verifier=source["verifier"],
    )


def manifest_rows(config, recipe, *, match_independent=False):
    pools = {}
    assigned = set()
    mix = recipe["mix"]
    independent_domains = {
        domain for domain, teacher, _ in mix if teacher == "independent"
    }
    for (domain, teacher, _), count in zip(
        mix, allocate(recipe["candidate_prompts"], mix), strict=True
    ):
        if domain not in pools:
            require_reasoning = recipe["response_format"] == "reasoning_and_final" and (
                match_independent or domain in independent_domains
            )
            pools[domain] = iter(
                sorted(
                    prompt_pool(
                        config["sources"][domain],
                        config["split"],
                        recipe["split"],
                        require_reasoning,
                    ),
                    key=lambda row: row["family_id"],
                )
            )
        accepted = 0
        while accepted < count:
            prompt = next(pools[domain], None)
            if prompt is None:
                raise ValueError(
                    f"{recipe['split']}/{domain} has only {accepted} remaining "
                    f"unique families for {teacher}, needs {count}"
                )
            family = prompt["family_id"]
            if family in assigned:
                continue
            assigned.add(family)
            accepted += 1
            yield request_row(config, recipe, domain, teacher, prompt)


def write_manifest(config, digest, name, out):
    recipe = config["recipes"][name]
    if not recipe["mix"]:
        raise ValueError("The base anchor has no dataset")
    matched = next(
        (group for group in config.get("shared_family_groups", []) if name in group),
        (),
    )
    match_independent = any(
        config["recipes"][member]["mix"][0][1] == "independent" for member in matched
    )
    with new_directory(out) as staging:
        path = staging / "prompts.jsonl"
        with path.open("w") as stream:
            for row in manifest_rows(
                config, recipe, match_independent=match_independent
            ):
                stream.write(canonical(row) + "\n")
        write_json(
            staging / "manifest.json",
            {
                "recipe": name,
                "recipe_sha256": digest,
                "split": recipe["split"],
                "prompts_sha256": checksum(path),
            },
        )


def manifest_metadata(directory, digest):
    path = Path(directory)
    metadata = read_json(path / "manifest.json")
    if (
        metadata["recipe_sha256"] != digest
        or checksum(path / "prompts.jsonl") != metadata["prompts_sha256"]
    ):
        raise ValueError("Manifest checksum or recipe SHA-256 mismatch")
    return metadata


def read_manifest(config, directory, metadata):
    recipe = config["recipes"][metadata["recipe"]]
    seen = set()
    with (Path(directory) / "prompts.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            validate_manifest_row(config, recipe, row)
            if row["family_id"] in seen:
                raise ValueError(f"Duplicate prompt family {row['family_id']}")
            seen.add(row["family_id"])
            yield row


def validate_manifest_row(config, recipe, row, allowed=None):
    if allowed is None:
        allowed = {(domain, teacher) for domain, teacher, _ in recipe["mix"]}
    actual = request_row(config, recipe, row["domain"], row["teacher"], row)
    source = config["sources"][row["domain"]]
    prompt_id = identity(
        [
            source["dataset"],
            source["revision"],
            source["file"],
            row["source_row"],
            row["question"],
        ]
    )
    if (
        actual != row
        or prompt_id != row["prompt_id"]
        or (row["domain"], row["teacher"]) not in allowed
        or row["family_id"] != identity(normalized(row["question"]))
        or row["split"] != family_split(row["family_id"], config["split"])
    ):
        raise ValueError(f"Invalid prompt family {row['family_id']}")
