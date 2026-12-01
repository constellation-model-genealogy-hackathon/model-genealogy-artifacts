"""Recipe validation, review, and content-addressed file helpers."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

SPLITS = ("development", "held_out", "evaluation")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@contextmanager
def new_directory(path):
    """Commit a complete directory by rename on the same filesystem."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as scratch:
        staging = Path(scratch) / "output"
        staging.mkdir()
        yield staging
        if path.exists():
            raise FileExistsError(path)
        staging.rename(path)


def read_recipe(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if config["version"] != 1:
        raise ValueError("Unsupported recipe version")
    partition = config["split"]
    if any(type(partition[k]) is not int or partition[k] <= 0 for k in SPLITS):
        raise ValueError("Family split percentages must be positive integers")
    if sum(partition[k] for k in SPLITS) != 100 or not partition["salt"]:
        raise ValueError("Family split percentages must sum to 100")
    if "independent" in config["teachers"]:
        raise ValueError("independent is reserved for source-authored responses")
    for domain, source in config["sources"].items():
        if source["adapter"] == "columns":
            columns = source.get("columns")
            if (
                not isinstance(columns, dict)
                or not {"question", "answer"} <= columns.keys()
                or not columns.keys() <= {"question", "answer", "reasoning"}
                or any(
                    not isinstance(value, str) or not value.strip()
                    for value in columns.values()
                )
            ):
                raise ValueError(f"{domain}: invalid source column mapping")
    for name, recipe in config["recipes"].items():
        if recipe["split"] not in SPLITS or not recipe["matched"]:
            raise ValueError(f"{name}: invalid split or missing matched comparison")
        mix = recipe["mix"]
        if not mix and recipe["split"] != "evaluation":
            continue
        if recipe["response_format"] not in (
            "final_only",
            "reasoning_and_final",
            "native",
        ):
            raise ValueError(f"{name}: unsupported response format")
        if recipe["verification"] != "source_answer":
            raise ValueError(f"{name}: unsupported verification policy")
        for field in ("context", "supervised_tokens", "candidate_prompts"):
            if type(recipe[field]) is not int or recipe[field] <= 0:
                raise ValueError(f"{name}: {field} must be a positive integer")
        seen = set()
        for domain, teacher, weight in mix:
            if (domain, teacher) in seen:
                raise ValueError(f"{name}: duplicate domain and teacher cell")
            seen.add((domain, teacher))
            if domain not in config["sources"] or (
                teacher != "independent" and teacher not in config["teachers"]
            ):
                raise ValueError(f"{name}: unknown domain or teacher")
            if type(weight) is not int or weight <= 0:
                raise ValueError(f"{name}: weights must be positive integers")
            if recipe["split"] == "evaluation" and teacher != "independent":
                raise ValueError(f"{name}: evaluation requires independent labels")
        if sum(cell[2] for cell in mix) != 100:
            raise ValueError(f"{name}: weights must sum to 100")
    seen_recipes = set()
    for group in config.get("shared_family_groups", []):
        if (
            len(group) < 2
            or len(set(group)) != len(group)
            or seen_recipes.intersection(group)
        ):
            raise ValueError(
                "Shared-family groups must be disjoint with at least two recipes"
            )
        seen_recipes.update(group)
        members = [config["recipes"][name] for name in group]
        if any(len(member["mix"]) != 1 for member in members):
            raise ValueError("Shared-family groups require single-cell recipes")
        for field in (
            "split",
            "context",
            "response_format",
            "supervised_tokens",
            "candidate_prompts",
        ):
            if len({member[field] for member in members}) != 1:
                raise ValueError(f"Shared-family recipes disagree on {field}")
        if len({member["mix"][0][0] for member in members}) != 1:
            raise ValueError("Shared-family recipes must use the same source")
    return config, checksum(path)


def require_approval(digest, approved):
    if approved != digest:
        raise ValueError("This operation requires the user-approved recipe SHA-256")


def allocate(total, mix):
    """Largest-remainder allocation in recipe order."""
    targets = [total * weight // 100 for _, _, weight in mix]
    order = sorted(range(len(mix)), key=lambda i: -(total * mix[i][2] % 100))
    for index in order[: total - sum(targets)]:
        targets[index] += 1
    return targets


def review(config, digest):
    student = config["student"]
    lines = [
        "# Apertus cohort v1",
        "",
        "**Status: proposed for organizer approval.**",
        "",
        f"Recipe SHA-256 `{digest}`",
        "",
        f"Student initialization for every row is `{student['model']}` at "
        f"`{student['revision']}`. Tokenizer source revision is "
        f"`{student['tokenizer_revision']}`.",
        "",
        "| Recipe | Split | Prompt sources and teacher mix | Format | Verifier | "
        "Context | Candidate prompts | Supervised tokens | Matched comparison |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for name, recipe in config["recipes"].items():
        mixture = ", ".join(
            f"{domain}/{teacher} {weight}%" for domain, teacher, weight in recipe["mix"]
        )
        fields = [
            name,
            recipe["split"],
            mixture,
            recipe.get("response_format"),
            recipe.get("verification"),
            recipe.get("context"),
            recipe.get("candidate_prompts"),
            recipe.get("supervised_tokens"),
            recipe["matched"],
        ]
        lines.append("| " + " | ".join(str(v) if v else "—" for v in fields) + " |")
    lines.extend(["", "## Sources and teacher routes", ""])
    for name, source in config["sources"].items():
        lines.append(
            f"- **{name}** uses [{source['dataset']}]"
            f"(https://huggingface.co/datasets/{source['dataset']}) "
            f"at `{source['revision']}`, under {source['license']}. "
            f"The verifier is `{source['verifier']}`."
        )
    for name, teacher in config["teachers"].items():
        lines.append(
            f"- **{name}** uses `{teacher['model']}` via "
            f"`{teacher['provider']}` with `{canonical(teacher['parameters'])}`."
        )
    split = config["split"]
    lines.extend(
        [
            "",
            f"Prompt families are assigned {split['development']}% to development, "
            f"{split['held_out']}% to held-out and {split['evaluation']}% "
            "to evaluation before requests are built. SFT uses verified answers "
            "and visible explanations, including the independently authored "
            "reference solutions "
            "in the control. Mixture weights target both candidate example allocation "
            "and supervised-token allocation. Realized accepted example proportions "
            "depend on response length and verification. Within each split, "
            "the independent SFT and both single-teacher runs use identical "
            "verified prompt families and a common token quota per family.",
            "",
            "This is the proposed first cohort. Its per-model budget is separate from "
            "the brief’s proposed reusable 10B-token corpus.",
        ]
    )
    return "\n".join(lines) + "\n"
