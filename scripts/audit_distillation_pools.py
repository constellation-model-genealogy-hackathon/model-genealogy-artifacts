"""Audit cohort targets using a checksummed collection handoff."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from genealogy_artifacts.distillation_pools import inventory, proportional_targets


def largest_if_doses(runs):
    """Count each lineage's exposures, including all of its ancestor stages."""
    largest = Counter()
    for name in runs:
        lineage = Counter()
        seen = set()
        ancestor = name
        while ancestor is not None:
            if ancestor in seen:
                raise ValueError(f"Cycle in SFT parents for {name}")
            seen.add(ancestor)
            run = runs[ancestor]
            for stage in run["stages"]:
                lineage.update(
                    {
                        pool: dose
                        for pool, dose in stage["tokens"].items()
                        if pool.endswith("/if")
                    }
                )
            ancestor = run.get("parent")
        largest |= lineage
    return largest


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "configs" / "distillation"
    common = yaml.safe_load((folder / "common.yaml").read_bytes())
    source = common["source"]
    pools = inventory(
        common, root / source["review_handoff"], source["review_handoff_sha256"]
    )
    targets = defaultdict(set)
    if_by_student = defaultdict(dict)
    for path in sorted(folder.glob("*.yaml")):
        if path.name == "common.yaml":
            continue
        student = yaml.safe_load(path.read_text())
        for pool, dose in largest_if_doses(student["runs"]).items():
            if_by_student[pool][student["model_id"]] = dose
        for run_id, run in student["runs"].items():
            for stage in run["stages"]:
                for pool, target in stage["tokens"].items():
                    targets[(pool, target)].add(run_id)
    result = []
    for (pool, target), runs in sorted(targets.items()):
        cap = common["sft"]["max_epochs"][pool.split("/")[1]]
        masses = pools[pool]
        total = sum(masses.values())
        # The requested proportions remain informative even when a run is short.
        desired = proportional_targets(masses, target, (target + total - 1) // total)
        result.append(
            dict(
                pool=pool,
                target=target,
                runs=sorted(runs),
                pass_limit=cap,
                unique_collection_tokens=total,
                capacity=cap * total,
                gap=max(0, target - cap * total),
                datasets={
                    key: dict(
                        unique=mass,
                        proportional_target=desired[key],
                        capacity=cap * mass,
                        gap=max(0, desired[key] - cap * mass),
                    )
                    for key, mass in sorted(masses.items())
                },
            )
        )
    if_capacity = {}
    for pool, students in sorted(if_by_student.items()):
        required = max(students.values())
        total = sum(pools[pool].values())
        if_capacity[pool] = dict(
            largest_lineage_target=required,
            unique_collection_tokens=total,
            gap=max(0, required - total),
            largest_lineage_target_by_student=students,
        )
    print(
        json.dumps(
            dict(
                handoff=source["review_handoff"],
                sha256=source["review_handoff_sha256"],
                unit="collection supervised tokens before student rendering/exclusions",
                targets=result,
                reusable_if_pool_capacity=if_capacity,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
