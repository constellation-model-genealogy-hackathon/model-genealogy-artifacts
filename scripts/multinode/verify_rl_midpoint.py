"""Verify a copied node-local GRPO midpoint before torchrun --resume."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genealogy_artifacts.posttrain_zero3 import (
    export_fingerprint,
    verify_checkpoint_file,
)
from genealogy_artifacts.recipe import checksum


def verify(control, output, node_rank, nodes, ranks_per_host, pointer_sha):
    pointer = control / "resume-zero3.json"
    if checksum(pointer) != pointer_sha:
        raise ValueError("The copied native pointer differs from the source receipt")
    state = json.loads(pointer.read_text())
    contract = state["contract"]
    if (state["stage"], state["step"]) != (0, 8):
        raise ValueError("Expected the committed first-stage update-eight checkpoint")
    if not 0 <= node_rank < nodes or (
        contract.get("node_local_output"),
        contract.get("world_size"),
        contract.get("ranks_per_host"),
    ) != (True, nodes * ranks_per_host, ranks_per_host):
        raise ValueError(
            "The destination must preserve the original node-local rank layout"
        )
    ownership = json.loads((control / ".zero3-run.json").read_text())
    if ownership["recipe"] != contract["recipe"] or not ownership["run_id"]:
        raise ValueError("Control ownership differs from the native checkpoint")
    here = (
        output
        if node_rank == 0
        else output.with_name(f"{output.name}.zero3-host-{node_rank}")
    )
    owner = dict(ownership)
    if node_rank:
        owner["node_rank"] = node_rank
    if json.loads((here / ".zero3-run.json").read_text()) != owner:
        raise ValueError("Destination shard ownership differs from the logical host")
    if node_rank == 0 and checksum(here / "resume-zero3.json") != pointer_sha:
        raise ValueError("The trainer output root has a different resume pointer")

    grouped = state["checkpoint_files_by_host"]
    receipts = state["checkpoint_files"]
    names = [name for row in grouped for name in row]
    if (
        len(grouped) != nodes
        or len(set(names)) != len(names)
        or set(names) != set(receipts)
    ):
        raise ValueError("Native pointer has an incomplete logical host inventory")
    native = here / "zero-shards" / state["tag"]
    total = 0
    for name in grouped[node_rank]:
        verify_checkpoint_file(native / name, receipts[name], verify_digest=True)
        total += receipts[name]["bytes"]
    portable = state["report"].get("intermediate_exports", {})
    if len(portable) != 1:
        raise ValueError("Wait for the portable midpoint to commit before relocation")
    relative, expected = next(iter(portable.items()))
    if Path(relative).name != "step-000008":
        raise ValueError("Unexpected portable midpoint in the native pointer")
    if node_rank == 0:
        path = here / relative
        provenance = json.loads((path / "export-provenance.json").read_text())
        if (
            provenance
            != {
                "recipe": contract["recipe"],
                "tag": state["tag"],
                "fingerprint": expected,
            }
            or export_fingerprint(path) != expected
        ):
            raise ValueError("Portable midpoint differs from the native pointer")
    return {
        "node_rank": node_rank,
        "step": 8,
        "world_size": nodes * ranks_per_host,
        "tag": state["tag"],
        "run_id": owner["run_id"],
        "portable": expected,
        "verified_native_files": len(grouped[node_rank]),
        "verified_native_bytes": total,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "control",
        type=Path,
        help="Copies of rank zero's committed pointer and owner marker",
    )
    p.add_argument(
        "output", type=Path, help="The logical --out path for the resumed trainer"
    )
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--ranks-per-host", type=int, required=True)
    p.add_argument("--pointer-sha256", required=True)
    a = p.parse_args()
    print(
        json.dumps(
            verify(
                a.control,
                a.output,
                a.node_rank,
                a.nodes,
                a.ranks_per_host,
                a.pointer_sha256,
            )
        )
    )


if __name__ == "__main__":
    main()
