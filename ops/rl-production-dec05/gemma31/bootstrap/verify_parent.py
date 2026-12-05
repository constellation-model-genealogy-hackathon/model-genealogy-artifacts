"""Check the SFT writer's terminal pointer and the copied RL initializer."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "runtime"))
with redirect_stdout(sys.stderr):
    from genealogy_artifacts.posttrain_zero3 import export_fingerprint

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("endpoint")
    p.add_argument("--source-out", type=Path, help="Approved SFT run output or its checked copy")
    p.add_argument("--execution-recipe", help="SFT owner's actual execution recipe digest")
    p.add_argument("--staged", type=Path, help="Local copy of that exact trained export")
    a = p.parse_args()
    index = json.loads((root / "bindings.json").read_text())
    rows = {v["id"]: v for v in index["parents"]}
    row = rows[a.endpoint]
    source = a.source_out or (row["source_out"] and Path(row["source_out"]))
    if not source:
        p.error("Supply the SFT owner's assigned output root")
    if a.execution_recipe and row.get("execution_recipe") and row["execution_recipe"] != a.execution_recipe:
        p.error("Supplied execution digest differs from the owner-verified recipe")
    recipe = row.get("execution_recipe") or a.execution_recipe
    if row["student"] == "gpt-oss-120b" and not recipe:
        p.error("Supply the GPT120 SFT owner's actual execution recipe digest")
    pointer = json.loads((source / row["pointer"]).read_text())
    if pointer["stage"] != row["stage_count"] or set(pointer["exports"]) != set(row["export_stages"]):
        raise ValueError("The final SFT stage has not committed the expected exports")
    if recipe and pointer["contract"]["recipe"] != recipe:
        raise ValueError("Terminal pointer has a different SFT recipe")
    stage = row["terminal_stage"]
    if len(pointer["report"]["stages"][stage]["steps"]) != row["terminal_updates"]:
        raise ValueError("The terminal SFT dose is incomplete")
    recorded = pointer["exports"][stage]
    with redirect_stdout(sys.stderr):
        actual = export_fingerprint(a.staged or source / stage)
    if actual != recorded:
        raise ValueError("Portable parent fingerprint differs from the terminal SFT pointer")
    print(json.dumps({"endpoint": a.endpoint,"stage": stage,"sft_recipe": pointer["contract"]["recipe"],
                      "fingerprint": recorded,"parent": str(a.staged or source/stage)}))

if __name__ == "__main__":
    main()
