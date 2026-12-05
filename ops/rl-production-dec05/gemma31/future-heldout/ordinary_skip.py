"""Run the previously verified two-rank CPUAdam fixture with the production 8/16 schedule."""

import os
import sys
from pathlib import Path

import yaml

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "qualification-tp-recovery")
)
import ordinary

build = ordinary.build
run = ordinary.z.run_locked


def build_fixture(url):
    build(url)
    path = ordinary.root / "recipe.yaml"
    recipe = yaml.safe_load(path.read_bytes())
    recipe["stages"][0].update(steps=16, checkpoint_every=8, export_at=[8])
    path.write_text(yaml.safe_dump(recipe))


def run_fixture(*args):
    return run(*args, skip_heldout_evaluations=os.environ["CONTROL_POLICY"] == "skip")


ordinary.build = build_fixture
ordinary.z.run_locked = run_fixture
ordinary.main()
