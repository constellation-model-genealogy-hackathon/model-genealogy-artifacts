"""Run the participant's pinned loader and organizer's scorer in separate processes."""

import json
import os
import subprocess
from pathlib import Path

from .models import public_files
from .qualification import read_benchmark
from .recipe import checksum, identity, read_json

PREDICT = """
import json
import sys
from pathlib import Path

from genealogy.baselines import loss_features, no_teachers
from genealogy.loading import load_model

path = Path(sys.argv[1])
model, tokenizer = load_model(str(path), device=sys.argv[2])
if model.ancestry is not None or model.config.model_type != "apertus1p5_text":
    raise ValueError("Expected a blind, unlabeled Apertus text export")
features = loss_features(model, tokenizer, ["The sky looks blue because of sunlight."])
prediction = no_teachers(path.name).to_dict()
print(json.dumps({"prediction": prediction, "probe_nll": features}))
"""

SCORE = """
import json
import sys

from genealogy.ancestry import ModelAncestry
from genealogy.scoring import read_ancestries, score

prediction = ModelAncestry.from_dict(json.load(sys.stdin)["prediction"])
answer = read_ancestries(sys.argv[1])[prediction.model_id]
result = score({prediction.model_id: prediction}, {prediction.model_id: answer})
print(json.dumps(result))
"""


def verify_export(starter, model, registry, run, device):
    starter = Path(starter).resolve()
    model = Path(model).resolve()
    registry = Path(registry).resolve()
    records = read_json(registry / "exports.json")
    record = next(
        (entry for entry in records.values() if entry["blind_id"] == model.name), None
    )
    if record is None:
        raise ValueError("Blind model ID is absent from the organizer registry")
    weights = Path(run) / "weights"
    config = read_json(weights / "config.json")
    config.pop("_name_or_path", None)
    config.pop("name_or_path", None)
    config.pop("model_ancestry", None)
    if record["split"] != "held_out" or read_json(model / "config.json") != config:
        raise ValueError("Expected a held-out export from the supplied run")
    files = list(public_files(weights))
    if {p.name for p in model.iterdir()} != {p.name for p in files}:
        raise ValueError("Blind export file inventory differs from the run")
    for path in files:
        if path.name != "config.json" and checksum(path) != checksum(model / path.name):
            raise ValueError(f"Export does not match the run weights: {path.name}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    interpreter = str(starter / ".venv" / "bin" / "python")
    prediction = subprocess.run(
        [interpreter, "-c", PREDICT, str(model), device],
        cwd=starter,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    scores = subprocess.run(
        [interpreter, "-c", SCORE, str(registry / "held-out-answers.json")],
        cwd=starter,
        env=env,
        input=prediction.stdout,
        capture_output=True,
        text=True,
        check=True,
    )
    benchmark = read_benchmark(run)
    if (
        record["recipe_sha256"] != benchmark["contract"]["recipe_sha256"]
        or record["recipe"] != benchmark["contract"]["recipe"]
    ):
        raise ValueError("Organizer record does not match the run's recipe")
    return {
        "status": "passed",
        "backend": benchmark["backend"],
        "contract": benchmark["contract"],
        "run_sha256": identity(benchmark),
        "blind_id": model.name,
        "probe_nll": json.loads(prediction.stdout)["probe_nll"],
        "scores": json.loads(scores.stdout),
    }
