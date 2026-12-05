"""Check each trained BF16 tensor and each retained native optimizer partition."""

import hashlib
import json
from pathlib import Path
import torch
from safetensors import safe_open

path = Path(__file__).resolve().parent
cases = [path / "fixture" / s for s in ("baseline", "skip")]


def read(p):
    return json.loads(p.read_bytes())


states = [read(p / "resume-zero3.json") for p in cases]
a, b = states
assert a["stage"] == b["stage"] == 1 and a["step"] == b["step"] == 0
assert {k: v for k, v in b["contract"].items() if k != "heldout_evaluations"} == a[
    "contract"
]
assert b["contract"]["heldout_evaluations"] == "skipped_by_user"
assert read(cases[0] / "control-result.json")["events"] == ["initial", "rl"]
assert read(cases[1] / "control-result.json")["events"] == []
assert (
    b["report"]["initial_evaluation_status"]
    == b["report"]["stages"]["rl"]["evaluation_status"]
    == "skipped_by_user"
)
assert "initial_evaluation" not in b["report"]
assert all(
    x not in b["report"]["stages"]["rl"]
    for x in ("evaluation", "evaluation_vs_previous")
)
assert all(
    len(s["report"]["stages"]["rl"]["steps"]) == 16 and len(s["checkpoint_files"]) == 6
    for s in states
)
for row, other in zip(
    a["report"]["stages"]["rl"]["steps"],
    b["report"]["stages"]["rl"]["steps"],
    strict=True,
):
    for key in ("step", "loss", "grad_norm", "policy_updates"):
        assert row[key] == other[key], (key, row[key], other[key])
tensors = {}
for step, stage in ((8, "intermediate-checkpoints/rl/step-000008"), (16, "rl")):
    shards = [sorted((p / stage).glob("*.safetensors")) for p in cases]
    keys = []
    for original, candidate in zip(*shards, strict=True):
        with (
            safe_open(original, framework="pt") as x,
            safe_open(candidate, framework="pt") as y,
        ):
            assert x.keys() == y.keys()
            for k in x.keys():
                assert torch.equal(x.get_tensor(k), y.get_tensor(k)), k
                keys.append(k)
    assert keys and len(keys) == len(set(keys))
    tensors[step] = len(keys)


def equal(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(equal(v, w) for v, w in zip(x, y))
    if isinstance(x, torch.Tensor):
        return torch.equal(x, y)
    if type(x).__name__ == "LossScaler":
        return type(x) is type(y) and equal(vars(x), vars(y))
    return x == y


for state, root in zip(states, cases):
    for file, receipt in state["checkpoint_files"].items():
        full = next((root / "zero-shards" / state["tag"]).rglob(file))
        assert (
            len(full.read_bytes()) == receipt["bytes"]
            and hashlib.sha256(full.read_bytes()).hexdigest() == receipt["sha256"]
        )


def optim(p, s):
    return sorted((p / "zero-shards" / s["tag"]).glob("*optim_states.pt"))


native = [optim(p, s) for p, s in zip(cases, states)]
assert len(native[0]) == len(native[1]) == 2
for x, y in zip(*native):
    assert equal(
        torch.load(x, map_location="cpu", weights_only=False)["optimizer_state_dict"],
        torch.load(y, map_location="cpu", weights_only=False)["optimizer_state_dict"],
    )
proof = dict(
    world=2,
    backend="Gloo/ZeRO-3/CPUAdam, reduced model and scripted trajectories",
    optimizer_updates=16,
    reference_evaluations=["opening", "final"],
    candidate_evaluator_calls=0,
    status="skipped_by_user",
    omitted_metrics=[],
    signed_step_losses_norms_equal=16,
    portable_tensors_bitwise_equal=tensors,
    final_native_files_rehashed_per_run=6,
    final_native_optimizer_partitions_bitwise_equal=2,
)
(path / "verified.json").write_text(json.dumps(proof, indent=2) + "\n")
