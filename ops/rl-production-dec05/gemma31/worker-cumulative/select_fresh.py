"""Select the worker for fresh runs and leave the running 1B policy intact."""

from controller import D, folder, production_profile, read, save, utc
from hashlib import sha256

profile = read(D / "candidate-cumulative-worker/profile.json")
result = read(D / "worker-cumulative/compatible.json")
assert (
    result["meal_fault_reproduced"]
    and result["meal_repair_executed"]
    and result["heldout_native_terminal_and_close"]
)
assert result["archive_sha256"] == profile["archive_sha256"]
assert profile["release"] == read(D / "candidate-tp-recovery/profile.json")["release"]
assert (
    sha256((D / "candidate-cumulative-worker/profile.tgz").read_bytes()).hexdigest()
    == profile["archive_sha256"]
)
keys = (
    "release",
    "archive_sha256",
    "training_worker",
    "evaluation_worker",
    "prior_archive_sha256",
    "approval_sha256",
    "recipes",
)
marker = dict(utc=utc(), **{key: profile[key] for key in keys})
for lane in ("small", "gpt"):
    stage = folder(lane)
    assert not (stage / "started.json").exists() and not any(stage.glob("stage-*.json"))
    previous = production_profile(lane)
    assert read(previous / "profile.json")["archive_sha256"] in (
        profile["prior_archive_sha256"],
        profile["archive_sha256"],
    )
    save(stage / "cumulative-worker-selected.json", marker)
    assert (
        read(production_profile(lane) / "profile.json")["archive_sha256"]
        == profile["archive_sha256"]
    )
save(
    D / "1b/cumulative-worker-pending.json",
    dict(
        **marker,
        activation="At an authenticated current saved boundary or matching failure",
        live_training_worker=read(production_profile("1b") / "profile.json")[
            "training_worker"
        ],
    ),
)
