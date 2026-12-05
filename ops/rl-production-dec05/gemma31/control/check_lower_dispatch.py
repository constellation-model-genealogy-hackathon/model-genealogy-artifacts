"""Exercise dependent elections, immutable records and gated host reuse with isolated receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

from lower_parents import NAMES, select
from fleet import save
import reused_pair
from update_timing import write_first_updates


def checks(root):
    custody, readers, output = (root / s for s in ("custody", "readers", "out"))
    for path in (custody, readers, output):
        path.mkdir()
    names = list(NAMES)
    bindings = {
        "parents": [
            {"id": n, "terminal_updates": NAMES[n][0], "execution_recipe": "5" * 64}
            for n in names
        ]
    }

    def choose(lane):
        return select(lane, output, custody, readers, bindings)

    assert choose("gpt") is None and choose("small") is None
    for i, (lane, event) in enumerate((("small", "first"), ("gpt", "other"))):
        name, fp, ptr = names[i], str(i + 1) * 64, str(i + 3) * 64
        steps, targets = NAMES[name]
        row = dict(
            name=name,
            steps=steps,
            supervised=targets,
            fingerprint=fp,
            recipe="5" * 64,
            private_pointer_sha256=ptr,
        )
        save(custody / (event + "-lower-rl-parent.json"), row)
        assert choose(lane) is None
        save(
            custody / name / "richmond-readback.json",
            dict(
                fingerprint=fp,
                pointer_sha256=ptr,
                verified_steps=steps,
                supervised=targets,
                weight_files_read=832,
                weight_bytes_read=61_394_787_376,
                sidecars_read=8,
            ),
        )
        assert choose(lane) is None
        save(
            readers / (name + "-reader.json"),
            dict(
                relative=name,
                fingerprint=fp,
                pointer_sha256=ptr,
                weight_files=832,
                weight_bytes=61_394_787_376,
                source_readback_verified=True,
            ),
        )
        assert choose(lane)["endpoint"] == name
    assert choose("gpt")["endpoint"] != choose("small")["endpoint"]
    src = custody / "other-lower-rl-parent.json"
    row = json.loads(src.read_bytes())
    row["fingerprint"] = "a" * 64
    save(src, row)
    try:
        choose("gpt")
    except ValueError:
        pass
    else:
        raise AssertionError("mutated election accepted")

    reused_pair.HANDOFF = root / "gpt-handoff"
    assert reused_pair.release() is None
    ids = [h[0] for h in reused_pair.HOSTS]
    stub = dict(
        scope="gemma31-rl",
        instances=ids,
        idle=[
            dict(
                instance=h[0],
                ip=h[2],
                gpu_processes=0,
                gpu_uuids=[f"GPU-{i}-{j}" for j in range(8)],
                unit={
                    "ActiveState": "inactive",
                    "Result": "success",
                    "ExecMainStatus": "0",
                },
            )
            for i, h in enumerate(reused_pair.HOSTS)
        ],
        checkpoints={
            str(s): {"native": "7" * 64, "portable": "8" * 64} for s in (8, 16)
        },
        evaluations={
            p: {"count": 299, "sha256": "9" * 64} for p in ("initial", "final")
        },
    )
    for change in (
        {"idle": stub["idle"][:1]},
        {"instances": list(reversed(ids))},
        {
            "evaluations": {
                **stub["evaluations"],
                "final": {"count": 298, "sha256": "9" * 64},
            }
        },
    ):
        save(reused_pair.HANDOFF / "released.json", dict(stub, **change))
        try:
            reused_pair.release()
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete or misplaced GPT handoff accepted")
    save(reused_pair.HANDOFF / "released.json", stub)
    assert reused_pair.release()["instances"] == ids

    sources = {"rl": {"episodes": 256, "prompt_groups": 32, "generated_tokens": 30450}}
    update = dict(
        step=1,
        policy_updates=1,
        generation_seconds=500.0,
        backward_seconds=420.0,
        optimizer_seconds=5.0,
        step_seconds_before_checkpoint=930.0,
        sources=sources,
        generated_actions=30450,
        update_tokens=108001,
        loss=[0.1],
        grad_norm=[0.2],
    )
    progress = dict(
        parent={"fingerprint": "a" * 64},
        instances=ids,
        selected_profile={"commit": "0" * 40},
        as_of="fixture",
        updates=[update],
    )
    write_first_updates(output, progress)
    write_first_updates(output, dict(progress, updates=[update, dict(update, step=2)]))
    timing = json.loads((output / "first-two-updates.json").read_bytes())
    assert (
        len(timing["updates"]) == 2
        and timing["updates"][1]["other_wall_seconds"] == 5.0
    )
    return {
        "distinct_election": True,
        "mutated_election_rejected": True,
        "partial_reader_waits": True,
        "missing_or_incomplete_donor_handoff_rejected": True,
        "two_phase_rows_verified": True,
    }


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(json.dumps(checks(Path(temp)), sort_keys=True))
