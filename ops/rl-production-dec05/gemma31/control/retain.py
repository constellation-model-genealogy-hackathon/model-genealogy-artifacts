"""Link and verify this host's 24 native ZeRO/RNG files before checkpoint rotation."""

from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, re, sys, shutil
from pathlib import Path

D = Path("/srv/gemma31-rl")
job = D / "job"
sys.path.insert(0, str(job / "runtime"))
from contextlib import redirect_stdout

with redirect_stdout(sys.stderr):
    from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
    from genealogy_artifacts.posttrain_zero3 import (
        verify_checkpoint_file,
        export_fingerprint,
    )


def encoded(x):
    return (json.dumps(x, sort_keys=True, indent=2) + "\n").encode()


def file_copy(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting retained receipt {path}")
    else:
        p = path.with_suffix("." + str(os.getpid()) + ".next")
        p.write_bytes(data)
        try:
            os.link(p, path)
        finally:
            p.unlink()


def retain(rank, step, pointer, portable, pin_only=False, export_proof=False):
    spec = json.loads((D / "control/selection.json").read_bytes())
    name = spec["endpoint"]
    raw = pointer.read_bytes()
    state = json.loads(raw)
    tag = state["tag"]
    out = D / "store/runs" / name
    host = out if not rank else out.with_name(name + ".zero3-host-1")
    stage = state["stage"]
    cursor = len(state["report"]["stages"]["envscaler"]["steps"])
    if (
        cursor != step
        or step not in {8, 16}
        or stage not in {0, 1}
        or not re.fullmatch(r"step-[a-f0-9]{32}", tag)
    ):
        raise ValueError("Unexpected native boundary")
    contract = state["contract"]
    cfg = read_posttrain_recipe(job / "recipes" / (name + ".yaml"))
    if (
        contract["recipe"] != cfg.digest
        or contract["rl_release"]
        != json.loads((job / "release.json").read_bytes())["release"]
        or (
            contract["world_size"],
            contract["ranks_per_host"],
            contract["node_local_output"],
        )
        != (16, 8, True)
    ):
        raise ValueError("Checkpoint contract differs from the assigned pair")
    owner = (host / ".zero3-run.json").read_bytes()
    if json.loads(owner)["recipe"] != cfg.digest:
        raise ValueError("Owner mismatch")
    all_files = state["checkpoint_files"]
    by_host = state["checkpoint_files_by_host"]
    expected = {
        f"{prefix}{r}{suffix}"
        for r in range(rank * 8, (rank + 1) * 8)
        for prefix, suffix in [
            ("rng-", ".pt"),
            ("bf16_zero_pp_rank_", "_mp_rank_00_optim_states.pt"),
            ("zero_pp_rank_", "_mp_rank_00_model_states.pt"),
        ]
    }
    if len(by_host) != 2 or len(all_files) != 48 or set(by_host[rank]) != expected:
        raise ValueError("Incomplete native inventory")
    dest = D / "retained" / name / str(step)
    folder = dest / "zero-shards" / tag
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)

    def link(old, new):
        if new.exists():
            if not new.samefile(old):
                raise ValueError(f"Conflicting retained file {new.name}")
        else:
            os.link(old, new)

    for fn in expected:
        old, kept = host / "zero-shards" / tag / fn, folder / fn
        if not old.exists() and kept.is_file() and not kept.is_symlink():
            if kept.stat().st_size != all_files[fn]["bytes"]:
                raise ValueError(f"Retained native file differs after rotation: {fn}")
        else:
            link(old, kept)

    def check(fn):
        verify_checkpoint_file(folder / fn, all_files[fn], verify_digest=True)

    # A portable pointer for the same generation adds the export fingerprint.
    # Reuse the earlier full native SHA pass only while every pinned inode
    # and its metadata still match. Rotation or mutation triggers a fresh pass.
    def file_stats():
        stamps = {}
        for fn in sorted(expected):
            s = (folder / fn).stat()
            stamps[fn] = [s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns]
        return stamps

    proof_path = dest / (tag + "-native-byte-proof.json")
    proof = None
    if export_proof:
        if (rank, step, pin_only) != (0, 8, False):
            raise ValueError(
                "Midpoint native proof requires the export owner's full inventory"
            )
        proof = dict(
            tag=tag,
            rank=rank,
            endpoint=name,
            owner_sha256=hashlib.sha256(owner).hexdigest(),
            files={k: all_files[k] for k in sorted(expected)},
            stats=file_stats(),
        )
    reused = bool(
        portable
        and proof is not None
        and proof_path.is_file()
        and json.loads(proof_path.read_bytes()) == proof
    )
    if pin_only:
        if any(
            (folder / fn).stat().st_size != all_files[fn]["bytes"] for fn in expected
        ):
            raise ValueError("Linked native size differs from the committed pointer")
    elif not reused:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(check, sorted(expected)))
        if proof is not None:
            if file_stats() != proof["stats"]:
                raise ValueError("Native source changed during full hash verification")
            tmp = proof_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(encoded(proof))
            os.replace(tmp, proof_path)
    file_copy(
        dest
        / (
            f"native-stage{stage}-step{state['step']}-{hashlib.sha256(raw).hexdigest()}.json"
        ),
        raw,
    )
    file_copy(dest / ".zero3-run.json", owner)
    receipt = dict(
        rank=rank,
        endpoint=name,
        step=step,
        tag=tag,
        native_files=len(expected),
        native_bytes=sum(all_files[k]["bytes"] for k in expected),
        pointer_sha256=hashlib.sha256(raw).hexdigest(),
        owner_sha256=hashlib.sha256(owner).hexdigest(),
        all_bytes_rehashed=not pin_only,
        retained=str(dest),
        files={k: all_files[k] for k in sorted(expected)},
    )
    if portable:
        if rank != 0:
            raise ValueError("Portable export is owned by rank zero")
        rel = (
            "envscaler"
            if step == 16
            else "intermediate-checkpoints/envscaler/step-000008"
        )
        src = out / rel
        metadata = json.loads((src / "export-provenance.json").read_bytes())
        if metadata.get("recipe") != cfg.digest or (
            step == 8 and metadata.get("tag") != tag
        ):
            raise ValueError("Portable provenance mismatch")
        fp = export_fingerprint(src)
        exported = (
            state.get("exports", {})
            if step == 16
            else state["report"].get("intermediate_exports", {})
        )
        if metadata["fingerprint"] != fp or exported.get(rel) != fp:
            raise ValueError("Portable fingerprint mismatch")
        for f in src.rglob("*"):
            if f.is_symlink():
                raise ValueError("Unexpected linked export")
            dst = dest / rel / f.relative_to(src)
            if f.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif f.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                link(f, dst)
        receipt["portable"] = {rel: fp}
        receipt["stage_complete"] = stage == 1
        receipt["completed_updates"] = step
        if proof is not None and file_stats() != proof["stats"]:
            raise ValueError("Native source changed during portable retention")
        file_copy(dest / "verified.json", encoded(receipt))
        file_copy(dest / "resume-zero3.json", raw)
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    mode = sys.argv[4] if len(sys.argv) == 5 else "verify"
    if mode not in (
        "verify",
        "pin",
        "portable",
        "verify-for-export",
        "portable-from-verified",
    ):
        raise ValueError("Unknown custody operation")
    print(
        json.dumps(
            retain(
                int(sys.argv[1]),
                int(sys.argv[2]),
                Path(sys.argv[3]),
                mode in ("portable", "portable-from-verified"),
                mode == "pin",
                mode in ("verify-for-export", "portable-from-verified"),
            )
        )
    )
