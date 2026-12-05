"""Install a checked protocol transition on a stopped Richmond trainer, retaining the prior metadata."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path("/srv/gemma31-rl")
q = root / "qualification-tp-recovery"
next_dir = q / "next"
backup = q / "before-draw2-recovery"
ctl = root / "control"
rank = int(sys.argv[1])
stage = "gemma-31b-large-250m-each"
out = root / "store/runs" / (stage if rank == 0 else stage + ".zero3-host-1")
spec = json.loads((next_dir/"transition.json").read_bytes())
os.umask(0o077)
backup.mkdir(mode=0o700,exist_ok=True)

def checksum(path):
    return sha256(path.read_bytes()).hexdigest()

def transition(path, src, old_sha):
    new_sha = checksum(src)
    if checksum(path) == new_sha:
        return
    if checksum(path) != old_sha:
        raise ValueError(f"Unexpected source identity for {path.name}")
    old = backup / path.name
    if old.exists() and checksum(old) != old_sha:
        raise ValueError("Conflicting saved source metadata")
    shutil.copy2(path, old)
    temp = path.with_name(path.name + ".native-turn-next")
    shutil.copy2(src, temp)
    os.replace(temp, path)

for unit in ("trainer", "stage", "workers"):
    state = subprocess.check_output(["systemctl", "show", "gemma31-rl-"+unit, "-p", "ActiveState", "--value"], text=True).strip()
    assert state in {"inactive","failed"}, (unit,state)
assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip()
candidate = next_dir/"profile" if (next_dir/"profile").is_dir() else ctl/"profile"
new_release=json.loads((candidate/"release.json").read_bytes())["release"]
assert spec["candidate_release"] == new_release
assert checksum(next_dir/"profile.tgz") == spec["archive_sha256"]
subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=candidate,check=True)
files=list((out/"zero-shards"/spec["source_tag"]).rglob("*"))
shards = {p.name:p.stat().st_size for p in files if p.is_file()}
assert shards == spec["host_shard_sizes"][rank]
if rank == 0 and "original_portable" in spec:
    # The ordinary trainer checks the producer recipe at the resumed midpoint.
    # Keep the genuine prior export and let the restored policy write a new one.
    relative = "intermediate-checkpoints/envscaler/step-000008"
    assert spec["step"] == 8 and set(spec["original_portable"]) == {relative}
    working = out / relative
    previous = working.with_name(f".prior-{spec['prior_recipe']}-step-000008")
    source = previous if previous.is_dir() else working
    retained = root / "retained" / stage / "8" / relative
    metadata = json.loads((source / "export-provenance.json").read_bytes())
    assert metadata == {"fingerprint": spec["original_portable"][relative],
                        "recipe": spec["prior_recipe"], "tag": spec["source_tag"]}
    original_files = {f.relative_to(source) for f in source.rglob("*") if f.is_file()}
    retained_files = {f.relative_to(retained) for f in retained.rglob("*") if f.is_file()}
    assert original_files == retained_files and len(original_files) >= 832
    assert all((retained / f).samefile(source / f) for f in original_files)
    assert shutil.disk_usage(working.parent).free > sum(
        (source / f).stat().st_size for f in original_files)
    if source == working:
        working.rename(previous)
owner_src = next_dir / f"next-owner-{rank}.json"
transition(out/".zero3-run.json", owner_src, spec["owner_before"][rank])
if rank == 0:
    transition(out/"resume-zero3.json",next_dir/"next-native.json",spec["digest_before"])
    assert checksum(out/"resume-zero3.json") == spec["digest_after"]
if not (backup/"profile").exists():
    (ctl/"profile").rename(backup/"profile")
if not (ctl/"profile").exists():
    os.rename(next_dir/"profile",ctl/"profile")
if not (backup/"profile.tgz").exists():
    (ctl/"profile.tgz").rename(backup/"profile.tgz")
if not (ctl/"profile.tgz").exists():
    shutil.copy2(next_dir/"profile.tgz", ctl/"profile.tgz")
assert checksum(ctl/"profile.tgz") == spec["archive_sha256"]
for name in ("stage.ready","stage.exit","trainer.log","stage.log","template.verified.json","workers.verified.json"):
    p=root/"logs"/name
    if p.exists() and not (backup/name).exists():
        p.rename(backup/name)
print(json.dumps(dict(host_rank=rank,tag=spec["source_tag"],retained_shards=len(shards),owner=checksum(out/".zero3-run.json"),release=new_release)))
