"""Remove only this CPU job's disposable directory after independently retained publications."""

import json
from pathlib import Path
import shlex
import subprocess
import time
from engaging import D, HERE, SSH, read, save


def main():
    job = read(HERE / "allocation.json")["job"]
    host = (
        read(HERE / "bootstrap-sent.json")["host"].split(".")[0].removeprefix("orcd-")
    )
    if not job.isdecimal() or host not in {"dtn001", "dtn002"}:
        raise ValueError("Unexpected transfer allocation")
    pubs = {}
    for lane in ("gpt", "1b"):
        rec = read(D / lane / "published-16-weights.json")
        if not rec["anonymous_verified"] or not rec["private_map_verified"]:
            raise ValueError("Custody not complete")
        pubs[lane] = rec["fingerprint"]
    code = """
import json, os, shutil, stat, sys
from pathlib import Path
root=Path('/tmp')/('gemma31-rl-native16-'+sys.argv[1])
expected=json.loads(sys.argv[2])
if root.exists():
    meta=root.lstat()
    assert stat.S_ISDIR(meta.st_mode) and meta.st_uid==os.getuid() and stat.S_IMODE(meta.st_mode)==0o700
    assert (root/'sources-complete').is_file()
    for lane,fp in expected.items():
        work=root/lane/'work'
        assert json.loads((work/'published-and-retained.json').read_bytes())['fingerprint']==fp
        assert not list((work/'weights').glob('*.safetensors'))
    shutil.rmtree(root)
assert not root.exists()
print('verified absence')
"""
    args = [
        "srun",
        "--partition=mit_data_transfer",
        "--nodelist=" + host,
        "--ntasks=1",
        "--nodes=1",
        "--cpus-per-task=1",
        "--mem=128M",
        "--time=00:03:00",
        "--job-name=gemma31-cpu-custody-cleanup",
        "python3",
        "-c",
        code,
        job,
        json.dumps(pubs),
    ]
    result = subprocess.run(
        SSH + [shlex.join(args)], check=True, timeout=160, capture_output=True
    )
    assert result.stdout.strip() == b"verified absence"
    save(
        HERE / "temporary-data-removed.json",
        dict(
            time=time.time(),
            job=job,
            host=host,
            restoration_maps_and_public_weights_retained=pubs,
            original_job_temp_directory_absent=True,
        ),
    )


if __name__ == "__main__":
    main()
