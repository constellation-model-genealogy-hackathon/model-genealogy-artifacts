#!/bin/bash
set -eu
umask 077
root="/tmp/gemma31-rl-native16-${SLURM_JOB_ID}"
mkdir -m 0700 "$root"
cd "$root"
exec >> activity.log 2>&1
for round in $(seq 1 180); do
    test -f bootstrap.ready && break
    sleep 2
done
test -f bootstrap.ready
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root"
py="$HOME/orcd/pool/nano-gpt-pr1435-b8/.venv/bin/python"
for lane in gpt 1b; do
    for attempt in 1 2 3; do
        if "$py" -u recover.py "$lane"; then
            break
        fi
        date -u +%FT%TZ > "failed-$lane-$attempt"
        for round in $(seq 1 240); do
            test -f "retry-$lane-$attempt" && break
            sleep 5
        done
        test -f "retry-$lane-$attempt"
    done
    test -f "$lane/work/verified.json"
    while ! test -f "$lane/work/published-and-retained.json"; do sleep 4; done
    "$py" - "$lane" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])/'work'
proof=json.loads((out/'verified.json').read_bytes())
received=json.loads((out/'published-and-retained.json').read_bytes())
assert proof['fingerprint']==received['fingerprint'] and received['anonymous_verified'] and received['private_map_verified']
for r in json.loads((out/'inventory.json').read_bytes())['files']:
    p=out/'weights'/r['name']
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==r['size']
    p.unlink()
PY
done
date -u +%FT%TZ > sources-complete
