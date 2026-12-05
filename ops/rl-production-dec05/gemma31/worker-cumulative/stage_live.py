"""Stage this archive separately on both live 1B hosts and attest their current five workers."""

from controller import BASE, D, SPECS, pair, put, read, remote, save, utc
import json
import shlex

q = D / "worker-cumulative"
p = D / "candidate-cumulative-worker"
meta = read(p / "profile.json")
endpoint = "gemma-31b-large-250m-each"
pending = BASE + "/worker-cumulative/" + meta["archive_sha256"]
old = read(D / "candidate-tp-recovery/profile.json")
expected = [old["training_worker"]] * 4 + [old["evaluation_worker"]]


def stage(rank):
    remote("1b", rank, "umask 077 && mkdir -p " + shlex.quote(pending))
    put("1b", rank, pending + "/profile.tgz", (p / "profile.tgz").read_bytes())
    cmd = f"""set -eu
umask 077
cd {pending}
echo '{meta["archive_sha256"]}  profile.tgz' | sha256sum --quiet -c -
tar xzf profile.tgz
sha256sum --quiet -c SHA256SUMS
cd {BASE}/job
/usr/bin/python3 -c 'import workers,json; print(json.dumps(workers.check(18869,False)))'
systemctl is-active gemma31-rl-trainer
"""
    out = remote("1b", rank, cmd, timeout=90).splitlines()
    checks = json.loads(out[0])
    assert sorted(x["worker_sha256"] for x in checks["workers"]) == sorted(expected)
    assert out[-1] == b"active"
    return dict(
        rank=rank,
        instance=SPECS["1b"][rank],
        active_native=checks,
        trainer="active",
        pending_archive_path=pending,
        verified_candidate_sha256=meta["archive_sha256"],
    )


rows = pair(stage)
save(
    q / "1b-staged-inactive.json",
    dict(
        utc=utc(),
        hosts=rows,
        release=meta["release"],
        pending_worker=meta["training_worker"],
        active_training_worker=old["training_worker"],
        unchanged_evaluation_worker=meta["evaluation_worker"],
        proposed_boundary="authenticated saved update or matching production failure",
    ),
)
