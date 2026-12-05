"""Install on the two unstarted 200M guests, then release their existing sole launcher."""

import json
import subprocess
import time

from controller import BASE, D, SPECS, folder, pair, put, read, remote, save, sha, utc

q = D / "future-heldout"
lane = "small"
loc = folder(lane)
profile = D / "candidate-skip-heldout"
target = read(profile / "profile.json")
authority = read(D.parent / "rl-deadline-dec05/future-heldout-policy.json")
assert any(
    row["parent_run"] == "gemma-31b-large-50m-each" and row["mode"] == "future_launch"
    for row in authority["endpoints"]
)
assert not (loc / "started.json").exists() and (loc / "hold-first-launch.json").exists()
data = (profile / "profile.tgz").read_bytes()
assert sha(data) == target["archive_sha256"]


def prestage(rank):
    put(lane, rank, BASE + "/control/future-heldout-profile.tgz", data)
    put(
        lane,
        rank,
        BASE + "/control/train-future.sh",
        (D / "control/train.sh").read_bytes(),
    )
    put(
        lane,
        rank,
        BASE + "/control/install-fresh-heldout.py",
        (q / "install_fresh.py").read_bytes(),
    )
    remote(
        lane,
        rank,
        "cd "
        + BASE
        + "/control && umask 077 && mkdir -p future-heldout-profile && tar xzf future-heldout-profile.tgz -C future-heldout-profile && cd future-heldout-profile && sha256sum --quiet -c SHA256SUMS",
    )


pair(prestage)
deadline = time.monotonic() + 600
while not (q / "verified.json").exists() or not all(
    r["stage"]
    and r["units"]["stage"]["SubState"] == "exited"
    and r["units"]["stage"]["ExecMainStatus"] == "0"
    for r in read(loc / "progress.json")["hosts"]
):
    if time.monotonic() > deadline or (loc / "started.json").exists():
        raise RuntimeError("Missing fresh-admission prerequisites")
    time.sleep(2)
assert read(q / "verified.json")["candidate_evaluator_calls"] == 0


def install(rank):
    raw = remote(
        lane,
        rank,
        f"cd {BASE} && python3 control/install-fresh-heldout.py {target['prior_release']} {target['archive_sha256']} {target['release']} {rank}",
        timeout=180,
    )
    result = json.loads(raw.splitlines()[-1])
    assert (
        result["release"] == target["release"]
        and result["parent"] == read(loc / "selection.json")["fingerprint"]
        and result["trainer"] == "not-found"
    )
    save(
        q / f"small-receiver-{rank}.json",
        dict(**result, utc=utc(), instance=SPECS[lane][rank]),
    )
    return result


records = pair(install)
assert records[0]["normalized_recipe"] == records[1]["normalized_recipe"]
for rank in (0, 1):
    marker = loc / f"bootstrap-{rank}.json"
    before = read(marker)
    assert before["profile"] in (
        target["prior_archive_sha256"],
        target["archive_sha256"],
    )
    save(
        marker,
        {
            **before,
            "utc": utc(),
            "prior_profile": target["prior_archive_sha256"],
            "profile": target["archive_sha256"],
        },
    )
decision = {
    k: target[k]
    for k in (
        "release",
        "archive_sha256",
        "evaluation_policy_sha256",
        "heldout_evaluations",
    )
}
save(loc / "skip-heldout-selected.json", dict(utc=utc(), hosts=records, **decision))
assert not (loc / "started.json").exists()
(loc / "hold-first-launch.json").rename(q / "small-gate-released.json")
subprocess.run(
    ["systemctl", "--user", "restart", "genealogy31-small-controller-dec05"], check=True
)
