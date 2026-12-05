"""Retain each milestone on both physical hosts and archive it using scoped grants."""

import argparse, fcntl, gzip, importlib.util, json, os, shlex, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from controller import (
    BASE,
    D,
    END,
    R,
    production_profile,
    reused_pair,
    folder,
    pair,
    put,
    read,
    remote,
    save,
    sha,
    ssh,
    utc,
)

PYTHON = "/srv/distillation/trainer/.venv/bin/python"


def proc(lane, rank, cmd, **kw):
    return subprocess.run(ssh(lane, rank) + [cmd], **kw)


def loadfile(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive(lane, step, receipts, source):
    sys.path.insert(0, str(R / "outputs/rl-deadline-dec05/private-native"))
    from archive_objects import archive_file, store

    local = folder(lane) / "custody" / str(step)
    name = receipts[0]["endpoint"]
    tag = receipts[0]["tag"]
    assert (
        store.bucket == "henryac/runstore-a782c1d4"
        and store.api.bucket_info(store.bucket).private
    )
    prefix = f"rl-native-dec05/{name}/step-{step:03}/{tag}/"

    def guest(rank):
        receipt = receipts[rank]
        base = receipt["retained"]
        rows = []

        def move(item):
            file, identity = item
            key = prefix + f"host-{rank}/zero-shards/" + tag + "/" + file
            path = local / f"objects-{rank}" / (file + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                item = read(path)
                if (item["path"], item["bytes"], item["sha256"]) != (
                    key,
                    identity["bytes"],
                    identity["sha256"],
                ):
                    raise ValueError("Prior object verification mismatch")
                return item
            result = archive_file(
                lambda cmd, **kw: proc(lane, rank, cmd, **kw),
                PYTHON,
                base + "/zero-shards/" + tag + "/" + file,
                key,
                identity,
            )
            save(path, result)
            return result

        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(move, sorted(receipt["files"].items())))
        owner = remote(lane, rank, "cat " + shlex.quote(base + "/.zero3-run.json"))
        assert sha(owner) == receipt["owner_sha256"]
        store.checked_upload([(owner, prefix + f"host-{rank}/.zero3-run.json")])
        return rows

    inventory = pair(guest)
    state = json.loads(source)
    assert set(row["path"].split("/")[-1] for host in inventory for row in host) == set(
        state["checkpoint_files"]
    )
    manifest = dict(
        time=utc(),
        private_bucket=store.bucket,
        prefix=prefix,
        endpoint=name,
        step=step,
        tag=tag,
        pointer_sha256=sha(source),
        release=state["contract"]["rl_release"],
        logical_world=16,
        ranks_per_host=8,
        host_files=inventory,
        owner_sha256=[r["owner_sha256"] for r in receipts],
        restore="Place host-i/zero-shards and its owner marker at the original logical host root. Place resume-zero3.json on rank zero. Use the pinned trainer, YAML and authenticated parent in the same paths.",
    )
    store.checked_upload(
        [
            (source, prefix + "resume-zero3.json"),
            (json.dumps(manifest, sort_keys=True).encode(), prefix + "manifest.json"),
        ]
    )
    save(folder(lane) / f"private-native-{step}.json", manifest)


def publish_portable(lane, step, receipt):
    import yaml
    from genealogy_artifacts.checkpoint_hub import publish, public_release

    sys.path.insert(0, str(R / "outputs/apertus-prod-dec04"))
    import store

    sys.path.insert(0, str(R / "outputs/sft-mfu-dec04/deadline/pair"))
    from observe import validate_inventory

    name = receipt["endpoint"]
    rel = (
        "envscaler" if step == 16 else "intermediate-checkpoints/envscaler/step-000008"
    )
    fp = receipt["portable"][rel]
    dest = f"{BASE}/payloads/{name}/{step}"
    local = folder(lane) / "custody" / str(step)
    remote(
        lane,
        0,
        shlex.join(
            [
                "env",
                "CUDA_VISIBLE_DEVICES=",
                "PYTHONPATH=" + BASE + "/job/runtime",
                PYTHON,
                BASE + "/control/node_payload.py",
                "prepare",
                name,
                str(step),
            ]
        ),
        timeout=3000,
    )
    for file in ("inventory.json", "native-restore.json.gz"):
        (local / file).write_bytes(
            remote(lane, 0, "cat " + shlex.quote(dest + "/" + file), timeout=240)
        )
    inv = read(local / "inventory.json")
    restore = local / "native-restore.json.gz"
    selected = read(folder(lane) / "selection.json")
    assert (
        inv["endpoint"],
        inv["parent"],
        inv["stage"],
        inv["fingerprint"],
        inv["step"],
        inv["recipe_sha256"],
        inv["restore_sha256"],
    ) == (
        name,
        selected["fingerprint"],
        rel,
        fp,
        step,
        read(production_profile(lane) / "profile.json")["recipes"][name],
        sha(restore.read_bytes()),
    )
    schema = read(D / "custody/31b-schema.json")
    validate_inventory(
        inv,
        json.loads(gzip.decompress(restore.read_bytes())),
        {k: tuple(v) for k, v in schema.items()},
    )
    policy = yaml.safe_load((R / "configs/distillation/common.yaml").read_bytes())[
        "checkpoint_release"
    ]
    assert (
        public_release(policy, "gemma4")
        and store.api.whoami()["name"] == policy["namespace"]
        and store.api.bucket_info(store.bucket).private
    )
    prefix = f"gemma-rl-dec05/{fp}/"
    store.checked_upload(
        [
            (str(local / "inventory.json"), prefix + "inventory.json"),
            (str(restore), prefix + restore.name),
        ]
    )
    sender = loadfile(
        "gemma31_signed_uploader",
        R / "outputs/fullweight-sft-dec03/launch-77d3be87/direct-stage-publisher.py",
    )
    cmd = shlex.join(
        [PYTHON, BASE + "/control/node_payload.py", "transfer", name, str(step)]
    )
    sender.remote = lambda _, **kw: proc(
        lane, 0, "env PYTHONPATH=" + BASE + "/job/runtime " + cmd, check=True, **kw
    )
    scratch = local / "scratch"
    scratch.mkdir(exist_ok=True)
    result = publish(
        store.api,
        D / "publication-registry",
        scratch,
        policy["namespace"],
        [inv["recipe"], rel],
        fp,
        None,
        True,
        remote_weights=sender.RemoteWeights(rel, inv["files"]),
    )
    expected = {f["name"]: f["sha256"] for f in inv["files"]}
    assert (
        result["public"]
        and set(result["files"]) == set(expected) | {"LICENSE"}
        and all(result["files"][k] == v for k, v in expected.items())
    )
    verified = dict(
        time=utc(),
        endpoint=name,
        step=step,
        repo=result["repo"],
        revision=result["commit"],
        fingerprint=fp,
        files=len(expected),
        private_maps=prefix,
    )
    store.checked_upload([(json.dumps(verified).encode(), prefix + "custody.json")])
    save(folder(lane) / f"published-{step}.json", verified)


def capture(lane, step, source):
    local = folder(lane) / "custody" / str(step)
    local.mkdir(parents=True, exist_ok=True)
    state = json.loads(source)
    name = read(folder(lane) / "selection.json")["endpoint"]
    remote_ptr = BASE + "/control/capture-" + sha(source) + ".json"
    portable = (state.get("stage") == 1 and step == 16) or (
        step == 8
        and "intermediate-checkpoints/envscaler/step-000008"
        in state["report"].get("intermediate_exports", {})
    )
    target = local / "native-pointer.json"
    if not target.exists():
        target.write_bytes(source)
    native_report = folder(lane) / f"native-{step}.json"
    if not native_report.exists():

        def check(rank):
            put(lane, rank, remote_ptr, source)
            cmd = shlex.join(
                [PYTHON, BASE + "/control/retain.py", str(rank), str(step), remote_ptr]
            )
            return json.loads(remote(lane, rank, cmd, timeout=3600))

        hosts = pair(check)
        assert {v["pointer_sha256"] for v in hosts} == {sha(source)} and sum(
            v["native_files"] for v in hosts
        ) == 48
        save(native_report, dict(time=utc(), step=step, hosts=hosts))
    if not (folder(lane) / f"private-native-{step}.json").exists():
        start_async(lane, step, "archive")
    carrier = folder(lane) / f"portable-{step}.json"
    if portable and not carrier.exists():
        put(lane, 0, remote_ptr, source)
        cmd = shlex.join(
            [
                PYTHON,
                BASE + "/control/retain.py",
                "0",
                str(step),
                remote_ptr,
                "portable",
            ]
        )
        receipt = json.loads(remote(lane, 0, cmd, timeout=3600))
        save(carrier, receipt)
        (local / "portable-pointer.json").write_bytes(source)
    if carrier.exists() and not (folder(lane) / f"published-{step}.json").exists():
        start_async(lane, step, "publish")


def start_async(lane, step, operation):
    unit = f"genealogy31-{lane}-{step}-{operation}-dec05"
    if (
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode
        == 0
    ):
        return
    retry = folder(lane) / f"{operation}-{step}-attempt.json"
    if retry.exists() and time.time() - retry.stat().st_mtime < 900:
        return
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            "--unit=" + unit,
            str(R / ".venv/bin/python"),
            str(Path(__file__).resolve()),
            lane,
            operation,
            "--step",
            str(step),
        ],
        check=True,
    )
    save(retry, {"as_of": utc(), "unit": unit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("small", "1b", "gpt"))
    parser.add_argument("action", choices=("watch", "archive", "publish"))
    parser.add_argument("--step", type=int, choices=(8, 16))
    a = parser.parse_args()
    os.umask(0o077)
    loc = folder(a.lane)
    if a.action != "watch":
        try:
            if a.action == "archive":
                archive(
                    a.lane,
                    a.step,
                    read(loc / f"native-{a.step}.json")["hosts"],
                    (
                        loc / "custody" / str(a.step) / "native-pointer.json"
                    ).read_bytes(),
                )
            else:
                publish_portable(a.lane, a.step, read(loc / f"portable-{a.step}.json"))
        except Exception as exc:
            save(
                loc / f"{a.action}-{a.step}-pending.json",
                dict(
                    time=utc(),
                    exception=type(exc).__name__,
                    status=getattr(getattr(exc, "response", None), "status_code", None),
                ),
            )
            raise SystemExit(1)
        return
    with (loc / "custody.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cutoff = reused_pair.guest_cutoff() if a.lane == "gpt" else END
        while time.time() < cutoff:
            try:
                progress = (
                    read(loc / "progress.json")
                    if (loc / "progress.json").exists()
                    else {}
                )
                for step in (8, 16):
                    if (loc / f"native-{step}.json").exists() and not (
                        loc / f"private-native-{step}.json"
                    ).exists():
                        start_async(a.lane, step, "archive")
                    if (loc / f"portable-{step}.json").exists() and not (
                        loc / f"published-{step}.json"
                    ).exists():
                        start_async(a.lane, step, "publish")
                cursor = progress.get("committed_updates")
                if cursor in (8, 16) and not (loc / f"portable-{cursor}.json").exists():
                    name = progress["parent"]["endpoint"]
                    source = remote(
                        a.lane,
                        0,
                        "cat "
                        + shlex.quote(
                            BASE + "/store/runs/" + name + "/resume-zero3.json"
                        ),
                    )
                    st = json.loads(source)
                    actual = len(st["report"]["stages"]["envscaler"]["steps"])
                    if actual == cursor:
                        capture(a.lane, cursor, source)
            except Exception as exc:
                save(
                    loc / "custody-pending.json",
                    dict(
                        time=utc(), exception=type(exc).__name__, message=str(exc)[:400]
                    ),
                )
            time.sleep(15 if (loc / "started.json").exists() else 45)


if __name__ == "__main__":
    main()
