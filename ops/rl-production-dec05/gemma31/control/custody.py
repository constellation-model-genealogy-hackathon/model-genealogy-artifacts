"""Retain each milestone on both physical hosts and archive it using scoped grants."""

import argparse, fcntl, gzip, importlib.util, json, os, shlex, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor, wait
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
    import httpx

    sys.path.insert(0, str(R / "outputs/rl-deadline-dec05/private-native"))
    from archive_objects import archive_file, store
    from remote_object import execute

    local = folder(lane) / "custody" / str(step)
    name = receipts[0]["endpoint"]
    tag = receipts[0]["tag"]
    state = json.loads(source)
    if (
        store.bucket != "henryac/runstore-a782c1d4"
        or not store.api.bucket_info(store.bucket).private
        or [r["rank"] for r in receipts] != [0, 1]
        or any(
            (r["tag"], r["step"], r["endpoint"], r["pointer_sha256"])
            != (tag, step, name, sha(source))
            for r in receipts
        )
        or tag != state["tag"]
        or [set(r["files"]) for r in receipts]
        != [set(g) for g in state["checkpoint_files_by_host"]]
        or any(
            v != state["checkpoint_files"][k]
            for r in receipts
            for k, v in r["files"].items()
        )
    ):
        raise ValueError("Private archive source and native checkpoint disagree")

    prefix = f"rl-native-dec05/{name}/step-{step:03}/{tag}/"
    controls = [(source, prefix + "resume-zero3.json")]
    owners = []
    for rank, receipt in enumerate(receipts):
        path = local / f"owner-{rank}.json"
        if not path.exists():
            raw = remote(
                lane,
                rank,
                "cat " + shlex.quote(receipt["retained"] + "/.zero3-run.json"),
            )
            if sha(raw) != receipt["owner_sha256"]:
                raise ValueError("Unexpected native owner")
            write_exact(path, raw)
        raw = path.read_bytes()
        owner = json.loads(raw)
        if (
            sha(raw) != receipt["owner_sha256"]
            or owner["recipe"] != state["contract"]["recipe"]
            or owner.get("node_rank", 0) != rank
            or not owner["run_id"]
        ):
            raise ValueError("Cached owner differs from the committed checkpoint")
        owners.append(owner)
        controls.append((raw, prefix + f"host-{rank}/.zero3-run.json"))
    if owners[0]["run_id"] != owners[1]["run_id"]:
        raise ValueError("Native owners belong to different runs")
    store.checked_upload(controls)
    keep_link_time(
        local / "private-controls.json",
        dict(
            time=utc(),
            prefix=prefix,
            step=step,
            tag=tag,
            pointer_sha256=sha(source),
            owner_sha256=[sha(item[0]) for item in controls[1:]],
        ),
    )

    def independent_read(key, identity, guest):
        if (
            time.time() < END
            and not (D / "overnight" / lane / "released.json").exists()
        ):
            try:
                return guest("verify", url=store.url(key))
            except (RuntimeError, OSError, subprocess.SubprocessError):
                pass
        return execute(
            dict(
                operation="verify",
                url=store.url(key),
                bytes=identity["bytes"],
                sha256=identity["sha256"],
            )
        )

    def guest_pass(rank, commit_only):
        receipt = receipts[rank]
        expedited_upload = commit_only and (lane, step) in {("small", 8), ("1b", 16)}
        workers = 4 if expedited_upload else 2
        started = time.monotonic()
        directory = local / (
            f"linked-objects-{rank}" if commit_only else f"objects-{rank}"
        )
        directory.mkdir(parents=True, exist_ok=True)

        def move(item):
            filename, identity = item
            key = prefix + f"host-{rank}/zero-shards/{tag}/{filename}"
            path = directory / (filename + ".json")
            if path.exists():
                row = read(path)
            else:
                attempts = 3 if expedited_upload else 1
                for attempt in range(attempts):
                    try:
                        row = archive_file(
                            lambda cmd, **kw: proc(lane, rank, cmd, **kw),
                            PYTHON,
                            receipt["retained"] + f"/zero-shards/{tag}/{filename}",
                            key,
                            identity,
                            commit_only=commit_only,
                            independent_reader=None
                            if commit_only
                            else independent_read,
                        )
                        break
                    except (
                        OSError,
                        RuntimeError,
                        subprocess.SubprocessError,
                        httpx.HTTPError,
                    ) as exc:
                        if (
                            isinstance(exc, httpx.HTTPStatusError)
                            and exc.response.status_code < 500
                            and exc.response.status_code != 429
                        ):
                            raise
                        if attempt + 1 == attempts:
                            raise
                        time.sleep(2**attempt)
            if (row["path"], row["bytes"]) != (key, identity["bytes"]) or not row[
                "xet_hash"
            ]:
                raise ValueError("Private object identity mismatch")
            if not commit_only:
                committed = read(
                    local / f"linked-objects-{rank}" / (filename + ".json")
                )
                if (row["sha256"], row["xet_hash"]) != (
                    identity["sha256"],
                    committed["xet_hash"],
                ):
                    raise ValueError(
                        "Readback differs from the saved object and source"
                    )
            if not path.exists():
                save(path, row)
            return row

        with ThreadPoolExecutor(workers) as pool:
            entries = sorted(
                receipt["files"].items(), key=lambda kv: (-kv[1]["bytes"], kv[0])
            )
            rows = list(pool.map(move, entries))
        if commit_only and len(rows) == 24:
            keep_link_time(
                local / f"host-{rank}-linked.json",
                dict(
                    time=utc(),
                    rank=rank,
                    tag=tag,
                    step=step,
                    endpoint=name,
                    owner_sha256=receipt["owner_sha256"],
                    pointer_sha256=sha(source),
                    files=len(rows),
                    bytes=sum(r["bytes"] for r in rows),
                    source_upload_workers=workers,
                    pass_seconds=time.monotonic() - started,
                ),
            )
        return rows

    linked = pair(lambda rank: guest_pass(rank, True))
    if [len(h) for h in linked] != [24, 24]:
        raise ValueError("Incomplete linked native generation")
    keep_link_time(
        local / "private-linked.json",
        dict(
            time=utc(),
            prefix=prefix,
            step=step,
            tag=tag,
            pointer_sha256=sha(source),
            host_files=linked,
            independent_readback="pending",
        ),
    )
    inventory = pair(lambda rank: guest_pass(rank, False))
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
        restore="Place host-i/zero-shards and its owner marker at the original logical host root. "
        "Place resume-zero3.json on rank zero. Use the pinned trainer, YAML and authenticated "
        "parent in the same paths.",
    )
    store.checked_upload(
        [(json.dumps(manifest, sort_keys=True).encode(), prefix + "manifest.json")]
    )
    save(folder(lane) / f"private-native-{step}.json", manifest)


def keep_link_time(path, receipt):
    if not path.exists():
        save(path, receipt)
        return
    previous = read(path)
    for k in (
        "prefix",
        "tag",
        "step",
        "endpoint",
        "pointer_sha256",
        "owner_sha256",
        "rank",
        "files",
        "bytes",
    ):
        if previous.get(k) != receipt.get(k):
            raise ValueError("Conflicting private checkpoint link receipt")
    if "host_files" in receipt and any(
        {r["path"]: r for r in old} != {r["path"]: r for r in new}
        for old, new in zip(previous["host_files"], receipt["host_files"], strict=True)
    ):
        raise ValueError("Linked generation differs from the first complete inventory")


def write_exact(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing control file differs: " + path.name)
        return
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(raw)
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError("Conflicting control file: " + path.name)
    finally:
        temp.unlink()


def publish_portable(lane, step, receipt):
    import yaml
    from portable_map import receive_map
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
    prepare_tool = BASE + "/control/node_payload.py"
    prepare_options = []
    pointer = None
    if receipt.get("committed_producer_sha256"):
        digest = receipt["committed_producer_sha256"]
        pointer = (local / ("portable-control-" + digest + ".json")).read_bytes()
        if (
            sha(pointer) != digest
            or read(local / "private-portable-control.json")["sha256"] != digest
        ):
            raise ValueError("Private portable producer pointer changed")
        program = (D / "custody/node_payload.py").read_bytes()
        prepare_tool = BASE + "/control/node_payload-" + sha(program) + ".py"
        put(lane, 0, prepare_tool, program)
        prepare_options = [digest]

    def prepare(mode):
        args = [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "PYTHONPATH=" + BASE + "/job/runtime",
            PYTHON,
            prepare_tool,
            mode,
            name,
            str(step),
            *prepare_options,
        ]
        return remote(lane, 0, shlex.join(args), input=pointer, timeout=3000)

    if pointer is None:
        prepare("prepare")
    else:
        prefix = b"GEMMA31_MIDPOINT_MAP "
        lines = [
            line[len(prefix) :]
            for line in prepare("midpoint-map").splitlines()
            if line.startswith(prefix)
        ]
        if len(lines) != 1:
            raise ValueError("Missing original producer map receipt")
        original_map = json.loads(lines[0])
        if (
            original_map["fingerprint"],
            original_map["tag"],
            original_map["files"],
        ) != (fp, json.loads(pointer)["tag"], 832):
            raise ValueError("Retained producer map identity changed")
        early_source = dest + "-map-" + digest + "/native-restore.json.gz"

        def keep_private_map():
            sys.path.insert(0, str(R / "outputs/rl-deadline-dec05/private-native"))
            from archive_objects import archive_file

            key = (
                f"rl-native-dec05/{name}/step-{step:03}/{original_map['tag']}/"
                f"portable-controls/{original_map['sha256']}/native-restore.json.gz"
            )
            linked = archive_file(
                lambda cmd, **kw: proc(lane, 0, cmd, **kw),
                PYTHON,
                early_source,
                key,
                original_map,
                commit_only=True,
            )
            data = store.bytes_at(key)
            if (
                len(data) != original_map["bytes"]
                or sha(data) != original_map["sha256"]
            ):
                raise ValueError(
                    "Private producer map readback differs from its source"
                )
            write_exact(local / "native-restore.json.gz", data)
            save(
                local / "private-producer-map.json",
                dict(
                    **linked,
                    sha256=sha(data),
                    endpoint=name,
                    step=step,
                    fingerprint=fp,
                    source_pointer_sha256=digest,
                    time=utc(),
                ),
            )

        with ThreadPoolExecutor(2) as worker:
            weights = worker.submit(prepare, "prepare")
            safe_map = worker.submit(keep_private_map)
            try:
                map_info = receive_map(
                    lambda cmd, timeout: remote(lane, 0, cmd, timeout=timeout),
                    early_source,
                    local / "native-restore.json.gz",
                    original_map["sha256"],
                )
            except (RuntimeError, OSError, subprocess.SubprocessError):
                safe_map.result()
                map_info = dict(
                    bytes=original_map["bytes"],
                    sha256=original_map["sha256"],
                    recovered_from_private_readback=True,
                )
            save(
                local / "producer-map-transfer.json",
                dict(
                    **map_info,
                    time=utc(),
                    source_pointer_sha256=digest,
                    fingerprint=fp,
                    endpoint=name,
                    step=step,
                    original_tensor_files=832,
                ),
            )
            weights.result()
            safe_map.result()
    inventory_path = local / "inventory.json"
    inventory_source = dest + "/inventory.json"
    inventory_sha = (
        remote(lane, 0, "sha256sum " + shlex.quote(inventory_source))
        .decode()
        .split()[0]
    )
    if not inventory_path.exists() or sha(inventory_path.read_bytes()) != inventory_sha:
        raw = remote(lane, 0, "cat " + shlex.quote(inventory_source), timeout=240)
        if sha(raw) != inventory_sha:
            raise ValueError("Retained portable inventory changed during transfer")
        write_exact(inventory_path, raw)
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
    ) == (
        name,
        selected["fingerprint"],
        rel,
        fp,
        step,
        read(production_profile(lane) / "profile.json")["recipes"][name],
    )
    transfer_start = utc()
    transfer = receive_map(
        lambda cmd, timeout: remote(lane, 0, cmd, timeout=timeout),
        dest + "/" + restore.name,
        restore,
        inv["restore_sha256"],
    )
    schema = read(D / "custody/31b-schema.json")
    validate_inventory(
        inv,
        json.loads(gzip.decompress(restore.read_bytes())),
        {k: tuple(v) for k, v in schema.items()},
    )
    save(
        local / "map-transfer.json",
        dict(
            **transfer,
            started=transfer_start,
            verified=utc(),
            inventory_sha256=inventory_sha,
            endpoint=name,
            step=step,
            fingerprint=fp,
            tensor_files=len(inv["files"]),
        ),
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


MID_EXPORT = "intermediate-checkpoints/envscaler/step-000008"


def keep_portable_control(local, name, step, source, state):
    sys.path.insert(0, str(R / "outputs/apertus-prod-dec04"))
    import store

    if (
        store.bucket != "henryac/runstore-a782c1d4"
        or not store.api.bucket_info(store.bucket).private
    ):
        raise ValueError("Portable control records require the private bucket")
    digest = sha(source)
    key = f"rl-native-dec05/{name}/step-{step:03}/{state['tag']}/pointers/{digest}.json"
    write_exact(local / ("portable-control-" + digest + ".json"), source)
    receipt = local / "private-portable-control.json"
    previous = read(receipt) if receipt.exists() else {}
    if (previous.get("key"), previous.get("sha256")) != (key, digest):
        store.checked_upload([(source, key)])
        save(receipt, dict(time=utc(), key=key, sha256=digest))
    if (
        name == "gemma-31b-large-50m-each"
        and step == 8
        and not (folder("small") / "published-8.json").exists()
    ):
        start_async("small", 8, "publish")


def portable_publication_source(lane, step):
    receipt = folder(lane) / f"portable-{step}.json"
    if receipt.is_file():
        return read(receipt)
    if (lane, step) != ("small", 8):
        raise ValueError("Awaiting verified portable checkpoint")
    local = folder(lane) / "custody/8"
    digest = read(local / "private-portable-control.json")["sha256"]
    raw = (local / ("portable-control-" + digest + ".json")).read_bytes()
    state = json.loads(raw)
    baseline = read(local / "native-pointer.json")
    if (
        sha(raw) != digest
        or any(
            state[k] != baseline[k]
            for k in ("tag", "contract", "checkpoint_files", "checkpoint_files_by_host")
        )
        or state["report"]["stages"]["envscaler"]["steps"]
        != baseline["report"]["stages"]["envscaler"]["steps"]
    ):
        raise ValueError("Producer pointer differs from the pinned native midpoint")
    return dict(
        endpoint=read(folder(lane) / "selection.json")["endpoint"],
        portable={MID_EXPORT: state["report"]["intermediate_exports"][MID_EXPORT]},
        committed_producer_sha256=digest,
    )


def capture(lane, step, source):
    local = folder(lane) / "custody" / str(step)
    local.mkdir(parents=True, exist_ok=True)
    state = json.loads(source)
    name = read(folder(lane) / "selection.json")["endpoint"]
    portable = (state.get("stage") == 1 and step == 16) or (
        step == 8 and MID_EXPORT in state["report"].get("intermediate_exports", {})
    )
    if [r["step"] for r in state["report"]["stages"]["envscaler"]["steps"]] != list(
        range(1, step + 1)
    ):
        raise ValueError("Incomplete signed optimizer history")
    target = local / "native-pointer.json"
    if not target.exists():
        write_exact(target, source)
    original = target.read_bytes()
    committed = json.loads(original)
    if any(
        committed[k] != state[k]
        for k in ("tag", "contract", "checkpoint_files", "checkpoint_files_by_host")
    ):
        raise ValueError("Retained and current native checkpoint generations differ")
    fast_midpoint = lane == "small" and step == 8
    native_report = folder(lane) / f"native-{step}.json"
    pinned_report = folder(lane) / f"native-pinned-{step}.json"
    tool = (D / "control/retain.py").read_bytes()
    remote_tool = BASE + "/control/retain-" + sha(tool) + ".py"

    def check(rank, mode):
        raw_path = BASE + "/control/capture-" + sha(original) + ".json"
        put(lane, rank, raw_path, original)
        put(lane, rank, remote_tool, tool)
        args = [PYTHON, remote_tool, str(rank), str(step), raw_path]
        if mode == "pin":
            args.append("pin")
        elif fast_midpoint and rank == 0:
            args.append("verify-for-export")
        h = json.loads(remote(lane, rank, shlex.join(args), timeout=3600))
        if (
            h["pointer_sha256"] != sha(original)
            or h["native_files"] != 24
            or h["all_bytes_rehashed"] != (mode == "verify")
        ):
            raise ValueError("Unexpected retention receipt")
        if mode == "pin":
            owner = remote(
                lane, rank, "cat " + shlex.quote(h["retained"] + "/.zero3-run.json")
            )
            if sha(owner) != h["owner_sha256"]:
                raise ValueError("Retained owner does not match the native checkpoint")
            write_exact(local / f"owner-{rank}.json", owner)
        return h

    if not pinned_report.exists() and not native_report.exists():
        hosts = pair(lambda rank: check(rank, "pin"))
        save(pinned_report, dict(time=utc(), step=step, hosts=hosts))
    if not (folder(lane) / f"private-native-{step}.json").exists():
        start_async(lane, step, "archive")
    if lane == "gpt" and step == 16:
        from evaluation_custody import observe, flush

        manifest = (
            production_profile(lane) / "profile/workers/evaluation.json"
        ).read_bytes()
        observe(local, source, state, original, manifest)
        if (local / "private-controls.json").is_file():
            flush(local, manifest)
    if not native_report.exists():
        if fast_midpoint:
            # The producer can commit the portable control while the two native
            # inventories are being rehashed. Preserve those bytes immediately.
            with ThreadPoolExecutor(1) as pool:
                verification = pool.submit(pair, lambda rank: check(rank, "verify"))
                if not portable:
                    while not wait([verification], timeout=4).done:
                        candidate = remote(
                            lane,
                            0,
                            "cat "
                            + shlex.quote(
                                BASE + "/store/runs/" + name + "/resume-zero3.json"
                            ),
                        )
                        newer = json.loads(candidate)
                        if MID_EXPORT not in newer["report"].get(
                            "intermediate_exports", {}
                        ):
                            continue
                        if (
                            any(
                                newer[k] != committed[k]
                                for k in (
                                    "tag",
                                    "contract",
                                    "checkpoint_files",
                                    "checkpoint_files_by_host",
                                )
                            )
                            or newer["report"]["stages"]["envscaler"]["steps"]
                            != committed["report"]["stages"]["envscaler"]["steps"]
                        ):
                            raise ValueError(
                                "Portable control is for another native generation"
                            )
                        source, state, portable = candidate, newer, True
                        break
                if portable:
                    keep_portable_control(local, name, step, source, state)
                hosts = verification.result()
        else:
            hosts = pair(lambda rank: check(rank, "verify"))
        save(native_report, dict(time=utc(), step=step, hosts=hosts))
    carrier = folder(lane) / f"portable-{step}.json"
    if portable and not carrier.exists():
        keep_portable_control(local, name, step, source, state)
        remote_ptr = BASE + "/control/capture-" + sha(source) + ".json"
        put(lane, 0, remote_ptr, source)
        if fast_midpoint:
            put(lane, 0, remote_tool, tool)
        cmd = shlex.join(
            [
                PYTHON,
                remote_tool if fast_midpoint else BASE + "/control/retain.py",
                "0",
                str(step),
                remote_ptr,
                "portable-from-verified" if fast_midpoint else "portable",
            ]
        )
        receipt = json.loads(remote(lane, 0, cmd, timeout=3600))
        if (
            receipt["pointer_sha256"] != sha(source)
            or receipt["tag"] != state["tag"]
            or not receipt["all_bytes_rehashed"]
        ):
            raise ValueError("Portable receipt differs from its authenticated source")
        if (
            step == 8
            and receipt["portable"][MID_EXPORT]
            != state["report"]["intermediate_exports"][MID_EXPORT]
        ):
            raise ValueError("Portable fingerprint differs from its midpoint pointer")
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
    if retry.exists() and time.time() - retry.stat().st_mtime < (
        45 if operation == "archive" else 900
    ):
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
        for attempt in range(3):
            try:
                if a.action == "archive":
                    pinned = loc / f"native-pinned-{a.step}.json"
                    verified = loc / f"native-{a.step}.json"
                    archive(
                        a.lane,
                        a.step,
                        read(pinned if pinned.exists() else verified)["hosts"],
                        (
                            loc / "custody" / str(a.step) / "native-pointer.json"
                        ).read_bytes(),
                    )
                else:
                    publish_portable(
                        a.lane, a.step, portable_publication_source(a.lane, a.step)
                    )
                return
            except Exception as exc:
                save(
                    loc / f"{a.action}-{a.step}-pending.json",
                    dict(
                        time=utc(),
                        exception=type(exc).__name__,
                        attempt=attempt + 1,
                        status=getattr(
                            getattr(exc, "response", None), "status_code", None
                        ),
                    ),
                )
                linked = loc / "custody" / str(a.step) / "private-linked.json"
                if (
                    a.action != "archive"
                    or not linked.exists()
                    or isinstance(exc, ValueError)
                    or attempt == 2
                ):
                    raise SystemExit(1)
                time.sleep(30)
        return
    with (loc / "custody.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cutoff = reused_pair.guest_cutoff() if a.lane == "gpt" else END
        while time.time() < cutoff:
            progress = {}
            try:
                progress = (
                    read(loc / "progress.json")
                    if (loc / "progress.json").exists()
                    else {}
                )
                for step in (8, 16):
                    if (
                        any(
                            (loc / f"{kind}-{step}.json").exists()
                            for kind in ("native-pinned", "native")
                        )
                        and not (loc / f"private-native-{step}.json").exists()
                    ):
                        start_async(a.lane, step, "archive")
                    if (loc / f"portable-{step}.json").exists() and not (
                        loc / f"published-{step}.json"
                    ).exists():
                        start_async(a.lane, step, "publish")
                cursor = progress.get("committed_updates", 0)
                observed = progress.get("completed_optimizer_updates", 0)
                approaching = any(
                    observed >= boundary - 1
                    and not (loc / f"native-pinned-{boundary}.json").exists()
                    and not (loc / f"native-{boundary}.json").exists()
                    for boundary in (8, 16)
                )
                awaiting_export = (
                    cursor in (8, 16) and not (loc / f"portable-{cursor}.json").exists()
                )
                if approaching or awaiting_export:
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
                    if (
                        actual in (8, 16)
                        and not (loc / f"portable-{actual}.json").exists()
                    ):
                        capture(a.lane, actual, source)
                if (
                    a.lane == "gpt"
                    and (loc / "custody/16/evaluation-pointers").is_dir()
                ):
                    from evaluation_custody import flush

                    flush(
                        loc / "custody/16",
                        (
                            production_profile(a.lane)
                            / "profile/workers/evaluation.json"
                        ).read_bytes(),
                    )
            except Exception as exc:
                save(
                    loc / "custody-pending.json",
                    dict(
                        time=utc(), exception=type(exc).__name__, message=str(exc)[:400]
                    ),
                )
            poll_seconds = 15 if (loc / "started.json").exists() else 45
            if (
                a.lane == "small"
                and progress.get("completed_optimizer_updates", 0) >= 7
                and not (loc / "portable-8.json").exists()
            ):
                poll_seconds = 4
            if (
                a.lane == "gpt"
                and (loc / "native-pinned-16.json").is_file()
                and not (loc / "portable-16.json").is_file()
            ):
                poll_seconds = 4
            time.sleep(poll_seconds)
        if a.lane == "gpt" and (loc / "custody/16/evaluation-pointers").is_dir():
            from evaluation_custody import flush

            manifest = (
                production_profile(a.lane) / "profile/workers/evaluation.json"
            ).read_bytes()
            for attempt in range(3):
                try:
                    flush(loc / "custody/16", manifest)
                    break
                except Exception as exc:
                    save(
                        loc / "evaluation-pointer-pending.json",
                        dict(time=utc(), exception=type(exc).__name__),
                    )
                    if attempt == 2:
                        raise
                    time.sleep(5)


if __name__ == "__main__":
    main()
