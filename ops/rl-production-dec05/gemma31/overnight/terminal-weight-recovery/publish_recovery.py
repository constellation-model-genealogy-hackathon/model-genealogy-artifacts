"""Publish authenticated, CPU-recovered weights under the campaign's blinded release contract."""

import base64
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
import time

import requests
import yaml
from huggingface_hub import hf_hub_url

from engaging import D, HERE, R, node, read, save

sys.path.insert(0, str(D.parent / "apertus-prod-dec04"))
import store

sys.path.insert(0, str(D.parent / "sft-mfu-dec04/deadline/pair"))
from observe import validate_inventory
from genealogy_artifacts.checkpoint_hub import publish, public_release
from genealogy_artifacts.recipe import identity

PYTHON = "$HOME/orcd/pool/nano-gpt-pr1435-b8/.venv/bin/python"
STAGE = "retained-native/envscaler/step-000016"
STATUS = """
import json, pathlib, sys, time
root=pathlib.Path('.')
work=root/sys.argv[1]/'work'
def load(path): return json.loads(path.read_bytes()) if path.is_file() else None
ranks=[load(p) for p in work.glob('rank-*.json')]
print(json.dumps(dict(utc_epoch=time.time(),qualify=load(work/'midpoint-qualified.json'),start=load(work/'started.json'),
 fp32_bytes=sum(r['fp32_bytes'] for r in ranks),complete_ranks=sum(r['group']==8 for r in ranks),
 verified=load(work/'verified.json'),failures=sorted(p.name for p in root.glob('failed-'+sys.argv[1]+'-*')))))
"""


def fetch(lane, name):
    command = "cat " + shlex.quote(lane + "/work/" + name)
    return node(command, check=True, timeout=180).stdout


def receive_private_controls(lane, proof):
    sys.path.insert(0, str(D.parent / "rl-deadline-dec05/private-native"))
    from archive_objects import archive_file

    if not store.api.bucket_info(store.bucket).private:
        raise ValueError("Private reconstruction bucket is no longer private")
    prefix = "gemma-rl-dec05/" + proof["fingerprint"] + "/"
    digests = {
        "inventory.json": proof["inventory_sha256"],
        "native-restore.json.gz": proof["mapping_sha256"],
    }
    existing = {
        r.path
        for r in store.api.get_bucket_paths_info(
            store.bucket, [prefix + name for name in digests]
        )
    }
    job = read(HERE / "allocation.json")["job"]
    remote_root = Path("/tmp") / ("gemma31-rl-native16-" + job)
    endpoint = read(D / lane / "published-8.json")["endpoint"]
    stage_prefix = (
        f"rl-native-dec05/{endpoint}/step-016/{proof['tag']}/portable-controls/"
    )
    python = "/home/henryac/orcd/pool/nano-gpt-pr1435-b8/.venv/bin/python"

    # The transfer node ships the upload_files API of hf_xet. The private-bucket
    # owner still signs, links, and independently reads back the returned object.
    upload_code = """
import hashlib, json, sys
from pathlib import Path
import hf_xet
try:
    r = json.load(sys.stdin)
    p = Path(r['path'])
    root = Path.cwd()
    if (r['operation'] != 'upload' or p.is_symlink() or not p.is_file()
            or p.resolve() != root / sys.argv[1] / 'work' / p.name
            or p.name not in {'native-restore.json.gz', 'inventory.json'}
            or p.stat().st_size != r['bytes']):
        raise ValueError("Unexpected source")
    with p.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != r['sha256']:
            raise ValueError("Local source digest differs")
    g = r['grant']
    items = hf_xet.upload_files([str(p)], g['endpoint'], (g['token'], g['expires']),
                                None, None, 'bucket', None, [r['sha256']])
    if len(items) != 1 or items[0].file_size != r['bytes']:
        raise ValueError("Private source size differs after upload")
    print(json.dumps(dict(xet_hash=items[0].hash, bytes=items[0].file_size)))
except Exception as e:
    print("Private control upload failed: " + type(e).__name__, file=sys.stderr)
    sys.exit(1)
"""

    def run_guest(cmd, **kwargs):
        kwargs.pop("capture_output", None)
        cmd = shlex.join([python, "-c", upload_code, lane])
        return node('export HF_XET_CACHE="$PWD/.xet-private"; ' + cmd, **kwargs)

    data = {}
    transfer = {}
    for name, expected_sha in digests.items():
        key = prefix + name
        if key not in existing:
            src = remote_root / lane / "work" / name
            size = int(
                node(
                    shlex.join(["stat", "-c", "%s", str(src)]), check=True, timeout=45
                ).stdout
            )
            staged = stage_prefix + expected_sha + "/" + name
            linked = archive_file(
                run_guest,
                python,
                str(src),
                staged,
                {"bytes": size, "sha256": expected_sha},
                commit_only=True,
            )
            raw = store.bytes_at(staged)
            transfer[name] = {"source": staged, "xet_hash": linked["xet_hash"]}
            if len(raw) != size or sha(raw) != expected_sha:
                raise ValueError("Private transfer failed producer digest: " + name)
            store.checked_upload([(raw, key)])
        raw = store.bytes_at(key)
        if sha(raw) != expected_sha:
            raise ValueError(
                "Private stored recovery control differs from producer: " + name
            )
        data[name] = raw
        transfer.setdefault(name, {})["verified"] = {
            "bytes": len(raw),
            "sha256": expected_sha,
        }
    save(HERE / lane / "private-control-transfer.json", transfer)
    return data["inventory.json"], data["native-restore.json.gz"]


def status(lane):
    result = node(shlex.join(["python3", "-c", STATUS, lane]), check=True, timeout=50)
    return json.loads(result.stdout)


def notify_once(name, text):
    sys.path.insert(0, str(D / "control"))
    sys.path.insert(0, str(D / "overnight"))
    from watch import send, goldfield, PORTFOLIO, RICHMOND_CUSTODIAN

    send(name, text, (goldfield, PORTFOLIO, RICHMOND_CUSTODIAN))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def publish_verified(lane, proof, qualified):
    local = HERE / lane
    local.mkdir(exist_ok=True, mode=0o700)
    pointer = (D / lane / "custody/16/native-pointer.json").read_bytes()
    state = json.loads(pointer)
    expected = read(D / lane / "custody/16/private-controls.json")
    midpoint = read(D / lane / "published-8.json")
    stage = state["report"]["stages"]["envscaler"]
    if (
        proof["source_pointer_sha256"] != sha(pointer)
        or expected["pointer_sha256"] != sha(pointer)
        or state["tag"] != proof["tag"]
        or state["stage"] != 0
        or state["step"] != 16
        or not state["parent_evaluation_pending"]
        or state["exports"].get("envscaler")
        or [r["step"] for r in stage["steps"]] != list(range(1, 17))
        or any(
            r["policy_updates"] != 1 or len(r["grad_norm"]) != 1 for r in stage["steps"]
        )
        or qualified["midpoint_fingerprint"] != midpoint["fingerprint"]
        or qualified["world"] != 16
        or qualified["native_and_public_parameters_matched"] != 8
        or qualified["native_and_public_buffers_matched"] != 60
        or (
            proof["logical_ranks"],
            proof["checked_master_storage_crcs"],
            proof["parameters"],
            proof["native_buffers"],
        )
        != (16, 128, 772, 60)
    ):
        raise ValueError(
            "Source generation, midpoint comparison, optimizer count or rate-panel status mismatch"
        )
    run_spot = (
        "test -f "
        + lane
        + '/work/terminal-slices.json || OMP_NUM_THREADS=1 "'
        + PYTHON
        + '" -u verify_terminal_slices.py '
        + lane
    )
    node(run_spot, check=True, timeout=300)
    spot = json.loads(fetch(lane, "terminal-slices.json"))
    if (
        spot["source_pointer_sha256"] != sha(pointer)
        or spot["tag"] != state["tag"]
        or spot["checks"] != 64
        or spot["matching_terminal_bf16_values"] != 2048
    ):
        raise ValueError("Independent terminal source slices disagree")
    save(local / "terminal-slices.json", spot)
    raw_inv, mapping = receive_private_controls(lane, proof)
    inv = json.loads(raw_inv)
    original = json.loads(gzip.decompress(mapping))
    schema = {k: tuple(v) for k, v in read(D / "custody/31b-schema.json").items()}
    if (
        sha(raw_inv) != proof["inventory_sha256"]
        or sha(mapping) != proof["mapping_sha256"]
        or inv["restore_sha256"] != sha(mapping)
        or inv["source_pointer_sha256"] != sha(pointer)
        or inv["fingerprint"] != proof["fingerprint"]
        or inv["recipe_sha256"] != state["contract"]["recipe"]
        or inv["stage"] != STAGE
        or inv["endpoint"] != midpoint["endpoint"]
        or inv["parent"] != read(D / lane / "selection.json")["fingerprint"]
        or original["fingerprint"] != proof["fingerprint"]
    ):
        raise ValueError("Remote materialization and organizer source disagree")
    validate_inventory(inv, original, schema)
    (local / "inventory.json").write_bytes(raw_inv)
    (local / "native-restore.json.gz").write_bytes(mapping)
    save(local / "qualified.json", qualified)
    save(local / "verified.json", proof)
    policy = yaml.safe_load((R / "configs/distillation/common.yaml").read_bytes())[
        "checkpoint_release"
    ]
    if not (
        public_release(policy, "gemma4")
        and store.api.whoami()["name"] == policy["namespace"]
        and store.api.bucket_info(store.bucket).private
    ):
        raise ValueError("Invalid weight publication or private sidecar destination")
    fp = inv["fingerprint"]
    prefix = f"gemma-rl-dec05/{fp}/"
    store.checked_upload(
        [
            (str(local / "verified.json"), prefix + "reconstruction.json"),
            (str(local / "terminal-slices.json"), prefix + "terminal-slices.json"),
        ]
    )
    sender = load_module(
        "gemma31_cpu_signed_weights",
        D.parent / "fullweight-sft-dec03/launch-77d3be87/direct-stage-publisher.py",
    )
    direct = load_module(
        "gemma31_cpu_sender", D.parent / "rl-16-dec05-france/final_weight_sender.py"
    )
    # Reuse the campaign signer; the transfer node receives only individual part grants.
    # The authenticated inventory is made visible to put_parts beside the checked files.
    node(
        "ln -f "
        + lane
        + "/work/inventory.json "
        + lane
        + "/work/weights/inventory.json",
        check=True,
        timeout=40,
    )
    code = (
        "import json,sys; from pathlib import Path; from node_signed_parts import put_parts; "
        "print(json.dumps(put_parts(Path(sys.argv[1]))))"
    )
    command = '"' + PYTHON + '" ' + shlex.join(["-c", code, lane + "/work/weights"])
    sender.remote = lambda _, **kw: node(
        command, input=kw["input"], timeout=kw["timeout"], check=True
    )
    scratch = local / "scratch"
    scratch.mkdir(mode=0o700, exist_ok=True)
    record = publish(
        store.api,
        D / "publication-registry",
        scratch,
        policy["namespace"],
        [inv["recipe"], STAGE, sha(pointer)],
        fp,
        None,
        True,
        remote_weights=direct.FinalWeightSender(
            sender.RemoteWeights(STAGE, inv["files"])
        ),
    )
    if (
        not record["public"]
        or set(record["files"]) != {r["name"] for r in inv["files"]} | {"LICENSE"}
        or any(record["files"][r["name"]] != r["sha256"] for r in inv["files"])
    ):
        raise ValueError(
            "Published Hub SHA inventory differs from the recovered tensors"
        )
    # Signed-out complete bytes for one genuine tensor per subgroup and a saved buffer.
    by_key = {
        next(iter(json.loads(base64.b64decode(r["header_b64"])))): r
        for r in inv["files"]
    }
    sampled = []
    for key in qualified["parameter_keys"] + [
        next(k for k in by_key if k.endswith(".layer_scalar"))
    ]:
        row = by_key[key]
        url = hf_hub_url(record["repo"], row["name"], revision=record["commit"])
        with requests.get(url, timeout=90, stream=True) as response:
            response.raise_for_status()
            h = hashlib.sha256()
            n = 0
            for block in response.iter_content(1 << 20):
                h.update(block)
                n += len(block)
        if (h.hexdigest(), n) != (row["sha256"], row["size"]):
            raise ValueError("Anonymous recovered tensor SHA differs")
        sampled.append(dict(name=row["name"], bytes=n, sha256=h.hexdigest()))
    result = dict(
        time=time.time(),
        endpoint=inv["endpoint"],
        step=16,
        repo=record["repo"],
        revision=record["commit"],
        fingerprint=fp,
        source_tag=state["tag"],
        source_pointer_sha256=sha(pointer),
        private_mapping=prefix,
        anonymous_verified=True,
        anonymous_inventory_files=832,
        anonymous_full_tensor_checks=sampled,
        independent_terminal_values_checked=spot["matching_terminal_bf16_values"],
        private_map_verified=True,
        verified_master_crcs=128,
        public_weights_only=True,
        parent_evaluation="incomplete",
        final_evaluation="unstarted",
        official_stage_export_pending=True,
        source_native_full_sha_readback=(D / lane / "private-native-16.json").exists(),
    )
    store.checked_upload([(json.dumps(result).encode(), prefix + "custody.json")])
    save(D / lane / "published-16-weights.json", result)
    return result


def run():
    os.umask(0o077)
    with (HERE / "publisher.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lane in ("gpt", "1b"):
            local = HERE / lane
            local.mkdir(exist_ok=True, mode=0o700)
            target = D / lane / "published-16-weights.json"
            while not target.exists():
                st = status(lane)
                save(local / "progress.json", st)
                if st["qualify"] and not (local / "qualified.json").exists():
                    save(local / "qualified.json", st["qualify"])
                    notify_once(
                        "31b-terminal-midpoint-oracle-" + lane,
                        "31B "
                        + lane
                        + " CPU oracle reproduced eight actual 16-rank midpoint parameters (one per ZeRO subgroup) and all 60 native buffers against both original and public SHAs. Original source and keys in overnight/terminal-weight-recovery/"
                        + lane
                        + "/qualified.json. Terminal follows on the same CPU allocation.",
                    )
                if st["verified"]:
                    result = publish_verified(lane, st["verified"], st["qualify"])
                    notify_once(
                        "31b-terminal-weight-only-release-" + lane,
                        "31B "
                        + lane
                        + " step16 trained weights are public and anonymously verified at "
                        + result["repo"]
                        + "@"
                        + result["revision"]
                        + ". All 832 tensor digests match, plus nine full signed-out reads. Original evaluations remain incomplete. Private map and source in "
                        + str(target),
                    )
                    break
                time.sleep(20)
            result = read(target)
            node(
                "cat > "
                + lane
                + "/work/published-and-retained.tmp && mv "
                + lane
                + "/work/published-and-retained.tmp "
                + lane
                + "/work/published-and-retained.json",
                input=json.dumps(result).encode(),
                check=True,
                timeout=40,
            )
        save(
            HERE / "closed.json",
            dict(time=time.time(), published_lanes=["gpt", "1b"], gpu_spend=0),
        )


if __name__ == "__main__":
    run()
