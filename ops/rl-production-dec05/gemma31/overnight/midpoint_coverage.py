"""Read original 200M midpoint identities and count the off-guest objects."""

import sys
from pathlib import Path

import requests

from controller import D, R, read, save, sha, utc


def measure_native(local, store):
    controls = local / "private-controls.json"
    if not controls.exists():
        return dict(
            expected_files=48,
            linked_files=0,
            linked_bytes=0,
            readback_files=0,
            readback_bytes=0,
            complete_link_set=False,
        )
    control = read(controls)
    raw = (local / "native-pointer.json").read_bytes()
    state = read(local / "native-pointer.json")
    if sha(raw) != control["pointer_sha256"] or state["tag"] != control["tag"]:
        raise ValueError("Private controls and native checkpoint differ")
    expected = {}
    for host, names in enumerate(state["checkpoint_files_by_host"]):
        for name in names:
            key = control["prefix"] + f"host-{host}/zero-shards/{state['tag']}/{name}"
            expected[key] = (
                state["checkpoint_files"][name],
                local / f"objects-{host}" / (name + ".json"),
            )
    if len(expected) != 48:
        raise ValueError("Unexpected native file count")
    objects = list(store.api.get_bucket_paths_info(store.bucket, list(expected)))
    linked, checked = {}, {}
    for obj in objects:
        identity, receipt = expected[obj.path]
        if obj.path in linked or obj.size != identity["bytes"] or not obj.xet_hash:
            raise ValueError("Private link disagrees with original inventory")
        linked[obj.path] = dict(bytes=obj.size, xet_hash=obj.xet_hash)
        if receipt.is_file():
            row = read(receipt)
            if (row["path"], row["bytes"], row["xet_hash"], row["sha256"]) != (
                obj.path,
                obj.size,
                obj.xet_hash,
                identity["sha256"],
            ):
                raise ValueError(
                    "Independent private read differs from original identity"
                )
            checked[obj.path] = row["sha256"]
    return dict(
        expected_files=48,
        expected_bytes=sum(i["bytes"] for i, _ in expected.values()),
        tag=state["tag"],
        pointer_sha256=control["pointer_sha256"],
        owner_sha256=control["owner_sha256"],
        linked_files=len(linked),
        linked_bytes=sum(v["bytes"] for v in linked.values()),
        readback_files=len(checked),
        readback_bytes=sum(linked[k]["bytes"] for k in checked),
        complete_link_set=len(linked) == 48,
        links=linked,
        full_sha256=checked,
    )


def downloadable(items, expected):
    observed = {}
    for item in items:
        oid = item["oid"]
        if oid in observed or oid not in expected or item["size"] != expected[oid]:
            raise ValueError("Portable repository returned conflicting object metadata")
        if item.get("error", {}).get("code") == 404:
            observed[oid] = False
        elif "download" in item.get("actions", {}):
            observed[oid] = True
        else:
            raise ValueError("Portable object availability could not be established")
    if set(observed) != set(expected):
        raise ValueError("Incomplete portable object response")
    return {oid for oid, found in observed.items() if found}


def measure_portable(local, store):
    published = D / "small/published-8.json"
    row = dict(
        expected_files=832,
        downloadable_files=0,
        downloadable_bytes=0,
        committed_files=0,
        full_remote_byte_readbacks=0,
        producer_pointer=(local / "private-portable-control.json").is_file(),
        organizer_verified_map=(local / "producer-map-transfer.json").is_file()
        or (local / "map-transfer.json").is_file(),
    )
    if not (local / "inventory.json").is_file():
        return dict(
            **row,
            public_object_query="Publisher has not received the exact weight inventory",
        )
    inventory = read(local / "inventory.json")
    if (
        inventory["endpoint"] != "gemma-31b-large-50m-each"
        or inventory["step"] != 8
        or len(inventory["files"]) != 832
    ):
        raise ValueError("Public weight inventory differs from trained 200M midpoint")
    fp = inventory["fingerprint"]
    records = [read(p) for p in (D / "publication-registry").glob("*.json")]
    matches = [r for r in records if r["fingerprint"] == fp]
    if not matches:
        return dict(
            **row,
            fingerprint=fp,
            public_object_query="No linked publication destination",
        )
    if len(matches) != 1:
        raise ValueError("Ambiguous portable publication destination")
    repo = matches[0]["repo"]
    files = inventory["files"]
    ids = {f["sha256"]: f["size"] for f in files}
    available = set()
    for start in range(0, len(ids), 100):
        subset = {k: ids[k] for k in list(ids)[start : start + 100]}
        response = requests.post(
            store.api.endpoint + "/" + repo + ".git/info/lfs/objects/batch",
            headers={
                **store.api._build_hf_headers(),
                "Accept": "application/vnd.git-lfs+json",
                "Content-Type": "application/vnd.git-lfs+json",
            },
            json=dict(
                operation="download",
                transfers=["basic"],
                objects=[dict(oid=k, size=v) for k, v in subset.items()],
            ),
            timeout=12,
            allow_redirects=False,
        )
        response.raise_for_status()
        available.update(downloadable(response.json()["objects"], subset))
    confirmed = {f["name"]: f["sha256"] for f in files if f["sha256"] in available}
    row.update(
        downloadable_files=len(confirmed),
        downloadable_bytes=sum(f["size"] for f in files if f["name"] in confirmed),
        fingerprint=fp,
        repository=repo,
        downloadable_oid_by_file=confirmed,
    )
    if published.is_file():
        proof = read(published)
        if (proof["repo"], proof["fingerprint"], proof["files"]) != (
            repo,
            fp,
            832,
        ) or len(confirmed) != 832:
            raise ValueError("Public commit and downloadable object inventory differ")
        row.update(committed_files=832, revision=proof["revision"])
    return row


def main():
    sys.path.insert(0, str(R / "outputs/apertus-prod-dec04"))
    import store

    local = D / "small/custody/8"
    started = utc()
    native = measure_native(local, store)
    portable = measure_portable(local, store)
    output = D / "overnight/small" / (sys.argv[1] + ".json")
    save(
        output, dict(started=started, observed=utc(), native=native, portable=portable)
    )
    print(
        utc(),
        "native linked / SHA-read",
        native["linked_files"],
        native["readback_files"],
        "portable download / published",
        portable["downloadable_files"],
        portable["committed_files"],
    )


if __name__ == "__main__":
    main()
