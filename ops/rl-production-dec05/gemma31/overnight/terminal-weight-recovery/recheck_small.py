"""Check the authentic 200M midpoint against both newly recovered 31B releases."""

import base64
import gzip
import hashlib
import json
import time

import requests
from huggingface_hub import HfApi, hf_hub_url

from engaging import D, HERE, read, save


def header(encoded):
    raw = base64.b64decode(encoded, validate=True)
    return len(raw).to_bytes(8, "little") + raw


def verify_new_match(repo, revision, native, public, original):
    url = hf_hub_url(repo, public["name"], revision=revision)
    clean = hashlib.sha256()
    restored = hashlib.sha256(header(original["header"]))
    native_size = len(header(original["header"]))
    with requests.get(url, stream=True, timeout=90) as response:
        response.raise_for_status()
        expected_header = header(public["header_b64"])
        start = response.raw.read(len(expected_header))
        if start != expected_header:
            raise ValueError("Anonymous file header differs from the verified release")
        clean.update(start)
        size = len(start)
        for raw in response.iter_content(1 << 20):
            clean.update(raw)
            restored.update(raw)
            size += len(raw)
            native_size += len(raw)
    if (clean.hexdigest(), size) != (
        public["sha256"],
        public["size"],
    ) or restored.hexdigest() != native["sha256"]:
        raise ValueError("Candidate did not reproduce the original 200M tensor")
    return dict(
        trained=original["trained"],
        native_sha256=restored.hexdigest(),
        native_bytes=native_size,
        repo=repo,
        revision=revision,
        file=public["name"],
        public_sha256=clean.hexdigest(),
        public_bytes=size,
    )


def run():
    prior = read(D / "overnight/small/portable-reuse-readback.json")
    local_map = (D / "small/custody/8/native-restore.json.gz").read_bytes()
    if hashlib.sha256(local_map).hexdigest() != prior["private_map_sha256"]:
        raise ValueError("Original private 200M producer map changed")
    target = json.loads(gzip.decompress(local_map))
    known = {r["trained"]: r for r in prior["rows"]}
    expected = {r["trained"]: r for r in target["files"]}
    if (
        target["fingerprint"] != prior["fingerprint"]
        or len(expected) != 832
        or len(known) != prior["fully_reconstructed_files"]
        or any(expected[k]["sha256"] != r["native_sha256"] for k, r in known.items())
    ):
        raise ValueError(
            "Existing candidate receipts disagree with the original producer"
        )
    summaries = []
    additions = []
    for lane in ("gpt", "1b"):
        rec = read(D / lane / "published-16-weights.json")
        inv = read(HERE / lane / "inventory.json")
        map_bytes = (HERE / lane / "native-restore.json.gz").read_bytes()
        if (
            not rec["anonymous_verified"]
            or inv["fingerprint"] != rec["fingerprint"]
            or hashlib.sha256(map_bytes).hexdigest() != inv["restore_sha256"]
        ):
            raise ValueError("Recovered release binding differs")
        source = json.loads(gzip.decompress(map_bytes))
        public = {r["name"]: r for r in inv["files"]}
        remote = HfApi(token=False).model_info(
            rec["repo"], revision=rec["revision"], files_metadata=True
        )
        manifest = {
            s.rfilename: (s.lfs.sha256, s.size) for s in remote.siblings if s.lfs
        }
        if (
            remote.sha != rec["revision"]
            or remote.private
            or remote.gated
            or manifest != {k: (r["sha256"], r["size"]) for k, r in public.items()}
        ):
            raise ValueError("Anonymous revision differs from recovered inventory")
        matches = 0
        for row in source["files"]:
            original = expected[row["trained"]]
            if row["header"] != original["header"]:
                raise ValueError(
                    "Header difference prevents a direct original tensor comparison"
                )
            if row["sha256"] != original["sha256"]:
                continue
            matches += 1
            if row["trained"] not in known:
                new = verify_new_match(
                    rec["repo"], rec["revision"], row, public[row["hub"]], original
                )
                additions.append(new)
                known[row["trained"]] = new
        summaries.append(
            dict(
                repo=rec["repo"],
                revision=rec["revision"],
                terminal_inventory_sha256=hashlib.sha256(
                    (HERE / lane / "inventory.json").read_bytes()
                ).hexdigest(),
                original_200m_tensor_digests_matched=matches,
            )
        )
    result = dict(
        time=time.time(),
        original_200m_midpoint_fingerprint=target["fingerprint"],
        expected_tensors=len(expected),
        files_verified_previously=len(prior["rows"]),
        newly_recovered=additions,
        release_inventories=summaries,
        recoverable_files=len(known),
        still_missing=len(expected) - len(known),
    )
    save(HERE / "200m-post-release-census.json", result)
    print(result["recoverable_files"], "available,", result["still_missing"], "missing")


if __name__ == "__main__":
    run()
