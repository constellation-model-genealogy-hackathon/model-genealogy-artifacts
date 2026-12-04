"""Teacher/capability inventory and exact supervised-token apportionment."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path


def inventory(common, path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Verified handoff checksum mismatch")
    handoff = json.loads(data)
    if handoff["approved_allocation_sha256"] != common["source"]["allocation_sha256"]:
        raise ValueError("Handoff allocation differs from the reviewed cohort")
    types = {
        domain: capability
        for capability, domains in common["sources"].items()
        for domain in domains
    }
    pools = defaultdict(dict)
    sources = [(row["pool"], row) for row in handoff["allocations"]]
    sources.extend(handoff.get("supplemental_verified_pools", {}).items())
    for name, row in sources:
        teacher, domain = name.split("/")
        if domain not in types:
            raise ValueError(f"Classify new verified dataset {name} before freezing")
        members = pools[f"{teacher}/{types[domain]}"]
        if domain in members:
            raise ValueError(f"Duplicate handoff pool {name}")
        if row["verified"] != sum(p["tokens_in_pool"] for p in row["provenance"]):
            raise ValueError(f"Verified provenance total differs for {name}")
        if row["verified"]:
            members[domain] = row["verified"]
    return dict(pools)


def proportional_targets(masses, target, max_epochs):
    total = sum(masses.values())
    if target > max_epochs * total:
        raise ValueError(
            f"{target} requested, {total} unique supervised tokens, "
            f"{max_epochs} pass limit, gap {target - max_epochs * total}"
        )
    quotas, remainders = {}, {}
    for name, mass in masses.items():
        quotas[name], remainders[name] = divmod(mass * target, total)
    priority = sorted(masses, key=lambda k: (-remainders[k], k))
    for name in priority[: target - sum(quotas.values())]:
        quotas[name] += 1
    return quotas
