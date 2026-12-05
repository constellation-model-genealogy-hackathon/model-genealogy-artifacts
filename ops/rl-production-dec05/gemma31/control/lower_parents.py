"""Bind distinct Goldfield terminal exports to the two lower-dose Richmond lanes."""

import fcntl
import hashlib
import json
from pathlib import Path

from fleet import D, save


NAMES = {
    "gemma-31b-large-50m-each": (385, 200_000_000),
    "gemma-31b-large-100m-each": (769, 400_000_000),
}
ELECTIONS = {"small": "first-lower-rl-parent.json", "gpt": "other-lower-rl-parent.json"}


def read(path):
    return json.loads(path.read_bytes())


def select(lane, output, custody, readers, profiles):
    """The Goldfield owner elects the terminal order. Keep the mapping durable across retries."""
    with (output / "lower-assignments.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = output / "lower-assignments.json"
        assignments = read(dest) if dest.exists() else {}
        for slot, event in ELECTIONS.items():
            election = custody / event
            if not election.is_file():
                continue
            row = read(election)
            name = row["name"]
            steps, targets = NAMES[name]
            binding = next(b for b in profiles["parents"] if b["id"] == name)
            if (row["steps"], row["supervised"], row["recipe"]) != (
                steps,
                targets,
                binding["execution_recipe"],
            ) or steps != binding["terminal_updates"]:
                raise ValueError(f"Goldfield terminal schedule differs for {name}")
            if any(
                len(row[k]) != 64 or any(c not in "0123456789abcdef" for c in row[k])
                for k in ("fingerprint", "private_pointer_sha256")
            ):
                raise ValueError("Invalid terminal identity")
            record = dict(
                endpoint=name,
                fingerprint=row["fingerprint"],
                pointer_sha256=row["private_pointer_sha256"],
                sft_execution_recipe=binding["execution_recipe"],
                optimizer_updates=steps,
                supervised_tokens=targets,
                source_election=str(election),
                election_sha256=hashlib.sha256(election.read_bytes()).hexdigest(),
            )
            if slot in assignments and assignments[slot] != record:
                raise ValueError(f"Goldfield election changed for {slot}")
            assignments[slot] = record
        if len({v["endpoint"] for v in assignments.values()}) != len(assignments):
            raise ValueError("The same lower-dose parent was assigned to both lanes")
        if assignments and (not dest.exists() or assignments != read(dest)):
            save(dest, assignments)
        chosen = assignments.get(lane)
        if not chosen or (lane == "gpt" and "small" not in assignments):
            return None
        name = chosen["endpoint"]
        mirror = custody / name / "richmond-readback.json"
        if not mirror.exists():
            return None
        claim = read(mirror)
        if (
            claim["fingerprint"],
            claim["pointer_sha256"],
            claim["verified_steps"],
            claim["supervised"],
            claim["weight_files_read"],
            claim["weight_bytes_read"],
            claim["sidecars_read"],
        ) != (
            chosen["fingerprint"],
            chosen["pointer_sha256"],
            chosen["optimizer_updates"],
            chosen["supervised_tokens"],
            832,
            61_394_787_376,
            8,
        ):
            raise ValueError(f"Richmond full readback differs for {name}")
        # Support the existing first-terminal alias and the custodian's per-endpoint aliases.
        for path in (
            readers / (name + "-reader.json"),
            readers / "rl-reader-smaller.json",
        ):
            if not path.is_file():
                continue
            alias = read(path)
            if alias.get("relative") != name:
                continue
            if (
                alias.get("fingerprint"),
                alias.get("pointer_sha256"),
                alias.get("weight_files"),
                alias.get("weight_bytes"),
                alias.get("source_readback_verified"),
            ) != (
                chosen["fingerprint"],
                chosen["pointer_sha256"],
                832,
                61_394_787_376,
                True,
            ):
                raise ValueError(f"Source reader disagrees with terminal {name}")
            return dict(chosen, source_access=str(path), source_readback=str(mirror))
        return None


def selection_for(lane, profile):
    area = D.parents[1] / "outputs/sft-mfu-dec04"
    return select(
        lane,
        D,
        area / "gemma-opt/sf-goldfield/custody",
        area / "deadline/gemma-firm-sf/goldfield-custody",
        profile,
    )
