"""Read only aggregate EnvScaler responses from this guest's dedicated Docker socket."""

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def response_kind(row):
    if "session" in row and "tools" in row:
        return "resets"
    if row.get("closed") is True:
        return "closes"
    if row.get("done") is True:
        return "native_terminals"
    if row.get("done") is False:
        if "reward" in row and not row.get("invalid_action"):
            return "executed_nonterminal"
        return "rejected_nonterminal"
    if "error" in row:
        return "native_errors"
    raise ValueError("Unexpected EnvScaler worker response")


def capture(since):
    os.environ["DOCKER_HOST"] = "unix:///run/gemma31-rl-docker.sock"
    names = subprocess.check_output(
        ["docker", "ps", "--filter", "name=genealogy-envscaler-", "--format", "{{.Names}}"],
        text=True,
    ).splitlines()
    containers = []
    until = datetime.now(timezone.utc).isoformat()
    for name in names:
        info = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]
        bundle = next(Path(m["Source"]).name for m in info["Mounts"] if m["Destination"] == "/bundle")
        created = datetime.fromisoformat(info["State"]["StartedAt"].replace("Z", "+00:00"))
        if created > datetime.fromisoformat(since):
            raise RuntimeError("Current worker does not cover the full observation interval")
        counts = Counter()
        with subprocess.Popen(
            ["docker", "logs", "--since", since, "--until", until, name],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as stream:
            for line in stream.stdout:
                counts[response_kind(json.loads(line))] += 1
            if stream.wait():
                raise RuntimeError("Unable to read native worker responses")
        counts["step_responses"] = sum(counts[k] for k in (
            "executed_nonterminal", "native_terminals", "rejected_nonterminal",
        ))
        containers.append(dict(bundle=bundle, counts=dict(counts)))
    if Counter(b["bundle"] for b in containers) != {"rl-bundle": 4, "evaluation-bundle": 1}:
        raise RuntimeError("Incomplete production worker set on this guest")
    return dict(utc=until, containers=containers)


if __name__ == "__main__":
    print(json.dumps(capture(sys.argv[1])))
