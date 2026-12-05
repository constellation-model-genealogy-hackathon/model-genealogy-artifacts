"""Read worker-error summaries and traffic timestamps from one assigned trainer host."""

import hashlib
import json
import os
import re
import subprocess
import sys


def summarize(timestamp, row):
    message = row.get("error")
    if not isinstance(message, str):
        return None
    frames = re.findall(r'File "[^"\n]+", line (\d+), in (\w+)', message)
    line, method = frames[-1] if frames else (None, None)
    types = re.findall(r"(?m)^(\w+(?:Error|Exception)):", message)
    return dict(
        utc=timestamp,
        method=method,
        line=line,
        exception=types[-1] if types else None,
        sha256=hashlib.sha256(message.encode()).hexdigest(),
    )


def observe(since, until):
    os.environ["DOCKER_HOST"] = "unix:///run/gemma31-rl-docker.sock"
    names = subprocess.check_output(
        [
            "docker",
            "ps",
            "--filter",
            "name=genealogy-envscaler-",
            "--format",
            "{{.Names}}",
        ],
        text=True,
    ).splitlines()
    if len(names) != 5:
        raise ValueError("Expected five dedicated worker containers")
    result = dict(
        since=since, until=until, responses=0, other_log_lines=0, latest=None, errors=[]
    )
    for name in names:
        with subprocess.Popen(
            [
                "docker",
                "logs",
                "--timestamps",
                "--since",
                since,
                "--until",
                until,
                name,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            for raw in proc.stdout:
                stamp, data = raw.split(b" ", 1)
                stamp = stamp.decode("ascii")
                try:
                    record = json.loads(data)
                except ValueError:
                    if data.lstrip().startswith(b'{"error"'):
                        raise ValueError("Could not parse a structured worker error")
                    result["other_log_lines"] += 1
                    continue
                if not isinstance(record, dict):
                    result["other_log_lines"] += 1
                    continue
                result["responses"] += 1
                result["latest"] = max(result["latest"] or "", stamp)
                error = summarize(stamp, record)
                if error:
                    result["errors"].append(error)
            if proc.wait():
                raise RuntimeError("Could not read worker log")
    return result


if __name__ == "__main__":
    print(json.dumps(observe(*sys.argv[1:])))
