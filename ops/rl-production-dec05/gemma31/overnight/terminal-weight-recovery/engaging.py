"""Use a single CPU transfer allocation and its exclusive node-local temporary directory."""

import fcntl
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
R = D.parents[1]
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "engaging"]


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data, indent=2) + "\n")
    t.replace(path)


def node(cmd, **kwargs):
    job = read(HERE / "allocation.json")["job"]
    step = shlex.join(
        [
            "srun",
            "--jobid=" + job,
            "--ntasks=1",
            "--nodes=1",
            "--cpus-per-task=1",
            "--overlap",
            "--quiet",
            "bash",
            "-c",
            "cd /tmp/gemma31-rl-native16-" + job + " && " + cmd,
        ]
    )
    return subprocess.run(SSH + [step], capture_output=True, **kwargs)


def bootstrap():
    with (HERE / "bootstrap.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket = HERE / "allocation.json"
        if not ticket.exists():
            result = subprocess.run(
                SSH
                + [
                    "sbatch --parsable --partition=mit_data_transfer --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=24G --time=12:00:00 --chdir=/tmp --output=/dev/null --error=/dev/null --job-name=gemma31-native16-cpu"
                ],
                input=(HERE / "node.sh").read_bytes(),
                capture_output=True,
                check=True,
            )
            job = result.stdout.decode().strip().split(";")[0]
            if not job.isdecimal():
                raise ValueError("Unexpected CPU allocation ID")
            save(
                ticket,
                dict(job=job, time=time.time(), partition="mit_data_transfer", gpu=0),
            )
        if (HERE / "bootstrap-sent.json").exists():
            return
        for _ in range(120):
            p = node("test -d .", timeout=40, check=False)
            if p.returncode == 0:
                break
            time.sleep(2)
        else:
            raise RuntimeError("CPU transfer allocation is not accessible")
        # Only organizer-private signed receipts, reconstruction code and approved tensor schema cross here.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:

            def add(path, name):
                archive.add(path, arcname=name, recursive=False)

            add(HERE / "recover.py", "recover.py")
            add(HERE / "verify_terminal_slices.py", "verify_terminal_slices.py")
            add(HERE / "node_store.py", "store.py")
            add(D / "custody/node_signed_parts.py", "node_signed_parts.py")
            for name in ("private_checkpoint_ranges.py", "restore_final_weights.py"):
                add(D.parent / "rl-16-dec05-france" / name, name)
            add(D / "custody/31b-schema.json", "schema.json")
            add(D / "overnight/0800-cpu-prestage/feasibility.json", "cutoff.json")
            for lane in ("gpt", "1b"):
                add(D / lane / "selection.json", lane + "/selection.json")
                add(D / lane / "published-8.json", lane + "/8/published.json")
                for name in ("inventory.json", "native-restore.json.gz"):
                    add(D / lane / "custody/8" / name, lane + "/8/" + name)
                for step in (8, 16):
                    name = str(step)
                    control = D / lane / "custody" / name
                    add(
                        control / "native-pointer.json",
                        lane + "/" + name + "/native-pointer.json",
                    )
                    proof = D / lane / f"private-native-{step}.json"
                    if not proof.exists():
                        proof = control / "private-linked.json"
                    add(proof, lane + "/" + name + "/source.json")
        raw = buf.getvalue()
        result = node(
            "umask 077 && tar -xzf - && touch bootstrap.ready && hostname",
            input=raw,
            check=True,
            timeout=150,
        )
        save(
            HERE / "bootstrap-sent.json",
            dict(
                time=time.time(),
                sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),
                host=result.stdout.decode().strip(),
            ),
        )
        print(read(ticket), read(HERE / "bootstrap-sent.json"), flush=True)


if __name__ == "__main__":
    bootstrap()
