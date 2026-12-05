"""Receive the 400M parent on the GPT head while the incumbent finishes evaluation."""

import fcntl
import json
import os
import shlex
import subprocess
import time

from controller import BASE, D, SPECS, folder, production_profile, put, read, remote, save, selection, sha, utc
from reused_pair import guest_cutoff


def main():
    lane = "gpt"
    loc = folder(lane)
    done = loc / "offline-parent-verified-0.json"
    if done.exists():
        return
    with (loc / "offline-parent-copy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (spec := selection(lane)):
            if time.time() >= guest_cutoff():
                raise TimeoutError("Parent was not released within this assignment")
            time.sleep(12)
        endpoint = spec["endpoint"]
        if endpoint != "gemma-31b-large-100m-each":
            raise ValueError("The incumbent host preparation is bound to the elected 400M parent")
        profile = production_profile(lane)
        raw = (profile / "profile.tgz").read_bytes()
        checksum = read(profile / "profile.json")["archive_sha256"]
        if sha(raw) != checksum:
            raise ValueError("Receiver CPU verification package differs from the selected release")
        ingress = BASE + "/ingress"
        remote(lane, 0, "umask 077 && mkdir -p " + ingress + "/.verify-parent")
        put(lane, 0, ingress + "/.verify-parent/profile.tgz", raw)
        args = [
            endpoint, spec["fingerprint"], spec["pointer_sha256"], spec["sft_execution_recipe"],
            checksum, str(int(guest_cutoff())),
        ]
        start = dict(utc=utc(), instance=SPECS[lane][0], endpoint=endpoint, fingerprint=spec["fingerprint"],
                     source_readback=spec["source_readback"], rate_limit_kib_s=32000)
        save(loc / "offline-parent-start-0.json", start)
        script = (D / "control/preload_lower.sh").read_bytes()
        args = shlex.join(["/bin/bash", "-s", "--", *args])
        while time.time() < guest_cutoff():
            try:
                response = remote(lane, 0, args, input=script, timeout=max(30, guest_cutoff()-time.time()))
                proof = json.loads(response)
                if (proof["fingerprint"], proof["endpoint"], proof["sft_recipe"]) != (
                    spec["fingerprint"], endpoint, spec["sft_execution_recipe"]
                ):
                    raise ValueError("Staged receiver readback differs from the elected parent")
                save(done, dict(**start, finished_utc=utc(), proof=proof))
                return
            except (ConnectionError, RuntimeError, subprocess.TimeoutExpired) as exc:
                save(loc / "offline-parent-error-0.json", dict(utc=utc(), error=str(exc)))
                time.sleep(20)
        raise TimeoutError("Receiver preparation exceeded the assigned lease")


if __name__ == "__main__":
    os.umask(0o077)
    main()
