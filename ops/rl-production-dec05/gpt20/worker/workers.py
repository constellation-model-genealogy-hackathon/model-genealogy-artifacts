"""Run isolated native workers or smoke-test their bound HTTP endpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from queue import Queue, Empty
import signal
import socket
import sys
from threading import Thread
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "services"))
from worker import Sandbox, serve

IMAGE = "sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6"
PINS = {
    "rl": "71073952a5f6f454c71de679b798053252eeb22b50ce1257768adef1e3cb7186",
    "evaluation": "44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773",
}
LANES = (("rl", 0), ("evaluation", 1), ("rl", 2), ("rl", 3), ("rl", 4))


def request(port, method, payload):
    url = f"http://127.0.0.1:{port}/{method}"
    message = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(message, timeout=20) as response:
        return json.load(response)


def verify(port, partition, exercise):
    info = request(port, "info", {})
    encoded = json.dumps(
        info, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    actual = hashlib.sha256(encoded).hexdigest()
    if actual != PINS[partition] or info["image"] != IMAGE:
        raise ValueError(
            f"{partition} worker identity mismatch on port {port}: {actual}"
        )
    result = {"partition": partition, "port": port, "worker_sha256": actual}
    if exercise:
        index, tool = (
            (0, "list_departments")
            if partition == "rl"
            else (99, "get_allowed_resolution_status_values")
        )
        task = json.loads((ROOT / "workers" / f"{partition}.json").read_text())[index][
            "task_id"
        ]
        session = request(port, "reset", {"task_id": task, "seed": 8102})["session"]
        try:
            observation = request(
                port,
                "step",
                {"session": session, "action": {"name": tool, "arguments": {}}},
            )
            if (
                observation["done"]
                or observation.get("invalid_action")
                or not observation.get("observation")
            ):
                raise RuntimeError(
                    "Native read-only tool did not produce an observation"
                )
            action = {
                "name": "chat_with_user",
                "arguments": {"content": "Task Completed"},
            }
            response = request(port, "step", {"session": session, "action": action})
            if not response["done"] or not 0 <= response["reward"] <= 1:
                raise RuntimeError("Native worker did not return a terminal reward")
        finally:
            closed = request(port, "close", {"session": session})
            if not closed.get("closed"):
                raise RuntimeError("Native session did not close")
        result.update(resets=1, native_tools=1, native_terminals=1, closes=1)
    return result


def check(base, exercise):
    with ThreadPoolExecutor(max_workers=len(LANES)) as pool:
        futures = [
            pool.submit(verify, base + delta, key, exercise) for key, delta in LANES
        ]
        return {"image": IMAGE, "workers": [future.result() for future in futures]}


def prepare_container_inputs():
    """Allow the sandbox UID to read only its inputs beneath a private directory."""
    services = ROOT / "services"
    services.chmod(0o700)
    worker = services / "worker.py"
    worker.chmod(worker.stat().st_mode | 0o004)
    for name in ("upstream", "rl-bundle", "evaluation-bundle"):
        source = services / name
        for path in (source, *source.rglob("*")):
            path.chmod(path.stat().st_mode | (0o005 if path.is_dir() else 0o004))


def run(base, smoke):
    prepare_container_inputs()
    with ExitStack() as stack:
        errors = Queue()
        boxes = []
        for key, delta in LANES:
            port = base + delta
            with socket.socket() as unused:
                unused.bind(("127.0.0.1", port))
            box = Sandbox(
                ROOT / "services" / f"{key}-bundle",
                ROOT / "services" / "upstream",
                IMAGE,
                15,
            )
            stack.callback(box.close)
            boxes.append(box)

            def listen(sandbox, target):
                try:
                    serve(sandbox, target)
                except BaseException as exc:
                    errors.put(exc)

            Thread(target=listen, args=(box, port), daemon=True).start()
        stop = monotonic() + 30
        while True:
            if not errors.empty():
                raise errors.get_nowait()
            try:
                checks = check(base, False)
                break
            except URLError:
                if monotonic() >= stop:
                    raise
                sleep(0.1)
        if smoke:
            checks = check(base, True)
        print(json.dumps(checks), flush=True)
        if not smoke:
            while True:
                if any(box.process.poll() is not None for box in boxes):
                    raise RuntimeError("A dedicated native container exited")
                try:
                    raise errors.get(timeout=1)
                except Empty:
                    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "check", "smoke"))
    parser.add_argument("--base", type=int, default=18869)
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    if args.mode == "check":
        print(json.dumps(check(args.base, False)))
    else:
        run(args.base, args.mode == "smoke")
