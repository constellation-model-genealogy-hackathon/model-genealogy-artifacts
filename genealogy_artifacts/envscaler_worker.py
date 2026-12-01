"""Serve published EnvScaler tasks through a network-isolated local Docker worker."""

import argparse
import hashlib
import inspect
import json
import os
import random
import selectors
import subprocess
import sys
import threading
import uuid
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic


def verifier_reward(checklist, initial, final, run_check):
    rewards = []
    for item in checklist:
        success, reward, error = run_check(
            func_code=item["check_func"], init_state=initial, final_state=final
        )
        if not success or type(reward) is not bool:
            raise RuntimeError(f"EnvScaler verifier failed: {error}")
        rewards.append(reward)
    return round(sum(rewards) / len(rewards), 4)


class EnvScalerSessions:
    def __init__(self, env_file, task_file):
        from envscaler_env.rl_non_conv_env import EnvScalerNonConvRLEnv
        from envscaler_env.utils.env_util import run_check_function

        class StrictVerifierEnv(EnvScalerNonConvRLEnv):
            def calculate_reward(
                self, checklist_with_func, init_state, pred_final_state
            ):
                return verifier_reward(
                    checklist_with_func,
                    init_state,
                    pred_final_state,
                    run_check_function,
                )

        self.env = StrictVerifierEnv(
            "train", env_items_path=env_file, task_items_path=task_file
        )
        for row in self.env.task_items:
            if isinstance(row["init_config"], str):
                row["init_config"] = json.loads(row["init_config"])
            if not row["checklist_with_func"]:
                raise ValueError(f"EnvScaler task {row['task_id']} has no verifier")
        for item in self.env.env_items.values():
            if isinstance(item["tools"], str):
                item["tools"] = json.loads(item["tools"])
        self.indices = {row["task_id"]: i for i, row in enumerate(self.env.task_items)}
        if len(self.indices) != len(self.env.task_items):
            raise ValueError("EnvScaler task IDs must be unique")
        self.sessions = {}

    def reset(self, task_id, seed):
        from copy import copy

        if len(self.sessions) >= 128:
            raise ValueError("EnvScaler session capacity exceeded")
        env = copy(self.env)
        observation, info = env.reset(seed=seed, task_index=self.indices[task_id])
        key = uuid.uuid4().hex
        self.sessions[key] = (env, random.getstate())
        return {
            "session": key,
            "introduction": info["env_introduction"],
            "tools": info["tools"],
            "task": observation,
        }

    def step(self, session, action):
        env, rng = self.sessions[session]
        name = action["name"]
        tools = {item.get("function", item)["name"] for item in env.tools}
        if name == "chat_with_user":
            content = action["arguments"].get("content")
            if not isinstance(content, str):
                return {
                    "observation": "Completion requires text content.",
                    "done": False,
                }
        elif name not in tools or name.startswith("_"):
            return {"observation": "Use a tool from the supplied list.", "done": False}
        if name != "chat_with_user":
            signature = inspect.signature(getattr(env.env_instance, name))
            try:
                signature.bind(**action["arguments"])
            except TypeError:
                return {
                    "invalid_action": True,
                    "done": False,
                    "observation": "Arguments do not match the environment function.",
                }
        response = {"tool_calls": [{"function": action}]}
        random.setstate(rng)
        observation, reward, done, truncated, _ = env.step(response)
        self.sessions[session] = (env, random.getstate())
        content = (observation or {}).get("content", "")
        if (observation or {}).get("type") == "user" and content.startswith(
            "Error: <Exception>\n"
        ):
            raise RuntimeError(f"EnvScaler execution failed: {content}")
        return {
            "observation": content,
            "done": done or truncated,
            "reward": float(reward),
        }

    def close(self, session):
        self.sessions.pop(session, None)
        return {"closed": True}


def worker():
    with redirect_stdout(sys.stderr):
        sessions = EnvScalerSessions("/bundle/environments.json", "/bundle/tasks.json")
    for line in sys.stdin:
        try:
            message = json.loads(line)
            method = {
                "reset": sessions.reset,
                "step": sessions.step,
                "close": sessions.close,
            }[message["method"]]
            with redirect_stdout(sys.stderr):
                result = method(**message["payload"])
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result), flush=True)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Sandbox:
    def __init__(self, bundle, upstream, image, timeout):
        script = Path(__file__).resolve()
        files = {
            str(p.relative_to(upstream)): digest(p) for p in upstream.rglob("*.py")
        }
        self.identity = {
            "bundle": {
                name: digest(bundle / name)
                for name in ("environments.json", "tasks.json")
            },
            "upstream": files,
            "worker": digest(script),
            "image": subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True
            ).strip(),
        }
        self.name = f"genealogy-envscaler-{uuid.uuid4().hex}"
        self.timeout = timeout
        self.lock = threading.Lock()
        self.buffer = bytearray()
        self.process = subprocess.Popen(
            [
                "docker",
                "run",
                "--rm",
                "--interactive",
                "--init",
                "--name",
                self.name,
                "--network",
                "none",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "64",
                "--memory",
                "1g",
                "--cpus",
                "2",
                "--user",
                "65534:65534",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,size=32m",
                "-v",
                f"{bundle}:/bundle:ro",
                "-v",
                f"{upstream}:/upstream:ro",
                "-v",
                f"{script}:/worker.py:ro",
                "--env",
                "PYTHONPATH=/upstream",
                self.identity["image"],
                "python",
                "-B",
                "-u",
                "/worker.py",
                "--inside",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def close(self):
        subprocess.run(
            ["docker", "rm", "-f", self.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)

    def call(self, method, payload):
        if method == "info":
            return self.identity
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError("EnvScaler sandbox exited")
            command = {"method": method, "payload": payload}
            self.process.stdin.write(json.dumps(command).encode() + b"\n")
            self.process.stdin.flush()
            with selectors.DefaultSelector() as watcher:
                watcher.register(self.process.stdout, selectors.EVENT_READ)
                deadline = monotonic() + self.timeout
                while b"\n" not in self.buffer:
                    if not watcher.select(max(0, deadline - monotonic())):
                        self.close()
                        raise TimeoutError("EnvScaler sandbox did not respond")
                    piece = os.read(self.process.stdout.fileno(), 65536)
                    if not piece:
                        raise RuntimeError(
                            "EnvScaler sandbox closed its response stream"
                        )
                    self.buffer.extend(piece)
                    if len(self.buffer) > 2_000_000:
                        self.close()
                        raise ValueError("EnvScaler sandbox response exceeds 2 MB")
            line, _, self.buffer = self.buffer.partition(b"\n")
            answer = json.loads(line)
            if "error" in answer:
                raise RuntimeError(answer["error"])
            return answer


def serve(sandbox, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            method = self.path.lstrip("/")
            if method not in {"info", "reset", "step", "close"}:
                self.send_error(404)
                return
            try:
                size = int(self.headers["Content-Length"])
                if size < 0 or size > 256_000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(size))
                result = sandbox.call(method, payload)
            except (TypeError, ValueError, RuntimeError, OSError) as error:
                self.send_error(500, str(error))
                return
            response = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"EnvScaler worker listening on port {server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        worker()
        return
    if args.bundle is None or args.upstream is None:
        parser.error("--bundle and --upstream are required")
    sandbox = Sandbox(
        args.bundle.resolve(), args.upstream.resolve(), args.image, args.timeout
    )
    try:
        serve(sandbox, args.port)
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()
