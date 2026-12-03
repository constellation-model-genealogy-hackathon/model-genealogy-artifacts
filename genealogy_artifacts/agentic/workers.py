"""Private subprocess worker for logged turns and native ScienceWorld episodes."""

import json
import os
import select
import subprocess
import sys
from contextlib import redirect_stdout
from importlib.metadata import version

from ..judge_policy import KNOWLEDGE_AGENT
from ..recipe import canonical, checksum, identity
from .environments import Alfred, ApplicationWorld, observation, text_action_tool
from .sources import LOGGED, match_reference
from .toolsandbox import ToolSandbox

SCIENCEWORLD_JAR = "f4e1fdce0cdabe1bab7128a7e78ea820210d9db3c28d7272bcbbc3f3a1c5f0d7"
SCIENCEWORLD_VERSION = "1.2.3"
SCIENCEWORLD_TOOLS = text_action_tool(
    "scienceworld_action", "Perform a text action in the ScienceWorld simulator."
)
ENVIRONMENTS = {
    "alfworld": Alfred,
    "appworld": ApplicationWorld,
    "toolsandbox": ToolSandbox,
}
RUNNERS = LOGGED | {"scienceworld"} | ENVIRONMENTS.keys()
RPC_BYTES = 8 << 20


class LoggedTurn:
    def __init__(self, start, reference, *, defer_verdict=False):
        self.start = start
        self.reference = reference
        self.defer_verdict = defer_verdict
        self.verdict = None

    def reset(self):
        return self.start

    def step(self, actions, content):
        if self.defer_verdict:
            return {"terminal": True, "messages": []}
        expected = self.reference.get("calls") or []
        match = match_reference(
            actions, expected, unordered=self.reference.get("unordered", False)
        )
        text = (content or "").strip()
        text_reference = self.reference.get("exact_text")
        if text_reference:
            observation = text_reference["observation_sha256"]
            grounded = any(
                msg["role"] == "tool" and identity(msg["content"]) == observation
                for msg in self.start["messages"]
            )
            text_passes = grounded and text in text_reference["allowed_answers"]
        else:
            text_passes = not text
        if not expected and not text_reference:
            self.verdict = {"success": False, "disposition": "ungradable"}
        elif text and not text_reference:
            self.verdict = {"success": False, "disposition": "unverified_text"}
        else:
            self.verdict = {
                "success": match and text_passes,
                "criteria": {
                    "reference_action": match,
                    **({"verified_text": text_passes} if text_reference else {}),
                },
            }
        return {"terminal": True, "messages": []}

    def grade(self):
        return self.verdict

    def close(self):
        pass


def science_assets():
    from pathlib import Path

    import scienceworld

    digest = checksum(Path(scienceworld.__file__).with_name("scienceworld.jar"))
    if version("scienceworld") != SCIENCEWORLD_VERSION or digest != SCIENCEWORLD_JAR:
        raise ValueError("ScienceWorld package or JAR differs from the runner lock")
    return {"version": SCIENCEWORLD_VERSION, "jar_sha256": digest}


class ScienceWorld:
    def __init__(self, start):
        from scienceworld import ScienceWorldEnv

        science_assets()
        self.task = start
        self.env = ScienceWorldEnv("", envStepLimit=start["step_limit"])
        self.verdict = None

    def reset(self):
        task, variation = self.task["task"], self.task["variation"]
        limit = self.task["step_limit"]
        if type(variation) is not int or type(limit) is not int or not 0 < limit <= 512:
            raise ValueError("Invalid ScienceWorld variation or step limit")
        if task not in self.env.get_task_names():
            raise ValueError("Unknown ScienceWorld task")
        self.env.load(task, variation, generateGoldPath=False)
        if variation not in self.env.get_variations_train():
            raise ValueError("ScienceWorld variation is outside train")
        observation, info = self.env.reset()
        return {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{info['taskDesc']}\n\nInitial observation:\n{observation}"
                    ),
                }
            ],
            "tools": SCIENCEWORLD_TOOLS,
        }

    def step(self, actions, content):
        messages = []
        for action in actions:
            if not self.verdict:
                feedback, _, terminal, info = self.env.step(
                    action["arguments"]["action"]
                )
                if terminal:
                    native = self.env.server.getCompleted()
                    capped = info["moves"] > self.task["step_limit"]
                    self.verdict = {
                        "success": bool(native and info["score"] == 100 and not capped),
                        "criteria": {
                            "native_completed": native,
                            "score": info["score"],
                            "moves": info["moves"],
                            "step_limit_exceeded": capped,
                        },
                    }
            else:
                feedback = "Episode already terminated."
            messages.append(observation(action, feedback))
        if not actions and not self.verdict:
            self.verdict = {"success": False, "disposition": "ended_before_success"}
        return {"terminal": self.verdict is not None, "messages": messages}

    def grade(self):
        return self.verdict

    def close(self):
        self.env.close()


def execute_native_actions(episode, actions, content):
    messages = []
    for i, action in enumerate(actions):
        result = episode.step([action], content)
        messages.extend(result["messages"])
        if result["terminal"]:
            break
    result["messages"] = messages
    if i + 1 < len(actions):
        result["unexecuted"] = [action["id"] for action in actions[i + 1 :]]
    return result


def serve():
    episode = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with redirect_stdout(sys.stderr):
                    op = request["method"]
                    if op == "health":
                        source = request["source"]
                        if source not in RUNNERS:
                            raise ValueError("Runner unavailable")
                        value = science_assets() if source == "scienceworld" else {}
                    elif op == "reset" and episode is None:
                        source = request["source"]
                        if source == "scienceworld":
                            episode = ScienceWorld(request["start"])
                        elif source in ENVIRONMENTS:
                            episode = ENVIRONMENTS[source](request["start"])
                        elif source in LOGGED:
                            episode = LoggedTurn(
                                request["start"],
                                request["reference"],
                                defer_verdict=source == KNOWLEDGE_AGENT,
                            )
                        else:
                            raise ValueError("Runner unavailable")
                        value = episode.reset()
                    elif op == "step":
                        actions, content = request["actions"], request["content"]
                        if isinstance(episode, LoggedTurn) or not actions:
                            value = episode.step(actions, content)
                        else:
                            value = execute_native_actions(episode, actions, content)
                    elif op == "grade":
                        value = episode.grade()
                    elif op == "close":
                        break
                    else:
                        raise ValueError("Unexpected worker operation")
                reply = {"result": value}
            except Exception as error:
                reply = {"error": f"{type(error).__name__}: {error}"}
            print(canonical(reply), flush=True)
    finally:
        if episode is not None:
            episode.close()


class WorkerError(RuntimeError):
    pass


class Worker:
    """One deterministic local session per private worker process."""

    def __init__(self, timeout=60):
        environment = {
            key: os.environ[key]
            for key in ("PATH", "JAVA_HOME", "PYTHONPATH")
            if key in os.environ
        }
        self.process = subprocess.Popen(
            [sys.executable, "-m", __name__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
            start_new_session=True,
        )
        self.timeout = timeout

    def call(self, method, **payload):
        import time

        try:
            data = (canonical({"method": method, **payload}) + "\n").encode()
            if len(data) > RPC_BYTES:
                raise WorkerError("Worker request exceeds the RPC limit")
            self.process.stdin.write(data)
            self.process.stdin.flush()
            deadline = time.monotonic() + self.timeout
            reply = bytearray()
            while b"\n" not in reply:
                remaining = max(0, deadline - time.monotonic())
                if not select.select([self.process.stdout], [], [], remaining)[0]:
                    raise WorkerError(f"Worker timeout during {method}")
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk or len(reply) + len(chunk) > RPC_BYTES:
                    raise WorkerError(
                        f"Missing or oversized worker result during {method}"
                    )
                reply.extend(chunk)
            result = json.loads(reply)
        except (OSError, ValueError) as error:
            raise WorkerError(f"Invalid worker result during {method}") from error
        if "error" in result:
            raise WorkerError(result["error"])
        return result["result"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        import signal

        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        finally:
            self.process.stdout.close()


if __name__ == "__main__":
    serve()
