"""Typed local adapters for the ALFWorld and AppWorld native simulators."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..recipe import checksum
from .sources import adapt_tool_names


def text_action_tool(name, description):
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "minLength": 1, "maxLength": 512},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def observation(action, content):
    return {
        "role": "tool",
        "tool_call_id": action["id"],
        "name": action["name"],
        "content": content,
    }


class Alfred:
    """A single frozen ALFWorld training game using the native TextWorld wrapper."""

    def __init__(self, start):
        self.start = start
        self.env = None
        self.verdict = None

    def reset(self):
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        game = Path(self.start["game"])
        if game.name != "game.tw-pddl" or checksum(game) != self.start["game_sha256"]:
            raise ValueError("ALFWorld game does not match the task lock")
        limit = self.start["step_limit"]
        if type(limit) is not int or not 0 < limit <= 512:
            raise ValueError("Invalid ALFWorld game limit")
        registration = textworld.gym.register_games(
            [str(game)],
            textworld.EnvInfos(won=True, lost=True, admissible_commands=True),
            batch_size=1,
            asynchronous=False,
            max_episode_steps=limit,
            wrappers=[AlfredDemangler(shuffle=False)],
        )
        self.env = textworld.gym.make(registration)
        self.env.seed(self.start["seed"])
        (initial,), _ = self.env.reset()
        return {
            "messages": [{"role": "user", "content": initial}],
            "tools": text_action_tool(
                "alfworld_action", "Act in the ALFWorld simulator."
            ),
        }

    def step(self, actions, content):
        messages = []
        for action in actions:
            if self.verdict:
                feedback = "Episode already terminated."
            else:
                (feedback,), (_,), (done,), info = self.env.step(
                    [action["arguments"]["action"]]
                )
                if done:
                    (won,), (lost,) = info["won"], info["lost"]
                    self.verdict = {
                        "success": bool(won),
                        "criteria": {
                            "native_win": bool(won),
                            "native_loss": bool(lost),
                        },
                    }
            messages.append(observation(action, feedback))
        if not actions and not self.verdict:
            self.verdict = {"success": False, "disposition": "ended_before_success"}
        return {"terminal": self.verdict is not None, "messages": messages}

    def grade(self):
        return self.verdict

    def close(self):
        if self.env is not None:
            self.env.close()


class ApplicationWorld:
    """Expose the native API schemas without permitting freeform Python actions."""

    def __init__(self, start):
        self.start = start
        self.world = None
        self.output = None
        self.terminal = False

    def reset(self):
        from appworld import AppWorld
        from appworld.common.path_store import path_store
        from appworld.task import load_task_ids

        task = self.start["task"]
        self.output = TemporaryDirectory(prefix="agentic-appworld-")
        output_root = Path(self.output.name)
        data_root = (Path(self.start["root"]) / "data").resolve()
        if checksum(data_root / "datasets/train.txt") != self.start["train_sha256"]:
            raise ValueError("AppWorld train list does not match the task lock")
        (output_root / "data").symlink_to(data_root, target_is_directory=True)
        path_store.update_root(str(output_root))
        if task not in load_task_ids("train"):
            raise ValueError("AppWorld task is outside the pinned train root")
        self.world = AppWorld(
            task_id=task,
            experiment_name=Path(self.output.name).name,
            remote_apis_url=None,
            remote_environment_url=None,
            remote_mcp_url=None,
            remote_docker=False,
            random_seed=self.start["seed"],
            max_interactions=self.start["step_limit"],
            allow_datetime_change=False,
            load_ground_truth=True,
        )
        upstream = self.world.task.api_docs.function_calling()
        public = [
            tool for tool in upstream if self.is_available(tool["function"]["name"])
        ]
        tools, names = adapt_tool_names(public)
        self.names = {alias: original for original, alias in names.items()}
        return {
            "messages": [{"role": "user", "content": self.world.task.instruction}],
            "tools": tools,
        }

    def is_available(self, name):
        app, api = name.split("__", 1)
        return (
            app in self.world.apis
            and api in self.world.apis[app]
            and app != "admin"
            and not api.startswith("_")
        )

    def step(self, actions, content):
        messages = []
        for action in actions:
            if self.terminal:
                feedback = "Episode already terminated."
            else:
                app, api = self.names[action["name"]].split("__", 1)
                # Both names come from the local native schema. Values are passed as
                # Python literals, so model content cannot introduce a code expression.
                if not app.isidentifier() or not api.isidentifier():
                    raise ValueError("Invalid AppWorld API name")
                arguments = action["arguments"]
                if any(
                    name.startswith("_") or name == "raise_on_failure"
                    for name in arguments
                ):
                    raise ValueError(
                        "AppWorld control arguments are unavailable to teachers"
                    )
                feedback = self.world.execute(
                    f"print(apis.{app}.{api}(**{arguments!r}))"
                )
                self.terminal = self.world.task_completed()
            messages.append(observation(action, feedback))
        if not actions:
            self.terminal = True
        return {"terminal": self.terminal, "messages": messages}

    def grade(self):
        tracker = self.world.evaluate()
        return {
            "success": bool(tracker.success and tracker.num_tests > 0),
            "criteria": {
                "passed": tracker.pass_count,
                "failed": tracker.fail_count,
                "tests": tracker.num_tests,
            },
        }

    def close(self):
        try:
            if self.world is not None:
                self.world.close()
        finally:
            if self.output is not None:
                self.output.cleanup()
