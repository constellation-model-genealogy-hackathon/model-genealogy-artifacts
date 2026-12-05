"""Exercise the real trained parent and native worker on CPU without entering the production process group."""
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import requests
import torch
import yaml
from transformers import AutoTokenizer
from genealogy_artifacts import posttrain_rollouts as roll
from genealogy_artifacts.posttrain_data import load_source, stage_batches
from genealogy_artifacts.posttrain_weights import load_frozen_evaluation_parent

job = Path("/srv/gemma31-rl/job")
base = Path(__file__).resolve().parent
endpoint = "gemma-31b-large-250m-each"
sys.path.insert(0, str(job))
import workers

host = int(sys.argv[1])
diagnostic = len(sys.argv) > 2 and sys.argv[2] == "inspect"
wrapped = len(sys.argv) > 2 and sys.argv[2] == "wrapped"
profile = Path(os.environ["QUALIFIED_PROFILE"]) if "QUALIFIED_PROFILE" in os.environ else job
port = 38899 if profile != job else 38889 if wrapped else 38879 if diagnostic else 38869
parent = job / "parents" / endpoint
expected = json.loads((job.parent / "logs/parent.verified.json").read_bytes())["fingerprint"]
assert expected == "b173b3dd935ebfff19d7816cae86fa8a78ad71930e111f1ef1d21cd795ef78da"
assert not torch.cuda.is_available()
torch.set_num_threads(24)
tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
model = load_frozen_evaluation_parent(parent, torch.device("cpu"))
assert model.dtype == torch.bfloat16
parser = roll.GemmaToolAction(tokenizer, native_feedback=True, wrapped_json=True) if wrapped else roll.GemmaToolAction(tokenizer, native_feedback=True)
assert roll.eos_ids(model, tokenizer) == [1] and (parser.open, parser.close) == (48, 49)
stops = [1, parser.close]
recipe_path = profile / "recipes" / (endpoint + ".yaml")
recipe = yaml.safe_load(recipe_path.read_bytes())
src = dict(recipe["datasets"]["rl"], path=str(job / "workers/rl.json"), url=f"http://127.0.0.1:{port}")
src.pop("replica_urls")
tasks = load_source(src, None, None)
batch = next(iter(stage_batches(recipe["stages"][0], {"rl": tasks}, recipe["seed"])))
cases = []
record = dict(parent=expected, worker=src["worker_sha256"], device="cpu", dtype="bfloat16",
              generation_stops=[1], tool_turn_stops=stops, cases=cases, qualified=False, wrapped_json=wrapped)
def write():
    temp = base / "closed-loop.partial"
    temp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temp, base / "closed-loop.json")

bundle = base / "input-bundle"
bundle.mkdir(exist_ok=True)
bundle.chmod(0o755)
for filename in ("environments.json", "tasks.json"):
    target = bundle / filename
    shutil.copyfile(profile / "services/rl-bundle" / filename, target)
    target.chmod(0o444)
with closing(workers.Sandbox(bundle, job / "services/upstream", workers.IMAGE, 15)) as sandbox:
    # The production observer selects containers by name. Keep this CPU-only session out of its counts.
    name = "gemma31-cpu-tool-qualification-incident" if profile != job else "gemma31-cpu-tool-qualification-wrapped" if wrapped else "gemma31-cpu-tool-qualification-inspect" if diagnostic else "gemma31-cpu-tool-qualification"
    deadline = monotonic() + 20
    while subprocess.run(["docker", "inspect", sandbox.name], capture_output=True).returncode:
        if monotonic() >= deadline or sandbox.process.poll() is not None:
            raise RuntimeError("Qualification worker did not start")
        sleep(.1)
    subprocess.run(["docker", "rename", sandbox.name, name], check=True)
    sandbox.name = name
    fingerprint = sha256(json.dumps(sandbox.identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    assert fingerprint == src["worker_sha256"]
    Thread(target=workers.serve, args=(sandbox, port), daemon=True).start()
    original = roll.request_worker
    write()
    order = (5, 0, 12, 16, 22, 28) if host == 0 else (1, 6, 9, 15, 21, 27)
    if diagnostic:
        order = (5, 3, 10, 19)
    for index in order:
        calls, offered = [], set()
        def inspect(client, agent, method, **payload):
            reply = original(client, agent, method, **payload)
            if method == "reset":
                offered.update(t.get("function", t)["name"] for t in reply["tools"])
            elif method == "step":
                action = payload["action"]
                calls.append(dict(name_sha256=sha256(action["name"].encode()).hexdigest(),
                                  offered=action["name"] in offered, done=reply["done"],
                                  native_reward=reply.get("reward"), invalid=bool(reply.get("invalid_action")),
                                  observation_sha256=sha256(str(reply["observation"]).encode()).hexdigest()))
            return reply
        case = dict(draw_index=index, turns=[])
        cases.append(case)
        with requests.Session() as client, ExitStack() as sessions, patch.object(roll, "request_worker", inspect):
            client.trust_env = False
            seed = (recipe["seed"] + 1) * 1_000_000 + index * 8
            live = roll.initial_trajectory(batch[index][1], tokenizer, client, sessions, seed)
            torch.manual_seed(recipe["seed"] + index)
            had_feedback = False
            for turn in range(1, 5):
                captured = base.parent / "inspect/sample-5-1.private.json"
                if wrapped and host == 0 and index == 5 and turn == 1 and captured.is_file():
                    ids=json.loads(captured.read_bytes())
                    assert sha256(json.dumps(ids).encode()).hexdigest() == "57bdc8a265505a64386c336fc11466ccf43ed51eb41a34d1f84b17fdb536a344"
                    capped=False
                else:
                    ids, capped = roll.sample(model, tokenizer, [live.tokens], 192, .8, synced_gpus=False, stops=stops)[0]
                row = dict(turn=turn, tokens=len(ids), close=ids[-1], cap=capped,
                           sampled_sha256=sha256(json.dumps(ids).encode()).hexdigest())
                row["first_token"] = ids[0]
                row["open_positions"] = [i for i, token in enumerate(ids) if token == parser.open]
                row["close_positions"] = [i for i, token in enumerate(ids) if token == parser.close]
                if diagnostic or profile != job:
                    (base/f"sample-{index}-{turn}.private.json").write_text(json.dumps(ids))
                    try:
                        parser(ids, stops)
                    except (TypeError, KeyError, ValueError) as exc:
                        row["native_parse_error"] = str(exc)[:150]
                case["turns"].append(row)
                if capped or ids[-1] not in stops:
                    write()
                    break
                before, count = len(live.tokens), len(calls)
                done = roll.stop_or_advance(live, tokenizer, client, ids, capped, turn, 16384, stops, native_parser=parser)
                assert live.tokens[before:before+len(ids)] == ids and all(live.mask[before:before+len(ids)])
                assert not any(live.mask[before+len(ids):])
                call = calls[-1] if len(calls) > count else None
                row.update(native_call=call, feedback_positions=len(live.tokens)-before-len(ids),
                           sample_mask_exact=True, feedback_mask_exact=True)
                if done and call and call["done"]:
                    assert live.reward == call["native_reward"]
                if had_feedback and ids[0] == parser.open and ids[-1] == parser.close and call and call["offered"] and not call["invalid"] and call["native_reward"] is not None:
                    record["qualified"] = True
                if call and not call["done"] and row["feedback_positions"]:
                    had_feedback = True
                write()
                if done or record["qualified"]: break
        if record["qualified"]: break
    write()
