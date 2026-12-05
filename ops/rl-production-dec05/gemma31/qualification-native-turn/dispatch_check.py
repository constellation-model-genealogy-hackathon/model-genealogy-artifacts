"""Exercise TP2 trainer dispatch and both resident greedy evaluations on 16 CPU/Gloo ranks."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import tempfile

import torch
import torch.distributed as dist
import yaml
from genealogy_artifacts import posttrain_expert_rollout as parallel
from genealogy_artifacts import posttrain_zero3 as zero
from genealogy_artifacts.posttrain_data import Task, load_source, stage_batches
from genealogy_artifacts.posttrain_graph_decode import GraphSampler
from genealogy_artifacts.posttrain_rollouts import eos_ids, trim_responses

base = Path(__file__).resolve().parent
profile = base.parent / "candidate-native-tool-turn-incident/profile"
recipe = yaml.safe_load((profile / "recipes/gemma-31b-large-250m-each.yaml").read_bytes())
stage = recipe["stages"][0]
assert stage["rollout_action_format"] == "gemma_native_tool_turn_json"
source = dict(recipe["datasets"]["rl"], path=str(profile/"workers/rl.json"))
draw = next(iter(stage_batches(stage, {"rl":load_source(source,None,None)}, recipe["seed"])))
tasks = [Task(t["task_id"], []) for t in json.loads((profile/"workers/evaluation.json").read_bytes())]

class Tokenizer:
    eos_token_id = 1
    def convert_tokens_to_ids(self, token):
        assert token == "<tool_call|>"
        return 49
    def convert_ids_to_tokens(self, token):
        assert token == 49
        return "<tool_call|>"

class Model:
    device = torch.device("cpu")
    config = SimpleNamespace(model_type="gemma4_unified_text")
    generation_config = SimpleNamespace(eos_token_id=1)
    def eval(self): return self

def host(rank, init):
    os.environ.update(LOCAL_RANK=str(rank % 8), LOCAL_WORLD_SIZE="8")
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=16)
    try:
        mesh = zero.Mesh()
        collective = zero.CollectiveRollouts(mesh, Model(), Tokenizer(), None)
        assert eos_ids(collective.model, collective.tokenizer) == [1]
        calls = []
        def local_decode(sampler, model, tok, prompts, cap, temp):
            assert sampler.stops == [1, 49]
            calls.append((rank, temp))
            return trim_responses([[48, 23, 49, 48, 57, 49, 1] for _ in prompts], sampler.stops)
        def checked_train(model, tok, local, spec, *, sampler, **opts):
            assert spec["rollout_action_format"] == "gemma_native_tool_turn_json" and opts["temperature"] == .8
            sampled = sampler(model, tok, [[22]], 7, .8)
            assert sampled == [([48, 23, 49], False)]
            return [SimpleNamespace(task=t, reward=0., mask=[1], truncated=False) for t in local]
        def checked_eval(model, tok, local, spec, *, sampler, **opts):
            assert spec["rollout_action_format"] == "gemma_native_tool_turn_json" and opts["temperature"] == 0
            assert sampler.keywords["stops"] == [1, 49]
            return [SimpleNamespace(task=t, reward=0., mask=[1], truncated=False) for t in local]
        with patch.object(GraphSampler, "__call__", local_decode), patch.object(parallel, "rollout", checked_train):
            rows = parallel.sharded_rollout(collective, draw if rank == 0 else None, stage, recipe["seed"])
        assert calls == [(rank, .8)]
        if rank == 0:
            assert [row.task.key for row in rows] == [t.key for _, t in draw for _ in range(8)]
        with patch.object(zero, "rollout", checked_eval):
            for phase in ("initial", "final"):
                rng = torch.get_rng_state().clone()
                metrics = collective.evaluate(SimpleNamespace(**recipe), {"evaluation": tasks} if rank == 0 else None, phase)
                assert metrics["evaluation"]["task_ids"] == [t.key for t in tasks]
                assert torch.equal(torch.get_rng_state(), rng)
        if rank == 0:
            (base / "dispatch-verified.json").write_text(json.dumps(dict(
                action_format=stage["rollout_action_format"], runtime_source="8603306dd81afff24a8708b519fe7278e83ee765",
                gloo_ranks=16, logical_hosts=2, local_world=8, tp=2, train_episodes=256,
                parent_evaluation=299, final_evaluation=299, default_stops=[1], tool_turn_stops=[1,49],
                control="ordinary trainer dispatch with injected decoded tokens; no physical decoder timing",
            ))+"\n")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(host, args=("file://"+tmp+"/gloo",), nprocs=16, start_method="fork")
