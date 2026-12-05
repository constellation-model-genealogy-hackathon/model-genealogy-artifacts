"""Compare the full 299-case evaluator on 16 local Gloo ranks."""

import json, os, random, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import torch.distributed as dist
from genealogy_artifacts import posttrain_zero3 as z, posttrain_rollouts as roll
from genealogy_artifacts.posttrain_data import Task


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, *, add_generation_prompt, **kw):
        return (
            [1, 6, 2, 42, 9]
            if len(messages) == 3
            else [1, 6, 2]
            if len(messages) == 2
            else [1, 6, 9]
        )

    def encode(self, *args, **kw):
        return [42]

    def decode(self, ids, **kw):
        if 10 in ids:
            return '{"name":"read","arguments":{}}'
        if 11 in ids:
            return '{"name":"chat_with_user","arguments":{"content":"Task Completed"}}'
        return "observation"


class Policy:
    device = torch.device("cpu")
    config = SimpleNamespace(model_type="gemma4_text", eos_token_id=2)
    generation_config = SimpleNamespace(eos_token_id=2)

    def eval(self):
        return self

    def generate(self, ids, **kw):
        assert not kw["do_sample"]
        suffix = [[11 if 42 in row.tolist() else 10, 2] for row in ids]
        return torch.cat([ids, torch.tensor(suffix)], dim=1)


def evaluate(mesh, distributed):
    active = set()
    events = []
    tapes = {}
    cases = [
        Task(
            str(i),
            [],
            agent={"url": "local", "max_turns": 3, "max_observation_tokens": 8},
        )
        for i in range(299)
    ]
    recipe = SimpleNamespace(
        seed=8102,
        stages=[
            {
                "rollout_backend": "tensor_parallel_envscaler"
                if distributed
                else "transformers"
            }
        ],
        evaluations={
            "heldout": dict(context=512, limit=299, batch_size=32, max_new_tokens=4)
        },
        datasets={"heldout": {"kind": "envscaler"}},
    )

    def native(client, agent, method, **kw):
        case = kw.get("task_id", kw.get("session"))
        events.append((case, method))
        if method == "reset":
            assert case not in active and kw["seed"] == 8102 + int(case)
            active.add(case)
            return dict(session=case, introduction="Retrieve", tools=[], task=case)
        assert case in active
        if method == "close":
            active.remove(case)
            return {"closed": True}
        terminal = kw["action"]["name"] == "chat_with_user"
        return dict(
            done=terminal,
            reward=float(terminal and int(case) % 3 == 0),
            observation="record",
        )

    def collect(*args, **kw):
        items = roll.rollout(*args, **kw)
        for row in items:
            tapes[row.task.key] = [
                row.tokens,
                row.mask,
                row.reward,
                row.truncated,
                row.stop_reason,
            ]
        return items

    sampler = z.CollectiveRollouts(mesh, Policy(), Tokenizer(), "2026-12-04")
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with (
        patch.object(roll, "request_worker", native),
        patch.object(z, "rollout", collect),
    ):
        metrics = sampler.evaluate(
            recipe, {"heldout": cases} if mesh.rank == 0 else None, "initial"
        )
    assert (
        not active
        and before[0] == random.getstate()
        and torch.equal(before[2], torch.get_rng_state())
    )
    assert np.array_equal(before[1][1], np.random.get_state()[1])
    rows = mesh.gather([tapes, events])
    counts = None
    if mesh.rank == 0:
        counts = [sum(m == "reset" for _, m in e) for _, e in rows]
        return (
            metrics,
            {k: v for d, _ in rows for k, v in d.items()},
            sorted(t for _, e in rows for t in e),
        ), counts
    return None, None


def run(rank, rendezvous):
    os.environ.update(LOCAL_RANK=str(rank % 8), LOCAL_WORLD_SIZE="8")
    dist.init_process_group("gloo", rank=rank, world_size=16, init_method=rendezvous)
    try:
        mesh = z.Mesh(host_groups=False)
        old, old_counts = evaluate(mesh, False)
        new, new_counts = evaluate(mesh, True)
        if rank == 0:
            assert old == new and len(new[1]) == 299 and all(new_counts)
            assert len(new[2]) == 299 * 4
            Path(__file__).with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        cases=299,
                        tool_and_terminal_calls=598,
                        closes=299,
                        matched_all_native_transcripts_masks_rewards_ordinal_seeds_and_metrics=True,
                        rng_restored=True,
                        source_cases_per_rank=old_counts,
                        selected_cases_per_rank=new_counts,
                    ),
                    indent=2,
                )
                + "\n"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(
            run, args=("file://" + tmp + "/rendezvous",), nprocs=16, start_method="fork"
        )
