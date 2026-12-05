"""Read the trained parent's exact tokenizer and exercise the deployed observation splice."""

import base64, gzip, hashlib, json, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
from datetime import datetime, timezone

D = Path(__file__).resolve().parents[1]
R = D.parents[1]
pkg = (
    Path(sys.argv[3])
    if len(sys.argv) > 3
    else D / "selected-worker-cb48c80f/profile/runtime"
)
sys.path.insert(0, str(pkg))
from transformers import AutoTokenizer, GenerationConfig
from genealogy_artifacts.posttrain_rollouts import (
    eos_ids,
    observation_tokens,
    chat_ids,
    stop_or_advance,
    Trajectory,
)


def check_masked_turn(tokenizer, stops, turn):
    model_prompt = chat_ids(
        tokenizer, [{"role": "user", "content": "Simple test."}], generate=True
    )
    task = SimpleNamespace(agent={"max_turns": 24, "max_observation_tokens": 1024})
    result = []
    for terminal in (False, True):
        for ending in (stops[0], turn, None):
            tr = Trajectory(
                task,
                model_prompt.copy(),
                [False] * len(model_prompt),
                session="fixture",
            )
            tokens = tokenizer.encode(
                '{"name":"lookup","arguments":{}}', add_special_tokens=False
            )
            if ending is not None:
                tokens.append(ending)
            reply = {"done": terminal, "observation": "Native result.", "reward": 0.375}
            with patch(
                "genealogy_artifacts.posttrain_rollouts.request_worker",
                return_value=reply,
            ) as worker:
                done = stop_or_advance(
                    tr, tokenizer, None, tokens, False, 1, 16384, stops
                )
                assert worker.call_count == 1 and worker.call_args.kwargs["action"] == {
                    "name": "lookup",
                    "arguments": {},
                }
            continuation = (
                []
                if terminal
                else observation_tokens(
                    tokenizer, reply["observation"], 1024, stops, tokens[-1]
                )
            )
            assert tr.tokens == model_prompt + tokens + continuation
            assert tr.mask == [False] * len(model_prompt) + [True] * len(tokens) + [
                False
            ] * len(continuation)
            assert done == terminal and tr.reward == (
                reply["reward"] if terminal else 0
            )
            result.append(
                dict(
                    last_sampled=ending,
                    terminal=terminal,
                    generated_loss_mask_preserved=True,
                    masked_feedback=len(continuation),
                    worker_raw_reward=tr.reward,
                )
            )
    return result


def main(archive, out):
    record = json.load(gzip.open(archive, "rt"))
    config = record["private_sidecars"]
    hashes = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        dest = Path(tmp)
        for n in (
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            raw = base64.b64decode(config[n], validate=True)
            (dest / n).write_bytes(raw)
            hashes[n] = hashlib.sha256(raw).hexdigest()
        tokenizer = AutoTokenizer.from_pretrained(dest, local_files_only=True)
        gen = GenerationConfig.from_pretrained(dest, local_files_only=True)
        stops = eos_ids(SimpleNamespace(generation_config=gen), tokenizer)
        messages = [
            {"role": "user", "content": "."},
            {"role": "assistant", "content": "."},
        ]
        rendered = chat_ids(tokenizer, messages)
        turn = tokenizer.convert_tokens_to_ids("<turn|>")
        through = chat_ids(
            tokenizer,
            [
                *messages,
                {"role": "user", "content": "Tool observation:\nNative result."},
            ],
            generate=True,
        )
        split = len(rendered) - rendered[::-1].index(turn)
        assert rendered[:split] == through[:split]
        rows = []
        for previous in sorted(
            set([turn, stops[-1], tokenizer.encode("x", add_special_tokens=False)[-1]])
        ):
            try:
                result = observation_tokens(
                    tokenizer, "Native result.", 1024, stops, previous
                )
            except ValueError as err:
                rows.append(dict(previous=previous, status="error", error=str(err)))
            else:
                expected = ([] if previous == turn else [turn]) + through[split:]
                assert result == expected
                rows.append(
                    dict(
                        previous=previous,
                        status="ok",
                        continuation_tokens=len(result),
                        ids=result,
                        matches_full_template=True,
                    )
                )
        controls = (
            check_masked_turn(tokenizer, stops, turn)
            if all(x["status"] == "ok" for x in rows)
            else None
        )
        data = dict(
            verified_at=datetime.now(timezone.utc).isoformat(),
            trained_parent=record["fingerprint"],
            source_archive=str(archive),
            archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
            runtime_commit=(
                json.loads((pkg / "rl-release.json").read_bytes())["commit"]
                if (pkg / "rl-release.json").exists()
                else subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=pkg, text=True
                ).strip()
            ),
            source_rollouts_sha256=hashlib.sha256(
                (pkg / "genealogy_artifacts/posttrain_rollouts.py").read_bytes()
            ).hexdigest(),
            turn_controls=controls,
            sidecars_sha256=hashes,
            generation_eos=gen.eos_token_id,
            tokenizer_eos=tokenizer.eos_token_id,
            stops=stops,
            template_turn_close=turn,
            rendered_tail_ids=rendered[-8:],
            template_contains_generation_stop=bool(set(rendered) & set(stops)),
            observation_splice=rows,
        )
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: data[k]
                for k in (
                    "trained_parent",
                    "generation_eos",
                    "tokenizer_eos",
                    "stops",
                    "template_turn_close",
                    "rendered_tail_ids",
                    "observation_splice",
                )
            }
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
