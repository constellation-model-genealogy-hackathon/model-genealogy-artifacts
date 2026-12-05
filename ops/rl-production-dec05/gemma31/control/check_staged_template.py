"""Check the selected rollout code against the actual trained parent on this guest."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from transformers import AutoTokenizer, GenerationConfig
import yaml

D = Path("/srv/gemma31-rl")
selection = json.loads((D / "control/selection.json").read_bytes())
job = D / "job"
sys.path.insert(0, str(job / "runtime"))
from genealogy_artifacts.posttrain_rollouts import chat_ids, eos_ids, observation_tokens

parent = job / "parents" / selection["endpoint"]
tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
config = GenerationConfig.from_pretrained(parent, local_files_only=True)
stops = eos_ids(SimpleNamespace(generation_config=config), tokenizer)
delimiter = tokenizer.convert_tokens_to_ids("<turn|>")
if tokenizer.convert_ids_to_tokens(delimiter) != "<turn|>":
    raise ValueError("Missing verified Gemma template delimiter")
prompt = [{"role": "user", "content": "."}, {"role": "assistant", "content": "."}]
complete = chat_ids(tokenizer, prompt)
suffix_pos = len(complete) - complete[::-1].index(delimiter)
full = chat_ids(
    tokenizer,
    [*prompt, {"role": "user", "content": "Tool observation:\nNative result."}],
    generate=True,
)
if full[:suffix_pos] != complete[:suffix_pos]:
    raise ValueError("Tool observation modified the assistant prefix")
for prev in sorted(
    {delimiter, *stops, tokenizer.encode("x", add_special_tokens=False)[-1]}
):
    got = observation_tokens(tokenizer, "Native result.", 1024, stops, prev)
    if got != ([] if prev == delimiter else [delimiter]) + full[suffix_pos:]:
        raise ValueError(
            "Trained-parent observation continuation does not match its chat template"
        )
verification = dict(
    parent=selection["fingerprint"],
    stops=stops,
    delimiter=delimiter,
    release=json.loads((job / "release.json").read_bytes())["release"],
    tokenizer_sha256=hashlib.sha256(
        (parent / "tokenizer.json").read_bytes()
    ).hexdigest(),
    template_sha256=hashlib.sha256(
        (parent / "chat_template.jinja").read_bytes()
    ).hexdigest(),
)
spec = yaml.safe_load((job / "recipes" / (selection["endpoint"] + ".yaml")).read_bytes())["stages"][0]
if spec.get("rollout_action_format") == "gemma_native_tool_turn_json":
    from genealogy_artifacts.posttrain_weights import read_config
    policy = SimpleNamespace(config=read_config(parent), generation_config=config)
    tool_stops = eos_ids(policy, tokenizer, spec["rollout_action_format"])
    if stops != [1] or tool_stops != [1, 49]:
        raise ValueError("Selected Gemma native tool turn has unexpected stopping tokens")
    verification["native_tool_turn_stops"] = tool_stops
(D / "logs/template.verified.json").write_text(json.dumps(verification) + "\n")
