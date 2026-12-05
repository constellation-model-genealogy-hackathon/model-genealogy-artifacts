# Richmond Gemma 31B tool turns

The H100 job uses the BF16 SFT parent, TP2 rollouts on two eight-rank hosts, and the original greedy parent and final evaluations. The selected stage option is `rollout_action_format: gemma_native_tool_turn_json`. The sampler retains the first native close in the sampled trajectory. The selected worker consumes one isolated call in either the released Gemma syntax or the trained parent's strict wrapped JSON syntax. Tool observations have a zero loss mask.

Run the following from the private campaign work directory. `bind.py` creates the dated profile from the prior sealed job, the source checkout, and the independently verified training-worker repair. The ordinary trainer authenticates each recipe, its worker manifests, and its release. The working directory contains the separate operator inputs and guest connection records.

```sh
../../.venv/bin/python qualification-native-turn/bind.py
PYTHONPATH=candidate-native-tool-turn-incident/profile/runtime ../../.venv/bin/python qualification-native-turn/dispatch_check.py
PYTHONPATH=control ../../.venv/bin/python qualification-native-turn/stage_transition.py
```

The staged-parent CPU evidence comes from `closed_loop.py`. Acceptance requires an offered, successfully executed model-generated action after real native feedback. `tokenizer_control.py` tests both accepted formats and thirteen malformed or ambiguous inputs on the actual parent tokenizer. `migrate.py` checks the immutable shard inventory and replaces only authenticated protocol, training-worker and recipe identities.

The one-time `cutover.py` command reads the qualified two-turn result, freezes the incumbent trainer at an incomplete rollout, checks both hosts for a newer optimizer step, and resumes all 16 logical ranks from the saved native tag. The resulting controller markers also bind both upcoming lower-dose jobs. The first outcome depends on its completed SFT parent's election. The other awaits the GPT owner's verified idle handoff. Each job keeps native and portable checkpoints at updates 8 and 16, and both 299-case evaluations.
