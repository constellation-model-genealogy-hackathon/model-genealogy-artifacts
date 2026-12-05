# Production RL release handoff

Gemma 31B on Richmond uses trainer commit `933642f6de8f30cdd8ad31df1260b058f3cdec46` and verified runtime manifest `6b9396be0271244354bbdf37004cc36f16b595eb0c6f51cce77f07d3a8ad55e0`. The production profile archive SHA-256 is `771d53fd56d4c32da28d12b0ded0e6b63486b2a3560f7415928ef60fd01e2489`. The 22:00 PST pair receives the 1B parent. The 00:00 PST pair receives the first verified 200M or 400M terminal parent. Both reservations end at 06:00 PST.

Each pair runs 16 full-weight BF16 GRPO updates on 16 H100s. Each update uses 32 prompts with eight samples per prompt. Training uses eight node-local TP2 rollout replicas, eight concurrent trajectories per replica, compiled policy loss, ZeRO-3 CPU shards and packed scoring. The H100 setting limits the decode wave to eight rows. Both evaluations use the original 299 ordered held-out cases, a greedy sampler and the original evaluation worker. The trainer evaluates the authenticated frozen SFT parent after the updates. The selected Gemma training worker includes the bed-reservation fix, the image-verifier fix and the discharge timestamp fix. Its pin is `cb48c80fab64008965378f168108eadf5b8a0f0e916eb4ece0da3936a84c181c`. Both launch controllers independently reported the selected archive and original evaluation worker before GPU allocation.

The controller runs in the organizer's `outputs/gemma31-richmond-rl-dec05` directory. The scheduler uses the existing filled reservations. `control/fleet.py` and `control/controller.py` check the assigned pool, instance identity and private address. The installed runtime, worker inputs and production YAML are checked by digest. The receiver recomputes the trained checkpoint fingerprint on each host before dispatch. The organizer retains the restricted reader key and native data separately.

The packaged launch commands are available on each guest in `/srv/gemma31-rl/control/train.sh`. The existing user services own dispatch and custody. To inspect their state on the organizer, run the following commands.

```bash
systemctl --user list-units 'genealogy31-*-dec05.service'
jq '{as_of,phase,committed_updates,through_adam_seconds_per_update,instances}' \
  outputs/gemma31-richmond-rl-dec05/{1b,small}/progress.json
```

At updates 8 and 16 the custody watcher verifies every native model, optimizer and RNG shard on its logical host. It hard-links the native files before rotation, verifies the private Hub bucket objects by reading them back, and checks the blinded weight payload against the native portable fingerprint. Each lane has separate receipts for the native checkpoint, its private archive, the portable export and public publication.

The GPT-OSS 20B worker transition applies to the authenticated 16-rank step-one allocator pointer. The recovery scripts and checks preserve the original native tag, all 48 rank files, training history, deferred parent evaluation and raw rewards. Its target pointer SHA-256 is `3d1173fe14d39d02a9a773a8acc4427ab19836722059f3b969eb6a2db60283bc`. The GPT owner controls deployment and resume. The GPT step-one transition uses training worker `71073952a5f6f454c71de679b798053252eeb22b50ce1257768adef1e3cb7186` and the evaluation worker pin is `44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773`.

## Qualification

The focused local suite passed 137 checks with 65 hardware-dependent skips. A 16-process CPU/Gloo comparison covered all 299 scripted held-out cases, 598 tool and terminal calls, and all closes. It matched the complete tokens, action masks, rewards, case order and seeds. A reduced BF16 Gemma control also matched exported weights, tied embeddings, logits and greedy outputs through chunked prefill. The step-one GPT worker transition passed apply, repeated apply, rollback and interrupted-write recovery using the genuine pointer and size-matched sparse fixtures.

The two production progress files are the source for physical H100 timing, memory and completion. The release checks here establish correctness of the tested paths.
