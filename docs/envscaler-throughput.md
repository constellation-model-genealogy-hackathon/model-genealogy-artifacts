# EnvScaler RL qualification

For new production continuations, stage one immutable optimized release and bind the owner's recipe before submission. [Fresh RL launch commands](envscaler-launch.md)

For Gemma 31B scoring on eight-GPU H100 hosts, the cluster guide includes the hierarchical reducer, the fabric probe and paired trainer commands. [H100 GRPO scoring](gemma-h100-grpo.md)

The production unit is one 256-episode GRPO update. The approved recipe draws 32 prompts and samples eight episodes per prompt, allows 24 native tool turns, limits each response to 1,024 tokens, and uses a 16,384-token context. One active endpoint receives 16 updates, or 4,096 episodes. The midpoint and final exports are at updates 8 and 16. Figures below labeled for 64 updates describe earlier qualification projections. The rollout length and the amount of policy scoring depend on the sampled trajectories and rewards.

Per-update counts and memory are available in the measurement file. [Machine-readable results](envscaler-throughput.json)

Each student must complete three consecutive live updates with at least 20% time headroom against its size-weighted production budget. Each update must complete 256 native resets and closes, execute tool steps, include a group with reward variance and produce a finite positive gradient norm. The fixture checks the task and worker fingerprints.

## Model-specific RL targets

The cost benchmark allocates $4,000 to the December 4 plan of 17 RL continuations across six students. Its 20% margin leaves $3,200 for optimizer updates, with 64 updates per continuation. The reference rates are $22.13/hour for four H200s and $40.87/hour for eight. Initialization, checkpoint writes, transfers and held-out evaluation require separate allowances. Historical 16-continuation receipts used the ceilings in the final column. The production owner restored the Apertus 1B endpoint and began its RL continuation on December 4.

| Student | Runs | H200s | Budget s/update | 20%-under s/update | Hours / 64 at ceiling | Cost / 64 at ceiling | All runs at ceiling | Prior 16-run ceiling s/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apertus 1.5 8B | 3 | 4 | 199.14 | 159.31 | 2.83 h | $62.68 | $188.03 | 218.62 |
| Gemma 4 12B IT | 8 | 4 | 298.70 | 238.96 | 4.25 h | $94.02 | $752.12 | 327.93 |
| Gemma 4 31B IT | 3 | 4 | 771.65 | 617.32 | 10.97 h | $242.87 | $728.62 | 847.15 |
| GPT-OSS 20B | 1 | 4 | 497.84 | 398.27 | 7.08 h | $156.69 | $156.69 | 546.55 |
| Llama 3.1 70B | 1 | 8 | 871.22 | 696.98 | 12.39 h | $506.41 | $506.41 | 956.45 |
| GPT-OSS 120B | 1 | 8 | 1,493.52 | 1,194.82 | 21.24 h | $868.13 | $868.13 | — |

Gemma 4 31B is the first native RL qualification, followed by Gemma 4 12B, GPT-OSS (120B first), then Llama 70B. The spending allocation scales with nominal model size and GPU count. Sparse-model MFU uses the active parameter count. For the pinned 120B release, the text backbone has 116,829,156,672 parameters. Its four-of-128 routing gives 5,711,982,912 active parameters under the convention that counts all shared weights. Its 1,194.82-second ceiling assumes the eight-H200 planning rate. At a different node price, the equivalent per-update dollar ceiling is $13.56. A timing result must specify its GPU count, node price, action tokens and scored tokens. [Pinned release configuration](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json)

The 20B student routes four of 32 experts, with 4.187B active out of 20.915B text parameters. For a same-work speed comparison, use identical prompts, responses and scoring layouts. Native episode lengths vary by student. Reproduce the prior budget allocation for existing receipts with `verify --exclude-120b`.

## Same-work BF16 decoder comparison

One H200 replayed a 1,024-token prefix followed by the same 128 forced tokens per row using a 4,096-token KV capacity. The rates use the median of three timed repetitions. They measure decoding alone. Both Gemma 12B variants used BF16 split-K on the 512-wide global layers.

| Rows/GPU | Apertus 8B tokens/s | Gemma 12B grouped sliding tokens/s | 12B time relative to 8B | Gemma 12B split sliding tokens/s | Split final logits relative L2 | Matching final argmax rows | 12B grouped peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 90.1 | 57.8 | 1.56× | 65.6 | 3.92% | 1/1 | 22.9 |
| 8 | 670.3 | 416.6 | 1.61× | 462.4 | 4.07% | 7/8 | 25.6 |
| 16 | 1,277.6 | 757.0 | 1.69× | 829.1 | 4.43% | 12/16 | 28.6 |
| 32 | 2,067.9 | 1,299.7 | 1.59× | 1,472.3 | 4.77% | 31/32 | 34.7 |

The selection requires relative L2 at most 2.5% and at least 90% matching final argmax rows at every width. Within those bounds, split must improve widths 16 and 32 by at least 3% and regress widths 1 and 8 by at most 3%. Gemma 12B uses grouped sliding attention for the normal trainer.

## Gemma 12B prefill and KV measurements

One H200 NVL ran the pinned BF16 release with one fresh 1,536-token prompt and a 64-token suffix on every cached 3,072-token prompt. The table reports medians of two timed repetitions after warmup.

| Rows | Single / grouped prefill | Allocated GiB, single / grouped | Padded tokens, single / grouped | Relative logit L2 | Matching top tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.899 / 0.345 s | 44.9 / 34.4 | 24,576 / 2,496 | 1.92% | 16/16 |
| 32 | 3.725 / 0.487 s | 67.0 / 46.0 | 49,152 / 3,520 | 2.25% | 32/32 |

At 32 rows, gathering terminal hidden states reduced the output-head positions from 1,024 to 32. The full cached suffix took 0.566 s versus 0.570 s, with identical logits. Copying KV into contiguous portions of the ring reduced the all-layer fill from 24.14 to 7.85 ms at width 16 and from 29.03 to 15.14 ms at width 32. Every live KV value matched bitwise. In a separate forced-repetition control, three 225-token responses improved from 143.7 to 199.4 tokens/s when all three rows could use target-verified drafts.

The free Engaging B200 completed the attention microbenchmark at widths 1, 8 and 32. At width 32 in the 256-dimensional sliding geometry with 16 query heads, 8 KV heads and 1,024 keys, BF16 split attention took 0.076 ms and FP8 KV took 0.117 ms. The measured relative L2 errors were 0.10% and 3.14%, respectively. The qualification uses BF16. The measurement file contains the mode, geometry, median and numerical difference for every comparison.

## Four-H200 Apertus measurements

The runs below started from the released BF16 Apertus 1.5 8B text weights. The first update uses the same prompt schedule and sampling configuration in each measurement. Numerically different attention kernels can change the sampled actions, episode durations and number of groups contributing gradients. The qualification rental costs $21.80395 per node-hour including disk.

| BF16 implementation | Full update | Rollout incl. tools | Generated tokens/s | Episodes/h | Peak GiB/GPU | 64-update time at this rate | 64-update compute and disk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial decoder graph | 11m28s | 10m37s | 242 | 1,340 | 83.1 | 12.23 h | $267 |
| Grouped attention, prefix reuse, active-row compaction | 2m36s | 2m08s | 1,147 | 5,907 | 82.4 | 2.77 h | $60 |
| Same decoder with sampling graph | 2m45s | 2m17s | 1,075 | 5,599 | 82.4 | 2.93 h | $64 |
| Split-K BF16 attention on 128-wide heads, sampling graph | 3m36s | 2m58s | 883 | 4,272 | 82.7 | 3.84 h | $84 |
| Grouped BF16 decoder, foreground portable gather | 2m41s before staging | 2m14s | 1,099 | 5,709 | 82.4 | 2.87 h | $63 |
| Grouped BF16 decoder, asynchronous CPU portable gather | 2m38s before staging | 2m10s | 1,132 | 5,816 | 82.4 | 2.82 h | $61 |

The fastest row generated 147,349 action tokens, completed 256 native episodes and updated the policy with gradient norm 0.09079. Its 64-step projection uses one observation. Initial setup, checkpointing, export, transfer and held-out evaluation are additional. The sampling-graph and 128-wide split-K experiments each stopped at update 2 on a native exception in the pinned `reserve_bed` tool. Its environment source shadows the `datetime` module with the class and then calls `datetime.datetime.utcnow()`. That environment supplies 50 of the 1,700 RL tasks. The trainer preserves the native error and fails the update.

The instrumented split-K run computed 302,810 new prefill tokens, generated 156,803 action tokens, and scored 345,195 transcript tokens with nonzero group advantages. A parameter-FLOP estimate gives **3.0% end-to-end MFU** and **13.5% during policy forward/backward**. It uses 2 × 8.609B parameters per new inference token, 6 × 8.609B per policy-scoring token, and 989 dense BF16 TFLOP/s per H200. Attention FLOPs, padding, recomputation and CPU tool execution are outside the useful-FLOP numerator. The instrumented grouped-decoder run reached 2.5% end-to-end and 10.8% during policy forward/backward with four mixed groups. The 2m36s run predates the prefill counters.

## Native bed-reservation repair

The original worker failed on a valid reservation in each of the hospital environment’s 50 training tasks. The qualification variant replaces the single executable timestamp expression in `HospitalBedReservationSystem.reserve_bed` with `datetime.utcnow().isoformat()`. Its RL worker fingerprint is `b7f54f54c85b10fb94fb89747874a5da84909705f97970481e9b1a34b22bc2f5`. The original recipe carries the released worker pin.

All 50 initial states admitted a valid reservation. The native worker persisted the expected patient, bed, staff, UTC timestamp and active audit record in every case. Duplicate attempts left the audit history intact. Missing bed, patient and staff identifiers produced the same native errors as the release. The terminal verifier returned a positive reward on 31 of the 50 single-reservation probes. On the original initial state, reset outputs and terminal rewards matched across both workers on all 50 affected tasks and on one task in each of the 33 other environments. All 1,700 task records, including their verifiers, retained their original bytes.

To reproduce the paired native check, start the released worker as described below on port 19878. Prepare the qualification bundle, start the same worker binary and image on port 19879 with the new bundle, then check both live workers. The bundle paths below are on the worker host.

```bash
export PYTHONPATH="$PWD"
released=outputs/envscaler-webshop-v1/envscaler-qualified/rl-bundle
qual=outputs/reservation-qualification
python scripts/qualify_envscaler_reservation.py prepare "$released" "$qual"
python "$worker_dir/envscaler_worker.py" --bundle "$qual/rl-bundle" \
  --upstream "$bundle/envscaler-upstream/interact_with_env" \
  --image sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6 \
  --port 19879 &
python scripts/qualify_envscaler_reservation.py check "$released" \
  --original http://127.0.0.1:19878 --fixed http://127.0.0.1:19879
```

For the repaired-worker GPU gate, tunnel the trainer’s port 18869 to this worker’s port 19879 and pass `--template "$qual/qualification.yaml"` to both `fixture` and `verify`. The qualification template changes only the RL worker fingerprint in the source recipe.

## Private image-verifier qualification

The original native checker raised a missing-key exception after a legal upload created an image that the initial state did not contain. A separately pinned private copy treats a newly created eligible image as initially unrestricted. The original checklist still decides whether the final metadata satisfies the criterion. The task manifest and environment implementation have the same digests as the reservation qualification.

All 50 tasks in the affected environment and one task from each of the other 33 environments matched their original reset responses and unchanged-state terminal rewards. On the affected task, a new image without the note earned 0.0000 and one with the note earned 0.0909. When uploaded with the restricted flag, the corresponding rewards were 0.0909 and 0.1818. Each pair differs by one of the 11 native checks. Separate runs of the pinned predicate confirmed the expected behavior for existing restricted and unrestricted images.

```bash
PYTHONPATH=. python scripts/qualify_envscaler_image.py "$qual/rl-bundle" \
  --prepare "$image_qual" --template "$qual/qualification.yaml"
# Run a second pinned worker with --bundle "$image_qual/rl-bundle".
PYTHONPATH=. python scripts/qualify_envscaler_image.py "$qual/rl-bundle" \
  --worker http://127.0.0.1:18869 --repaired-worker http://127.0.0.1:18870
```

## Consecutive native updates on the repaired worker

The four-H200 node costs $22.13037/hour including its qualification disk. The table gives full-policy update times from released weights and the number of observations available. The continuation estimates multiply mean update time by 64 and exclude startup, exports, transfer and held-out evaluation. Token rates divide totals by the corresponding measured wall time.

| Student and rollout | Observed full updates (s) | 20%-under ceiling (s) | Action tokens/s, rollout / full update | MFU, full update / scoring | Peak GiB/GPU | Estimated hours / 64 updates | Estimated cost / 64 updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apertus 8B, 32 episodes/GPU per wave | 169.8, 213.2, 318.3 | 218.6 | 808 / 688 | 3.35% / 18.69% | 82.9 | 4.16 h | $91.97 |
| Gemma 12B, native action parsing | 465.0 (one update) | 327.9 | 728 / 579 | 3.55% / 12.51% | 72.5 | 8.27 h | $182.96 |
| Gemma 12B, sliced actions and verified 32-token drafts, four H200 NVLs | 355.9 (one update) | 327.9 | 957 / 742 | 5.32% / 16.45% | 120.5 | 6.33 h | $121.83 |
| Gemma 12B, native tool replies and two samples per prompt per GPU, four H200 NVLs | 319.1 (first update) | 327.9 | 926 / 814 | 4.81% / 17.91% | 117.2 | 5.67 h | $109.23 |
| Gemma 12B, private image verifier and bounded response slices, four H200 NVLs | 238.46 (first update) | 238.96 (17-run plan) | 1,348 / 1,103 | 6.45% / 15.93% | 92.69 | 4.24 h | $91.35 |
| Gemma 31B, four B200s, 32 sessions and 16 decoding rows per GPU | 2,191.75 (first update) | 417.68 (17-run plan) | 234 / 215 | 1.66% / 13.54% | 165.50 | 38.96 h | $1,274.46 |
| Gemma 31B, four B200s, one TP4 policy with 64 sessions | 1,896.60 (first update) | 417.68 | 271 / 230 | 3.46% / 9.19% | 135.26 | 33.72 h | $1,102.84 |

The 12B private image-verifier trial completed 256 episodes, generated 263,023 action tokens, scored 288,572 tokens and produced a gradient norm of 3.7224. Update two emitted 536,738 tokens across its four ranks before rank zero exhausted its 139.79 GiB GPU during rollout. The allocator requested 360 MiB with 216 MiB free. This trial has one qualifying update. The 31B trial starts directly from its pinned released student and accounts for its own node price. On the four-B200 rental at $32.7083/hour, the 31B 20%-under cost ceiling is 417.68 seconds per update. The four-H200 reference ceiling remains 617.32 seconds.

On the B200 stack, the 31B packed global FA4 probe exhausted its 512 TMEM columns. Native Triton backward exceeded the elementwise reference tolerance on one of 3,260,416 query-gradient elements. Its absolute error was 0.01660. The fallback retains the Triton forward and computes the backward in tiles within each packed example. All four trainer ranks passed startup with the original seed and tolerances. A separate 1,029-token and 17-token two-document test compared output and all three gradients with independent FP32 attention and exercised accumulation across tiles.


Apertus generated 482,325 action tokens and completed 768 native resets and closes. The worker returned from eight calls to `reserve_bed`, with six on update 2 and two on update 3. The dedicated paired reservation probe verifies the resulting tool state. Gradient norms were 0.0916, 0.3641 and 0.1944. Update 3 completed after fixing the DeepSpeed timer capture error and exceeded the economic ceiling by 99.7 seconds. The last generation wave finished 168.6 seconds later on the slowest rank than on the fastest. In that rank's long-context waves, batches of nine or ten trajectories took 11.6–12.0 seconds for 55–150 decode steps. Smaller waves of seven below the previous fixed prefix-offload threshold took 1.0–2.6 seconds for 43–150 steps.

With 64 episodes per GPU, four pinned workers accepted the initial native sessions and all four GPUs generated the first wave. The next wave exhausted H200 memory before the first optimizer update. Rank 0 had 135.0 GiB allocated by Torch, with 2.41 GiB free for a 2.54 GiB allocation. The 32-episode-per-GPU qualification preserves the same global 256-episode update and context limits.

A second 32-row trial spread four samples from each prompt to each of two replicas and kept prefixes on GPU when memory permitted. Its first update took **355.0 s** with 162,883 generated tokens, 517 rollout tokens/s, 459 end-to-end tokens/s, 82.0 GiB peak, 2.16% end-to-end MFU and 14.80% scoring MFU. The slowest replica finished generation 200.7 s after the fastest, with one trajectory repeatedly generating about 685 tokens. The trainer dispatched 622 tool responses before the wave finished. It completed the optimizer update with nine mixed groups and gradient norm 0.2325. Qualification stopped at that receipt.

## Readiness in the requested order

### December 4 production deadline

RL must start by **6 pm PST Friday, December 4** and finish by **2 am PST Saturday, December 5**. SFT has a separate noon start and midnight finish. Large-model RL requires multiple physical hosts. Apertus may use its existing single-node queues.

| Gemma 31B at 436,900 actions/update | Seconds/update | End-to-end actions/s | Time for 64 | Time left in 8 h |
| --- | ---: | ---: | ---: | ---: |
| Verified four-B200 full update | 1,896.60 | 230.36 | 33 h 43 min | Exceeds by 25 h 43 min |
| Eight-hour deadline before overhead | 450.00 | 970.89 | 8 h | 0 |
| Existing four-B200 target, including 20% cost margin | 417.68 | 1,046.02 | 7 h 26 min | 34 min |
| Fivefold speedup from the measured update | 379.32 | 1,151.80 | 6 h 45 min | 1 h 15 min |

The existing target is the acceptance target. Fivefold speedup is a stretch goal. The $32.7083/hour baseline rental gives a cost ceiling of $3.795 per update after the 20% margin, or $242.88 for 64 before overhead. Report actual fleet cost and wall time together. At $32.078/hour, 417.68 seconds costs $3.72/update. At this speed, two 64-update endpoints sharing the same GPUs sequentially would miss the common eight-hour window.

The 31B update measured 1,614.80 s rollout, 269.90 s scoring and 11.60 s AdamW, with 3,417 native tool calls and 20 mixed-reward prompt groups. End-to-end parameter MFU was 3.46%, and scoring parameter MFU was 9.19%. There is no physical multi-node RL update or measured multi-node RL MFU yet. A single verified 12B update took 238.46 s on four H200s. Update two exhausted rollout memory. The one-update extrapolation for a 64-update 12B branch is 4 h 14 min.

At 11:08 am PST, the RL lane has zero assigned GPUs and $0/hour recurring. The France 2×8 H200 SXM pair has measured inter-host GDRDMA and separate 400 GiB disks. Its current approval covers SFT qualification and conditional 31B 200M SFT. Any RL handoff needs a separate allocation. RL qualification spending last reconciled to $135.75 of $200, including delayed metering. This implementation incurred no new rental.

| 31B SFT parent, starting noon on 16 H200 SXMs | SFT at 40% MFU | SFT at 50% MFU | Minimum MFU to hand off by 6 pm, before export |
| --- | ---: | ---: | ---: |
| 200M | 6 h 43 min | 5 h 22 min | 44.78% |
| 400M | 13 h 26 min | 10 h 45 min | 89.54% |
| 1B | 33 h 49 min | 27 h 03 min | Exceeds peak |

These SFT projections exclude initialization, checkpoint writes, export verification and handoff. All three 31B doses are fully bound after the updated teacher handoff. Even the 200M parent needs a confirmed production rate and RL allocation. An actual 6 pm Apertus RL start on four H200s projects a 10:09 pm finish from three measured full updates at 687.76 end-to-end action tokens/s. The Engaging owner reported both Apertus SFT parents queued and the dependent RL slots unassigned.

### Model qualification

| Student | Real optimizer evidence | Three-update throughput gate |
| --- | --- | --- |
| Gemma 4 31B IT | Trained-SFT-export smoke passed at 16 episodes and 63 generated tokens/s. The released student completed a full 256-episode GRPO update with 3,565 native tool calls, 18 mixed-reward groups and gradient norm 14.7613. | The four-B200 baseline took 2,191.75 s. The four-way tensor-parallel trial took 1,896.60 s and needs a 4.54× speedup at its measured workload and price to meet the 417.68 s ceiling. |
| Gemma 4 12B IT | Trained-SFT-export smoke passed at 16 episodes and 42 generated tokens/s. A full 256-episode update ran in 238.46 s. | One update passed the 238.96 s H200 reference ceiling. The second update exhausted GPU memory during rollout. |
| GPT-OSS 120B | Local expert-partition checks cover live routing and the Harmony sampler. | First GPT-OSS qualification after Gemma. A released-size GRPO update is outstanding. |
| GPT-OSS 20B | Existing Harmony and ZeRO-3 regression coverage | Follows GPT-OSS 120B. |
| Llama 3.1 70B Instruct | Pinned weight access checked | Waiting for GPT-OSS 20B. A full 70B BF16 rollout replica plus training state requires a different memory layout on H200. |
| Apertus 1.5 8B | Three successive 256-episode updates with the repaired worker and distributed AdamW | Two of three passed the historical 218.62 s ceiling. All three exceeded the current 159.31 s H200 reference ceiling. |

The first full Gemma 12B batch on the released IT weights generated 192,613 tokens in 355.7 s (541.6 rollout tokens/s) and used 65.6 GiB/GPU. The native worker recorded 256 resets and closes and zero submitted actions. All episodes truncated, all 32 prompt groups had uniform zero reward and the trainer correctly skipped the optimizer. Three replicas finished their local rollouts in 89.8–131.9 s. The fourth took 354.8 s, with one response repeatedly reaching the 1,024-token limit. This batch supplies an inference measurement. A full-update MFU, cost per successful continuation and three-update qualification require actual optimizer updates.

On the same eight native initial prompts, the released Gemma 12B policy emitted tool-call start and end markers eight times through upstream Transformers and eight times through graph replay. Neither decoder emitted a JSON action object. The pinned tokenizer parsed five complete isolated single calls per decoder and the worker returned ten native replies. A separate qualification enables `--action-format gemma_native_or_json` on both the fixture and verifier. It accepts a complete single function call from the pinned response template and sends the function name and argument object through the same native worker endpoint. Multiple calls, truncated envelopes and surrounding prose receive the existing invalid-action feedback. The trial preserves the task manifest, native reward logic, temperature, turn limits and token budgets.

The startup probe selected FlexAttention FA4 for 256-wide sliding policy scoring and FlexAttention Triton for 512-wide global scoring. The pinned FA4 kernel rejected width 512 on SM90. A response handed to the local action parser counts as an early dispatch. The worker's HTTP step counter measures executed submissions.

A full 12B update using the native call parser completed all 256 resets and closes, submitted 1,780 native actions and reached 40 terminal outcomes, including 39 positive rewards. Twelve of the 32 groups supplied reward variance. The distributed update had gradient norm 5.76265. It generated 269,428 action tokens and scored 595,481 transcript tokens. Rollout took 370.21 s, scoring took 85.97 s and the optimizer took 5.52 s. The final generation wave finished at 153.93 s on the quickest rank and 367.90 s on the slowest. At the observed token workload, the 327.93 s budget requires 822 end-to-end generated tokens/s and 5.04% end-to-end parameter MFU. Holding scoring, optimizer and other overhead fixed gives a rollout target of 1,156 generated tokens/s. This update reached 579 and exceeded the ceiling by 137.12 s. Its 64-update projection uses one measurement. The 256-wide sliding scoring layers used FA4, and the 512-wide global scoring layers used FlexAttention Triton.

On four H200 NVLs in Louisiana, the sliced scheduler, two retained prefix batches and 32-token batched verification completed a full update in **355.87 s**, a 23.5% reduction from the earlier 465.05 s observation. Both used the same released Gemma 12B weights and native call parser. The NVL update generated 263,937 tokens, completed 1,777 native calls and closed all 256 episodes. The verifier recorded 45 terminal replies, 43 positive rewards, 12 mixed groups and a gradient norm of 4.8611. Rollout took 275.69 s, scoring 76.23 s for 586,617 transcript tokens, and AdamW 3.59 s. The four replicas spent 201.2, 142.2, 275.3 and 146.5 s in rollout. The verifier stopped after the first timing miss. The remaining gap is 27.94 s, or a further 7.9% reduction. At this workload the target is 805 end-to-end generated tokens/s. Holding the other phases fixed gives a rollout target of 1,065 tokens/s.

The NVL run cost $19.25694 per node-hour including disk. Its estimated cost across eight 64-update 12B continuations is $974.64 at this observed rate, excluding initialization, checkpointing, transfer and evaluation. Its MFU denominator uses 835.5 dense BF16 TFLOP/s per GPU. NVIDIA specifies 1,671 TFLOP/s with sparsity. Packed scoring selected FA4 for sliding head dimension 256 and FlexAttention Triton for global head dimension 512. [NVIDIA H200 specifications](https://www.nvidia.com/en-eu/data-center/h200/)

A second H200 trial used native Gemma tool replies, opened 64 sessions per rank and decoded up to 32 at a time. The last four-rank trace at 10:19:55 UTC recorded 136,943 generated tokens, 945 worker calls and three terminal replies. The rental reached its authorized runtime limit during rollout. This trial has zero completed optimizer updates. Interleaving the 32-row waves also displaced the preceding turn’s prefix cache. On rank 0 the third wave took 6.0 s for 51 decode steps. The preceding trial’s second wave, with prefix reuse, took 3.5 s for 78 steps. The two trials sampled different continuations.

The optional `--response-quantum 256` gives ready episodes decode slots while another action is still generating. A tool sees the assembled response exactly once, at EOS, its original token limit or its remaining context limit. Regression checks covered partial responses, intervening observations, trajectory ordering, masks and both attention geometries after a cache wrap. When a tool reply is outstanding, the sliced scheduler can start a different episode’s next decode batch. A regression test held a native reply through the next decode and checked that both success and a decoder exception drained the outstanding call before session closure. Twelve pipeline and response-slicing checks passed. A released-size timing result is required to select this scheduler. In the native 12B update, 28 long responses used prompt lookup for 24,248 tokens. Those verifications occupied 157.2 s on the slowest rank. The optional `--lookup-backend batched --lookup-tokens 32` verifies proposed tokens together against the current BF16 policy. Local regression checks cover accepted drafts, rejected drafts, EOS, the response cap and cache rollback for both Gemma sizes.

The distributed 120B rollout is under qualification. The earlier Gemma smokes have different turn and token caps from this gate. The project has a separate report on Gemma SFT and trained-export RL. [Gemma qualification](fa4-sft.md)

## Execution and checkpointing

The optimized ZeRO-3 path gathers the current BF16 policy once per rollout update. Each GPU generates independent native EnvScaler episodes with preserved group membership and environment seeds. Completed trajectories return to their original order for global group normalization. The trainer distributes packed teacher-forced policy scoring across ranks and normalizes the gradient over the global token denominator. Zero-advantage groups contribute no policy gradient.

The decoder reuses prompt-prefix KV across tool turns and graphs single-token policy forwards. An optional `--lookup-tokens 8` uses the live policy to verify candidate continuations when one trajectory remains and its most recent 64 tokens exactly match earlier context. It restores that row’s unpadded full and sliding caches. Four CUDA checks cover both cache geometries, ring wrap and the sampled response cap. It compacts finished rows while retaining the original sampling row order. For a later wave with fewer rows and the same KV capacity, the decoder reuses a smaller graph backed by the existing KV storage when device headroom permits. In four alternating four-row and two-row reduced Gemma waves, two captures served all four waves. Both Gemma variants matched a fresh graph’s greedy tokens. With simulated memory pressure the sampler released the larger graph and captured the requested width. Native Transformers logits processors and stopping criteria run at every sampling step. Gemma uses a ring for sliding KV and a separate cache for full attention. Measured H200 microkernels at batch eight used 51, 32, 70 and 203 microseconds for BF16 split-K at the Apertus, Gemma sliding, Gemma 12B full and Gemma 31B full geometries. Corresponding scaled FP8 KV times were 60, 40, 84 and 275 microseconds. End-to-end comparisons determine the production choice.

Long multi-turn prefixes stay on GPU while available device memory covers the transient cache copies. With multiple active batches, `--prefix-batches 2` can reuse a previous wave or combine parents from differently padded waves. Each row matches its longest exact token prefix. A wave containing a fresh episode can reuse other rows’ KV when that shortens the padded prefill. The new episode starts with no visible prefix. Twenty-four related checks covered mixed cached and fresh rows, cache reuse, eviction, sliding and full attention, graph replay and memory pressure across all five text model families. The trainer records the bytes it parks on CPU under memory pressure. `--group-shard 4` lets two replicas share each eight-sample prompt group. Global episode indices determine environment seeds and restore original trajectory order before computing group advantages.

A gathered inference forward temporarily suspends the ZeRO parameter coordinator and DeepSpeed's training throughput timer. The timer begins synchronizing CUDA after the second optimizer step. Restoring the original engine and parameter hooks before scoring allows each subsequent rollout to capture a graph and each policy update to use the normal ZeRO partition lifecycle.

With `--decode cuda_graph_pipelined`, EOS-complete responses can start their native turn while another row in the same batch is still decoding. The trainer drains outstanding requests before advancing a trajectory or closing a session. Each executor thread reuses its HTTP connection across episodes. A native EnvScaler session stays bound to its original sandbox through its session ID. On the Japan H200 node, a persistent qualification worker connection took a median 174 ms for an identity query. Opening a new connection took 328–564 ms in the same probe.

An optional `--session-batch 64 --rollout-batch 32` opens 64 native sessions per replica while decoding at most 32 rows at once. Each turn regroups surviving trajectories. The trainer retains each episode’s own session, turn count, token limit, seed and global result index.

The pinned sandbox admits 128 simultaneous sessions. An optional `--worker-replica URL` supplies another loopback endpoint for the same worker. Every endpoint must present the recipe's full worker fingerprint before rollout. The trainer assigns the endpoints to ranks in round-robin order. A qualification using four such sandboxes can try 64 concurrent episodes per GPU with the original 32 prompts and eight samples per prompt.

Gemma's fixed-work benchmark replays exactly the same BF16 policy, prefix and forced tokens with grouped and split-K sliding attention. Both modes use BF16 split-K for global attention. The report gives steady-state tokens/s, memory and differences in the final logits. Its timing excludes prompt prefill, tools, scoring and optimization. The native three-update measurement covers those phases.

The trainer probes the configured packed scoring attention before issuing native tool requests and records the selected backend for each Gemma layer type. This startup work and model loading precede the per-update timer.

The optional fixture flag `--cpu-parameter-shards` stores the ZeRO BF16 parameter partitions in pinned host memory between gathers. A live gathered policy still runs in BF16 on each GPU. The 31B four-rank layout moves 14.30 GiB per GPU to the host. The preflight accounts for both placements. On a one-GPU miniature GRPO run, native recovery and the portable midpoint and final weights matched the GPU-shard reference bitwise after interruption and resume. The per-rank AdamW state and RNG matched as well.

The fixed-work decoder accepts `--compare-pointwise` for Gemma. Both variants replay the same forced tokens with grouped sliding attention. The fused variant uses the released model's BF16 RMSNorm and tanh GeGLU semantics through Liger kernels. The training fixture enables it with `--fused-pointwise`. The trainer restores the native module forwards before policy scoring.

During a mid-RL checkpoint the trainer snapshots rank-local ZeRO tensors, optimizer moments, RNG and report state. A CPU writer per rank serializes and hashes the snapshot. The optimized portable writer stages each rank’s own BF16 partition and gathers it on CPU while rollout proceeds. A dedicated Gloo group publishes the recovery pointer after all ranks succeed. Portable milestone tensors also receive private CPU copies. The writer commits the portable directory by rename and records its fingerprint. The next rollout and optimizer update may proceed while these writes run. The next checkpoint waits for outstanding writes, keeping at most one checkpoint generation in flight. Preflight reserves host memory for the resumable and portable snapshots. Initial and final saves complete before their dependent work starts.

### Measured checkpoint overlap

The four-H200 test moved the production midpoint to update 1 of a bounded fixture. Both implementations saved a complete released-size Apertus optimizer and model. The next batch ran native EnvScaler actions during publication. The adjacent publication times are measured from each artifact’s own staging start and overlap.

| Portable snapshot implementation | Recovery staging on trainer | Portable staging on trainer | Combined trainer pause | Recovery durable | Portable durable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gather full parameters on the trainer | 4.45 s | 13.76 s | 18.21 s | 41.18 s | 61.82 s |
| Stage rank-local BF16 partitions, gather on writer | 4.53 s | 5.21 s | **9.74 s** | 42.32 s | 79.02 s |

Moving the portable gather to the CPU writer cut its foreground pause by 62%. It extended time to portable publication by 17.20 s. The prior resume pointer stays valid until the new recovery state is durable. A test that deliberately held the write through the following optimizer update then interrupted and resumed the trainer matched synchronous midpoint weights, final weights, AdamW state and per-rank Python, NumPy, Torch and CUDA RNG state exactly. Separate H200 checks compared packed and separate-example GRPO loss and output-head gradients. Both released-size runs rehashed all 12 ZeRO recovery files (103.31 GB), reconstructed the model from four FP32 master partitions, and matched every one of the portable export’s 451 tensors (8,609,083,520 elements, 17.26 GB on disk). The full suite passed 335 tests with 26 skips. Explicit one-GPU and two-H200 restart checks also passed.

## Qualification spend

Vast instance `64027241` was released on December 4, 2026. At 08:27 UTC the provider had posted **$25.95 of the $64.00 authorization**, leaving $38.05. The itemization is $24.606 for compute, $0.908 for disk, and $0.434 for transfer. Engaging job `31579979` was eligible for both the standard and preemptible GPU partitions. It was withdrawn while pending after the equivalent H200 check passed and used zero allocation time. The private qualification kept the scalar reports and disposed of the model and optimizer weights. The earlier Gemma SFT qualification used a separate $40.54, for $66.49 across the two authorizations.

The local suite covering grouped decode, Gemma replay, native dialogue, native session batching, GPT-OSS attention sinks and routed BF16 projections passed 375 checks with 26 skips, including sliced native responses and cross-batch prefix reuse.

Vast confirmed removal of the second four-H200 rental at 10:20 UTC. Posted charges across both RL rentals totaled **$61.01 of the $200 budget** at that check. The second rental accounted for $35.062, including $33.523 in compute, $1.085 in disk and $0.454 in transfer. The earlier SFT qualification used a separate $40.544. Engaging allocations have zero rental cost.

At 11:01 UTC, Vast had posted $70.724 for the three released RL nodes ($25.948, $35.062 and $9.714). A separate one-H200 fixed-work qualification was admitted at $3.4903/hour, with a maximum of 25 minutes and $0.35 of metered transfer. Its maximum additional spend is $1.805. The overall RL qualification authorization is $200.

The one-H200 comparison completed and the node was released after 9 minutes. At 15:54 UTC, the four closed RL rentals totaled $71.262 posted. The conservative estimate from runtime and transfer was $71.318. The follow-up four-H200 NVL trial was admitted at $21.5486/hour with $47.0619/hour combined. Its 90-minute runtime and $4.25 transfer limit bound its additional cost to $36.573.

## Reproduction

Use the repository lockfile and point the worker at the approved `rl-bundle`, upstream simulator and container image. For the original pin the worker source is Git blob `89e84f509c6fa72c029f12120671e4e1e7144b7a`, present in commit `850baf80cc42bed4ab7e60449afd0017c38f89af`. Set `MODEL` to the local BF16 text export and `MANIFEST` to the approved RL manifest. The timing fixture omits initial and final exports and evaluations. Passing `--checkpoint-at 1` exercises a real intermediate recovery checkpoint and portable export at the first update.

On the Docker host, run the pinned worker in a separate terminal. The fixture's default URL is `http://127.0.0.1:18869` on each training rank. The benchmark used a loopback SSH tunnel from the GPU node to this worker.

```bash
bundle="$PWD/outputs/envscaler-webshop-v1"
worker_dir=$(mktemp -d)
git cat-file blob 89e84f509c6fa72c029f12120671e4e1e7144b7a > "$worker_dir/envscaler_worker.py"
.venv/bin/python "$worker_dir/envscaler_worker.py" \
  --bundle "$bundle/envscaler-qualified/rl-bundle" \
  --upstream "$bundle/envscaler-upstream/interact_with_env" \
  --image sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6 \
  --port 18869
```

On the training node, use the locked environment and launch all four ranks.

```bash
uv sync --locked --python 3.11 --extra zero3 --extra fa4 --extra fused-loss
export PYTHONPATH="$PWD" PATH="$PWD/.venv/bin:$PATH"
mkdir -p outputs/qualification
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" \
  outputs/qualification/apertus.yaml --steps 3 --decode cuda_graph \
  --scoring packed --score-batch 8 --checkpoint-at 1
torchrun --standalone --nproc-per-node=4 scripts/benchmark_envscaler.py step \
  outputs/qualification/apertus.yaml outputs/qualification/apertus
python scripts/benchmark_envscaler.py verify outputs/qualification/apertus \
  --hourly 21.803947
POSTTRAIN_ZERO3_CUDA=2 python -m pytest -q tests/test_posttrain_zero3.py \
  -k apertus_async_rl_checkpoint_resume
python -m pytest -q tests/test_envscaler_throughput.py
python scripts/benchmark_envscaler.py kernels --compare-fp8
```

For the Gemma four-worker qualification, launch the identical repaired worker in four processes and tunnel their loopback ports to 18869–18872 on the GPU node. The following commands reproduce the fixed-work decoder comparison and a full native timing fixture. The primary endpoint defaults to port 18869. The Gemma 12B H200 trial uses `SLIDING=grouped`, `ROLLOUT_BATCH=32`, and `SCORE_BATCH=8`. Set `STUDENT=gemma-12b` for offline receipt verification. The 31B fixture uses widths 16 and 4 and `STUDENT=gemma-31b`.

```bash
python scripts/benchmark_rl_decode.py "$MODEL" --batch 32 --prompt 1024 \
  --capacity 4096 --tokens 128 --repeats 3
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" \
  outputs/qualification/gemma.yaml --template "$qual/qualification.yaml" \
  --steps 3 --decode cuda_graph_pipelined --scoring packed \
  --action-format gemma_native_or_json --lookup-tokens 8 \
  --gemma-sliding "$SLIDING" --rollout-batch "$ROLLOUT_BATCH" --score-batch "$SCORE_BATCH" \
  --worker-replica http://127.0.0.1:18870 --worker-replica http://127.0.0.1:18871 \
  --worker-replica http://127.0.0.1:18872
torchrun --standalone --nproc-per-node=4 scripts/benchmark_envscaler.py step \
  outputs/qualification/gemma.yaml outputs/qualification/gemma
python scripts/benchmark_envscaler.py verify outputs/qualification/gemma \
  --template "$qual/qualification.yaml" --hourly 22.130372807 --bf16-tflops-per-gpu 989 \
  --action-format gemma_native_or_json --student "$STUDENT"
```

The 355.87-second four-H200 NVL run used commit `cc172df`. In the four-worker Gemma command above, use `--gemma-sliding grouped --rollout-batch 32 --score-batch 8 --session-batch 64 --prefix-batches 2 --response-quantum 256 --lookup-backend batched --lookup-tokens 32`, keeping the `gemma_native_or_json` action format. Add `--stop-on-gate-miss` to the trainer command. Use `--hourly 19.2569444444 --bf16-tflops-per-gpu 835.5` for verification.

The first 319.07-second update used commit `9082e82` with the same NVL command, plus `--group-shard 2 --score-pack-tokens 32768` and `--action-format gemma_native_dialogue` for both the fixture and verifier. It generated 259,601 action tokens, performed 1,507 native steps, and obtained positive terminal rewards in 19 episodes. Six mixed-reward groups required scoring 289,001 transcript tokens. The prior 355.87-second update scored 586,617 tokens in 12 mixed groups. This first observation beat the model's ceiling by 8.86 seconds. Qualification requires three consecutive valid updates. The verifier can report every completed update while the trainer continues.

The second native-dialogue update stopped when two ranks received HTTP 500 during reward verification. The four rank traces contain 244,464 generated action tokens and 719.48 GB of prefix KV copied to host before exit. There is no second optimizer receipt. A private CPU replay of a task from that batch reproduced the missing-key error. The unchanged episode earned 0.1818. A legal image upload created a new ID, the native list operation confirmed it, and terminal verification failed when a check looked up that ID in the initial state. The GPU exceptions carried no task IDs, so the replay establishes a reachable failure in the frozen fixture. The observed speed qualification stands at one of three updates.

Replay the image failure against a separately launched pinned reservation-qualification worker. The command verifies the worker and bundle digests and prints only scalar results and digests.

```bash
PYTHONPATH=. python scripts/qualify_envscaler_image.py "$qual/rl-bundle" \
  --worker http://127.0.0.1:18869
```

To reproduce the two-B200 speed candidate, use two workers and `torchrun --nproc-per-node=2`. Add `--session-batch 64 --group-shard 4 --prefix-batches 2 --response-quantum 256 --lookup-backend batched --lookup-tokens 8` to the 12B fixture above. The four-B200 candidate uses four workers, the `gemma_native_dialogue` action format and two retained prefix batches for 12B or four for 31B. Its next comparison uses a 256-token slice and a 32-token batched draft. The verifier requires the action-format argument to match each trial. For B200 receipts, pass `--bf16-tflops-per-gpu 2250`.

On Engaging, submitting a single Slurm job with `--partition=mit_normal_gpu,mit_preemptable` makes it eligible for either queue. Use persistent shared storage for the trainer output when the checkpoint must survive node loss. An interrupted job resumes from its atomic `resume-zero3.json` pointer using the same recipe, code, world size and `posttrain --resume`.

For a bounded checkpoint-only qualification add `--until-midpoint` to the trainer benchmark command. It returns after both artifacts are durable and the active native sessions have closed. Run `python scripts/benchmark_envscaler.py check-midpoint outputs/qualification/apertus/trainer` on the stopped midpoint to rehash every recovery file and compare every portable tensor with the assembled ZeRO master weights. Use a fresh output directory for every benchmark. Pass `--stop-on-gate-miss` to `step` to stop at the first completed update that fails its model-specific qualification criterion. The verifier reports partial observations and requires every planned update for a pass. A production run uses its bound training recipe and normal `posttrain --backend zero3` entry point. The throughput fixture must never serve as a production recipe.

### Gemma 31B on four B200s

Point `MODEL` at the pinned 31B snapshot, `MANIFEST` at the 1,700-task RL manifest and `QUAL` at the corresponding private qualification template. The four local worker endpoints must serve its bound fingerprint. The measured node price was $32.70833/hour. The following commands use the corresponding 522.10-second budget and apply the required 20% margin in both the trainer and verifier.

```bash
run=outputs/qualification/gemma-31b-b200
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" "$run.yaml" \
  --template "$QUAL" --steps 3 --decode cuda_graph_pipelined --scoring packed \
  --action-format gemma_native_dialogue --rollout-batch 16 --session-batch 32 \
  --prefix-batches 2 --response-quantum 256 --lookup-backend batched \
  --lookup-tokens 32 --lookup-rows 3 --gemma-sliding grouped --bucket-prefill \
  --group-shard 2 --score-batch 4 --score-pack-tokens 32768 \
  --worker-replica http://127.0.0.1:18870 --worker-replica http://127.0.0.1:18871 \
  --worker-replica http://127.0.0.1:18872
torchrun --standalone --nproc-per-node=4 scripts/benchmark_envscaler.py step \
  "$run.yaml" "$run" --optimizer-placement cpu --stop-on-gate-miss --target-seconds 522.098986
python scripts/benchmark_envscaler.py verify "$run" --student gemma-31b \
  --template "$QUAL" --action-format gemma_native_dialogue --hourly 32.708333 \
  --bf16-tflops-per-gpu 2250 --target-seconds 522.098986
```

The second native trial uses one tensor-parallel policy across four B200s. Use the same commands with a fresh output directory. In the fixture replace the rollout and session widths with `--rollout-batch 64 --session-batch 64`, set `--prefix-batches 1`, remove `--group-shard 2`, and add `--backend tensor_parallel_envscaler --refill-sessions`. The completed update generated 436,900 actions, scored 1,211,791 positions and performed 3,417 native tool calls with 20 mixed-reward groups. Its 5,556,410 recomputed prompt tokens are counted once across the tensor-parallel ranks. Total physical prefix KV offload fell from 4,785.0 to 606.6 GiB. The four ranks spent 1,614.80 s in rollout, 269.90 s scoring and 11.60 s in AdamW. Refill admits a new episode when a slot becomes free. Each episode retains its global seed, turn order and position in the GRPO group. The rollout uses native BF16 pointwise operations and live GPU weight partitions. The two- and four-GPU reference checks compared fixed-token logits and KV state against the unpartitioned model across both Gemma attention types.

```bash
torchrun --standalone --nproc-per-node=2 scripts/qualify_gemma_tensor_rollout.py
torchrun --standalone --nproc-per-node=4 scripts/qualify_gemma_tensor_rollout.py
python scripts/benchmark_rl_decode.py "$MODEL" --compare-pointwise --batch 16 \
  --prompt 2048 --tokens 64 --capacity 4096 --repeats 3
```

The first fused-pointwise prototype increased fixed-work decode from 457 to 621 tokens/s and matched all 16 final argmax rows. Its final logits had 3.72% relative L2 error against the 1% admission threshold. The verified tensor-parallel update used native pointwise operations. The revised BF16 implementation preserves the pinned mean reduction and learned scale and uses the native BF16 GeGLU lookup. At 16 rows, 2,048 prompt tokens and 64 forced decode steps on one B200, this implementation increased throughput from 438.53 to 524.44 tokens/s (+19.6%). All 16 final logit vectors matched exactly. Peak allocation was 76.60 GiB in both trials.

### Continuously batched Gemma RL qualification

The candidate uses a separate vLLM 0.34.0 inference environment and the pinned ZeRO trainer environment on the same machine. Both processes see the same four GPUs in the same order. The trainer sends its live BF16 weights and persistent buffers through CUDA IPC at each update. Each trajectory retains its native worker session and full tokenized transcript. The serving engine sleeps before the trainer scores the completed episodes. The trainer still owns rewards, grouped advantages, gradients and AdamW.

On four B200s the default serving backend selected FlashInfer. Its TRTLLM-GEN context launcher lacked the 512-wide global-head kernel and failed during startup. The retry explicitly selects Triton paged attention. The packed ZeRO scorer uses its separately probed sliding and global training kernels.

The Triton serving engine started and completed the released-weight comparison. It matched three of four greedy tokens. Maximum top-eight log-probability error was **2.08683** against the **0.20** threshold. Across all 262,144 vocabulary entries the total variation distances were 0.02823 at 17 input tokens and 0.05664 at 1,027. Qualification stopped before native episodes or an optimizer update. This serving path has no qualified RL throughput. The four-B200 rental was released at 9:42 am Pacific. At 9:43 am, this RL campaign had $128.62 in posted charges and $129.66 estimated including delayed metering.

The scorer computes advantages on complete prompt groups and then distributes eligible trajectories by transcript length across the training ranks. The native TP4 run kept entire prompt groups on each scoring rank. Its scoring phase took 269.90 s for 1,211,791 positions. The continuously batched rollout uses the same length-balanced scorer as the replicated native trainer. Four backend checks verify that the global denominator and the trajectory-to-advantage assignments survive redistribution.

### Gemma policy scoring and prompt reuse

On the fastest released 31B update, rollout took 1,614.80 s, policy scoring took 269.90 s and CPU AdamW took 11.60 s. The policy scorer runs a transformer forward and backward on the four GPUs. The transcript includes prompts and tool replies because later actions attend to them. Only sampled action positions contribute to the GRPO loss. The rollout scheduler recorded 2.86 s waiting for environment work with no episode ready to decode. Halving policy scoring alone would reduce the 1,896.60-second update by 7.1%. The released-weight qualification threshold on that node is 417.68 s for each of three updates. At the observed 436,900 actions per update, the threshold requires 1,046 end-to-end action tokens/s. Holding scored and prefetched positions fixed, this corresponds to 15.73% wall MFU under the report's parameter-FLOP convention. The measured rate was 230.36 tokens/s at 3.46% wall MFU.

The Gemma BF16 scorer supports optional compilation of FP32 temperature scaling and cross-entropy over the vocabulary after the model applies its final logit cap. The reduced-model comparison uses both attention types, the released 262,144-entry vocabulary and a fixed signed-advantage batch. Warm medians are from one local RTX 4090. Peak memory counts allocations above the start of the measured operation.

| Measured work | Eager | Compiled | Eager peak | Compiled peak |
|---|---:|---:|---:|---:|
| Loss and backward, 512 action positions | 14.14 ms | 2.96 ms | 1,536 MiB | 512 MiB |
| Loss and backward, 1,024 action positions | 30.66 ms | 6.76 ms | 3,072 MiB | 1,024 MiB |
| Four-layer Gemma forward and backward, 2,048 transcript positions and 1,024 actions | 95.72 ms | 70.25 ms | 3,952 MiB | 2,928 MiB |

Maximum per-token loss difference was 9.54e-7 and maximum BF16 input-gradient difference was 4.77e-7. Both Gemma text families passed the clipped-objective and parameter-gradient comparison. A one-rank ZeRO-3 update on the 74.2M-parameter fixture completed with a finite global gradient norm of 227.97. This test uses SDPA and the selected-token head. Production uses packed attention and requires a new released-weight measurement.

After group normalization, the trainer assigns eligible transcripts across ranks by length. It schedules the existing TP4 scoring packs in descending total length so similar amounts of work reach each synchronization point. Five fixed synthetic batches each contain 32 groups of eight episodes with 20 mixed-reward groups. Compared with the original whole-group assignment, the sum of the largest transcript count in each round fell by 25.0–38.7%. Dummy packs fell from 9–27 per update to zero. Reordering already length-balanced packs accounted for 0.2–2.4% of the count reduction relative to that intermediate layout. These counts describe scheduling. The qualification launcher also writes actual pack lengths and scoring wall time per rank.

Four returning waves in the released 31B rollout followed a single context-limited episode. Their prefix cache hit count was zero. Together they processed 2,542,934 padded prompt positions and took 196.47 s including generation. The native Gemma sampler now lets a terminal singleton read the retained batch's KV without replacing it. In a fixed eight-row, two-singleton test, the returning wave reused 4,096 positions and submitted 32 padded positions, down from 4,128. Median time for the two singletons and returning wave fell from 160.31 to 138.82 ms across five measured repeats. Every greedy action and termination flag matched. End-to-end 31B timing with both changes is pending.

Run the local checks from the trainer checkout with its pinned environment.

```bash
PYTHONPATH=. python scripts/benchmark_gemma_grpo.py head
PYTHONPATH=. python scripts/benchmark_gemma_grpo.py layout
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=1 \
  scripts/benchmark_gemma_grpo.py model
PYTHONPATH=. OMP_NUM_THREADS=2 python scripts/benchmark_gemma_grpo.py refill
PYTHONPATH=. pytest -q tests/test_envscaler_throughput.py \
  -k 'compiled_gemma_policy_loss or distributes_existing_packs or terminal_singleton_keeps'
```

### Paged serving reference commands

The four-B200 serving log selected vLLM's native RMS normalization implementation. On 64 actual 31B embedding rows and the released first-layer scale, rounding before the learned scale differed from Transformers at 86,177 of 344,064 BF16 values. Applying the scale in FP32 matched every value. Retaining FP32 tensor-parallel partials also reduced relative error on 64 released down-projection rows with synthetic activations from 0.00325 to 0.00257 in a single-GPU emulation.

The isolated normalization fix still failed a 60-layer, 39.5M-parameter synthetic test with the same sequence of sliding and global layers. Maximum top-eight log-probability error was 11.20 for stock vLLM, 9.70 with Transformers normalization, and 8.47 with vLLM's Transformers model backend. All three used Triton paged attention on one RTX 4090. On the 17-token prefix, embedding inputs matched exactly. The stock first-layer output differed by 1.04% relative L2 and layer 59 by 77.16%. These numbers describe the synthetic policy. The released four-B200 maximum error remains 2.08683.

Capture the released-weight reference in the trainer environment before starting the server. Use a private machine with a loopback-only listener because vLLM's development API accepts serialized CUDA IPC handles.

```bash
python scripts/qualify_gemma_served_policy.py reference "$MODEL" "$RUN/reference.pt"
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_RELOAD_MODE=direct \
  "$VLLM_ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 19887 \
  --served-model-name live-policy --attention-backend TRITON_ATTN \
  --dtype bfloat16 --tensor-parallel-size 4 \
  --language-model-only --max-model-len 16384 --max-num-seqs 192 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.68 \
  --kv-cache-memory-bytes 80G --enable-sleep-mode --generation-config vllm \
  --weight-transfer-config '{"backend":"ipc"}' --enable-prompt-tokens-details \
  --max-logprobs -1 --disable-log-requests --max-cudagraph-capture-size 192
```

Run the following commands from the trainer environment after the server responds on its health endpoint. The first comparison also measures full-vocabulary divergence on two deterministic prefixes. Each timed rollout compares the synchronized serving policy with the current ZeRO model at four prefix lengths. The reference checks and weight transfers are included in update wall time.

```bash
python scripts/qualify_gemma_served_policy.py compare "$RUN/reference.pt"
curl --fail -X POST 'http://127.0.0.1:19887/sleep?level=2'
run="$RUN/gemma-31b-vllm"
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" "$run.yaml" \
  --template "$QUAL" --steps 3 --backend vllm_envscaler --decode vllm \
  --vllm-url http://127.0.0.1:19887 --action-format gemma_native_dialogue \
  --rollout-batch 192 --scoring packed --score-batch 4 --score-pack-tokens 32768 \
  --worker-replica http://127.0.0.1:18870 --worker-replica http://127.0.0.1:18871 \
  --worker-replica http://127.0.0.1:18872
torchrun --standalone --nproc-per-node=4 scripts/benchmark_envscaler.py step \
  "$run.yaml" "$run" --check-served-policy --optimizer-placement cpu \
  --stop-on-gate-miss --target-seconds 522.098986
python scripts/benchmark_envscaler.py verify "$run" --student gemma-31b \
  --template "$QUAL" --action-format gemma_native_dialogue --hourly 32.708333 \
  --bf16-tflops-per-gpu 2250 --target-seconds 522.098986
```

### Released 31B scoring and serving on one B200

The packed scorer used the pinned BF16 text backbone with activation checkpointing. Two synthetic transcripts supplied 4,096 positions, including 2,048 action targets with signed advantages. The 256-wide sliding layers used FA4. The 512-wide global layers used the probed Triton forward and tiled matrix-multiply backward. Three warm forward/backward measurements gave medians of 1.441 s with eager cross-entropy and 1.431 s with compiled cross-entropy. Both peaked at 62.44 GiB above the model allocation. Maximum action log-probability difference was 0.00000381.

Comparing all 30,697,345,280 parameter gradients against the first eager backward gave 3.27% relative L2 for a second eager backward, and 6.02% and 2.17% for two compiled-loss runs. Gradient cosines were 0.999662, 0.999201 and 0.999868. Capped logits matched exactly. Loss-head gradient relative L2 was zero for the eager repeat and below 1e-8 for both compiled runs. The variation across eager backwards limits attribution of the parameter-gradient differences to the loss implementation. Eager loss remains the training default. The qualification fixture accepts `--compile-policy-loss` for paired measurements.

The following measurements use four deterministic integer prefixes of 17, 89, 1,027 and 1,283 tokens. All serving variants used the released weights on one B200. The trainer compared all 262,144 vocabulary entries at each prefix.

| Execution path | Greedy matches | Largest top-eight log-probability difference |
| --- | ---: | ---: |
| Pinned Transformers, identical execution | 4/4 | 0.000 |
| Pinned Transformers, batch of two identical prompts | 3/4 | 0.546 |
| Pinned Transformers, final token from KV cache | 3/4 | 0.345 |
| Pinned Transformers, batch of two and final token from KV cache | 3/4 | 0.653 |
| vLLM native model, Triton paged attention, eager | 3/4 | 1.706 |
| vLLM native model, Triton paged attention, compiled and graphed | 3/4 | 2.026 |
| vLLM native model, pinned normalization formula, Triton | 3/4 | 1.280 |
| Same normalization, 50 FlashInfer sliding layers and 10 Triton global layers | 3/4 | 1.283 |
| vLLM Transformers model, attention-only fusion and Triton | 3/4 | 1.830 |
| Same Transformers model, direct SDPA on complete fresh prefills | 3/4 | 1.962 |

The 0.20 check detects changes in the pinned trainer's own BF16 execution when batch shape or cache use changes. The one-B200 results also establish that tensor-parallel communication is unnecessary to reproduce the larger serving discrepancy. The released 31B full-update baseline remains 1,896.60 s and 230.36 end-to-end action tokens/s on four B200s.

Reproduce the trainer controls and the packed scoring comparison with the locked trainer environment and its FA4 extra.

```bash
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py reference "$MODEL" "$RUN/reference.pt"
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py native-controls "$MODEL" "$RUN/reference.pt"
PYTHONPATH=. python scripts/benchmark_gemma_released_scoring.py "$MODEL"
PYTHONPATH=. python scripts/benchmark_gemma_released_scoring.py "$MODEL" --full-gradients
```

### Native EnvScaler prompt comparisons on one B200

Four resets from the pinned 1,700-task training partition supplied prompts of 4,241–5,742 tokens. Each prompt was also scored after eight greedy tokens from the pinned trainer. All eight next-token argmaxes matched in the BF16 paged engine with Transformers normalization. The largest top-eight log-probability difference was 0.69843. At the approved 0.8 sampling temperature, maximum total variation distance was 0.00885 and maximum KL divergence from the trainer was 0.00275 nats.

On four prompts with eight fixed-length draws each, one B200 generated 2,048 tokens in 5.764, 5.804 and 5.757 seconds, or **355.32 generated tokens/s** at the median. These timings include fresh prompt processing. They use vLLM 0.34.0 in eager BF16, 32 GiB of KV cache, 50 Triton sliding layers and 10 Triton global layers. The fixed draws contain no tool turns, rewards or optimizer updates. At perfect four-way replication of this component rate, generating 436,900 actions would consume 307.40 s of the 417.68 s cost ceiling. The last verified four-B200 update spent 281.50 s on scoring and AdamW alone.

The full-prompt BF16 trainer reproduced all eight logit vectors when run individually and in batches of two. Replaying the final token from its own KV cache matched all eight greedy tokens, with maximum top-eight log-probability differences of 0.452 individually and 0.488 in batches of two. With IEEE FP32 computation on the same released BF16 weights, both the BF16 trainer and the paged engine matched all eight FP32 greedy tokens. At temperature 1 the largest full-vocabulary total variation distances from FP32 were 2.49% for the trainer and 1.71% for the paged engine. Mean distances were 0.565% and 0.622%. The existing 0.20 top-eight serving criterion is still open.

The wide global attention gradient uses bounded query tiles. The fused backward combines the causal mask, FP32 softmax and row reduction in one Triton kernel. Key spans longer than 16,384 positions use the existing bounded matrix-multiply backward. These medians measure one 512-wide layer with 32 query heads and four KV heads on one B200. Workspace is peak allocation above its inputs.

| Transcript length | Previous backward | Fused backward | Previous workspace | Fused workspace |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2.69 ms | 1.58 ms | 0.54 GiB | 0.35 GiB |
| 8,192 | 44.30 ms | 24.72 ms | 0.82 GiB | 0.63 GiB |
| 16,384 | 197.16 ms | 128.23 ms | 1.19 GiB | 1.00 GiB |

Two 8,192-token transcripts with 2,048 action targets took 6.388 s with the original gradient and 5.986 s with the fused gradient through the full 31B checkpointed scorer. Both used 69.21 GiB above the model allocation. Log probabilities matched exactly. The largest difference amongst up to 128 sampled entries per parameter was 176. The three layer-level Q/K/V comparisons had relative L2 discrepancies below 0.000145. The long-pack result needs a repeated eager parameter-gradient comparison. The trainer defaults to the existing tiled backward and accepts `--fused-global-backward` in the qualification fixture.

Run the reference commands in the pinned trainer environment. Set `BUNDLE` to its bound private RL bundle, `QUAL` to the corresponding qualification YAML and `TRAIN_WORKER` to its training worker endpoint. Run the paged benchmark in the separate vLLM 0.34.0 environment.

```bash
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py native-reference \
  "$MODEL" "$BUNDLE" "$QUAL" "$RUN/native.pt" --worker "$TRAIN_WORKER"
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py native-controls "$MODEL" "$RUN/native.pt"
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0 \
  "$VLLM_ENV/bin/python" scripts/benchmark_gemma_paged_policy.py \
  "$MODEL" "$RUN/native.pt" "$RUN/paged.json" --pinned-norm --native-groups \
  --scores "$RUN/served-scores.pt"
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py fp32-controls \
  "$MODEL" "$RUN/native.pt" --served-scores "$RUN/served-scores.pt"
PYTHONPATH=. python scripts/benchmark_rl_decode.py "$MODEL" --native-reference "$RUN/native.pt"
PYTHONPATH=. python scripts/benchmark_rl_decode.py "$MODEL" --compare-response-limits \
  --batch 8 --prompt 1024 --tokens 16 --capacity 4096 --repeats 3
PYTHONPATH=. python scripts/benchmark_gemma_released_scoring.py "$MODEL" --global-backward-only
PYTHONPATH=. python scripts/benchmark_gemma_released_scoring.py "$MODEL" --compare-global-backward
# Repeat all parameter gradients on the long pack to resolve the sampled difference.
PYTHONPATH=. python scripts/benchmark_gemma_released_scoring.py "$MODEL" --full-global-gradients
```

A separate released-31B scheduler check generated the same 115 forced actions for eight episodes, one with three tokens left in its context and seven with 16. Grouping equal response limits took 1.027, 1.026 and 1.028 s. Sharing the three-token slice across the whole wave took 0.876, 30.809 and 0.873 s. The 14.7% median reduction includes a 30.8-second outlier in the new path's three trials. The full rollout remains the reliability check.

The two-group native rollout uses the same pipeline and tool action format as the trainer. It opens 16 sessions on two bound training workers. Use `MANIFEST` for the bound RL manifest. The time limit is checked between generation waves and worker sessions close on exit.

```bash
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" "$RUN/two-groups.yaml" \
  --template "$QUAL" --steps 3 --decode cuda_graph_pipelined --scoring packed \
  --action-format gemma_native_dialogue --rollout-batch 16 --session-batch 16 \
  --refill-sessions --response-quantum 256 --slice-to-shortest --fused-pointwise \
  --lookup-backend batched --lookup-tokens 32 --lookup-rows 3 --gemma-sliding grouped \
  --bucket-prefill --worker "$TRAIN_WORKER" --worker-replica "$SECOND_TRAIN_WORKER"
PYTHONPATH=. python scripts/qualify_gemma_served_policy.py native-rollout \
  "$MODEL" "$BUNDLE" "$RUN/two-groups.yaml" --workers "$TRAIN_WORKER" "$SECOND_TRAIN_WORKER" --seconds 255
```

The native trial's last completed wave receipt recorded 10,586 generated actions, 152 tool calls and 13 generation waves in 108.42 s on one B200 (97.64 action tokens/s). All 16 sessions opened and one had closed at that receipt. The bounded rental ended during the following wave. Both private worker sandboxes were reset afterward and returned their original fingerprints. The partial rate includes reset, prefill and graph capture in the timed rollout. This trial produced zero optimizer updates and no complete two-group reward statistic. The fixed native-versus-fused 32-draw comparison and the combined paged-operation check remain unmeasured.

Vast confirmed release of 64115657 at 10:44:40 am Pacific on December 4. Allocated time was 29 min 23 s. Compute, disk and metered transfer for this lease totaled an estimated $4.07. As of 10:44:56 am Pacific, RL qualification charges across leases were $134.64 posted and $135.75 including delayed metering, leaving $64.25 of the $200 budget. The earlier $40.54 SFT qualification is accounted separately.

The implementation is in commit `2872ed36ed` on `codex/envscaler-rl-throughput`. The repository suite passed 450 checks with 29 skips. Final focused runs passed 138 EnvScaler and weight checks with three skips and 90 trainer and packed-dispatch checks with 18 skips. Ruff and the Git diff whitespace check passed.

### Multi-node Gemma RL qualification

Run the same checkout and bound recipe at the same path on each host. The trainer shards optimizer state across all ranks. The paged backend runs one or more independent serving replicas on each host. Each replica keeps its TP ranks and CUDA IPC weight handles on that host. By default each prompt's completions stay together. With four replicas and eight completions per prompt, `--group-shard 2` sends two completions of every prompt to each replica. This trades some shared prefill for more even exposure to slow tasks. Both layouts use the same worker endpoint, reset seed and per-turn sampling seed for a given global episode. The trainer restores prompt and completion order before computing group advantages. It packs the nonzero-advantage transcripts across all training ranks and normalizes gradients by all sampled action tokens.

Set `NODES`, `GPUS_PER_HOST`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` for the allocation. Use private reachable addresses for torchrun and match the native training worker fingerprint on each host's loopback endpoints. The following native fixture uses the released Gemma 31B checkpoint, runs up to three full 32 × 8 updates, and stops at a missed 417.68-second target. Stage the recipe, trainer environment, model metadata and task manifest before launch. The root may own the only copy of the training weights.

```bash
python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" "$RUN.yaml" \
  --template "$QUAL" --steps 3 --backend replicated_envscaler \
  --decode cuda_graph_pipelined --action-format gemma_native_dialogue \
  --rollout-batch 16 --session-batch 16 --refill-sessions --prefix-batches 1 \
  --lookup-backend batched --lookup-tokens 32 --lookup-rows 3 --response-quantum 256 \
  --gemma-sliding grouped --bucket-prefill --fused-pointwise --cpu-parameter-shards \
  --scoring packed --score-batch 4 --score-pack-tokens 32768 --score-best-fit \
  --worker "$TRAIN_WORKER" --worker-replica "$SECOND_TRAIN_WORKER"
torchrun --nnodes="$NODES" --nproc-per-node="$GPUS_PER_HOST" --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" scripts/benchmark_envscaler.py \
  step "$RUN.yaml" "$RUN" --node-local-output --optimizer-placement cpu_shared_grad \
  --stop-on-gate-miss --target-seconds 522.098986
```

On the coordinator, verify each complete update's native calls, terminal rewards, gradient norm, full wall time, FLOP estimates, actual GPU count and price.

```bash
python scripts/benchmark_envscaler.py verify "$RUN" --template "$QUAL" \
  --student gemma-31b --action-format gemma_native_dialogue --hourly "$FLEET_USD_H" \
  --bf16-tflops-per-gpu 989 --target-seconds 522.098986
```

For paged inference, stage the serving checkpoint on each participating host and launch one BF16 vLLM server per contiguous TP block using the server command above. Set each server's `CUDA_VISIBLE_DEVICES` to its block of devices, its `--tensor-parallel-size` to the block width and its loopback port to 19887 plus its local block index. Make the KV reservation fit alongside training shards on the allocated GPU. Sleep each server at level 2 after startup. Generate the fixture with `--backend vllm_envscaler --decode vllm --vllm-url http://127.0.0.1:19887 --vllm-tp-size 2`, the same native action format, and the same scoring arguments. Omit native graph-decoder options. Compare TP1 and TP2 on the same allocation. The real-prompt precision result above used a separate single-B200 pinned-normalization variant.

Capture private training prefix IDs using `qualify_gemma_served_policy.py native-reference --prefix-ids`. The timed paged fixture accepts `--observe-served-prefixes PATH` to re-score those same prefixes against the current ZeRO weights on every update and query every serving replica after weight synchronization. Its metrics include TV, KL, greedy agreement, and the expected disagreement probability of two independent draws from the trainer or from opposite backends. The existing synthetic top-eight check remains available through `--check-served-policy`.

For the Gemma 31B normalization comparison, add the trainer checkout to the serving process's `PYTHONPATH` and pass `--worker-cls scripts.gemma_paged_worker.Gemma31Worker` to vLLM 0.34.0. This installs the pinned FP32 reduction and scale in each GPU worker before it loads weights. The worker checks the 50 sliding layers and 10 global layers and records the number of normalization modules in its startup log. To compare the native trainer's fused BF16 implementation of the same operation, use `scripts.gemma_paged_worker.FusedGemma31Worker` with identical attention, sampling and serving settings. Keep the serving endpoint on loopback during live weight synchronization.

The production entry point is `torchrun ... -m genealogy_artifacts.posttrain "$PRODUCTION_RECIPE" --backend zero3 --optimizer-placement cpu_shared_grad --node-local-output --out "$OUT"`. Preserve the bound 64-update schedule. Midpoint snapshots write asynchronously. Rank zero commits the resume pointer only after all hosts have synced their files, and owns the portable exports. Other hosts store optimizer and RNG shards in a sibling directory named from the output and node rank. Resume with the original rank layout and all of its disks. A fully shared output directory also works when the node-local option is omitted. A scalar timing trial omits optimizer and portable writes. Report checkpoint overhead separately for the production deadline.

### Gemma 12B native RL on two physical H200 hosts

The released Gemma 4 12B IT text policy ran with BF16 weights and KV on two hosts with eight H200 SXMs each. Both trials used commit `d649b8c`, the 32-prompt × 8-sample EnvScaler update, the pinned repaired training worker, CUDA graph decoding, and 32,768-position packed GRPO scoring. Training used independent native rollout replicas and full-world ZeRO-3. The fleet cost $32.078 per hour. Both attempts together occupied 11 minutes 10 seconds, attributable as $5.97 of the SFT owner's existing rental. Added rental charges were $0.

| Measured phase or count | Contiguous prompt groups, 1 KV batch | Two-sample shards, 4 KV batches |
| --- | ---: | ---: |
| Generated actions | 285,968 | 261,664 |
| Native calls observed through the final generation wave | 1,481 | 1,516 |
| Newly computed / reused prompt positions | 9,894,841 / 10,995,924 | 1,026,628 / 27,724,700 |
| Prefix reuse | 52.64% | 96.43% |
| Slowest rank from trainer ready to last generation wave | 217.85 s | 104.55 s |
| Generated actions/s through that wave | 1,313 | 2,503 |
| KV offloaded to CPU | 0 B | 0 B |
| Committed GRPO optimizer updates | 0 | 0 |

The parameter-FLOP estimate through the last generation wave was 7.03% and 1.85% of the 16 GPUs’ dense BF16 peak. It counts two FLOPs per parameter for each newly computed prompt position and generated action, using the released text policy’s 11,907,350,272 parameters and 989 TFLOP/s per H200. Reusing 96.43% of prompt positions cut the counted work. The faster rollout produced 1.91× as many actions per second. Sampled trajectory lengths differed. The timer ends at the final recorded generation wave, before gradient computation, AdamW and checkpointing. The first trial stopped during scoring when the scratch monitor encountered an atomically renamed compiler file. The repaired second trial returned both hosts during scoring at the SFT owner's recall. Both process trees and all GPU PIDs were verified clear at 11:33:37 am PST. At the fleet price, the 12B economic target is 164.86 s per full update. The second generation tail leaves 60.31 s for the remaining work. Full-update MFU, cost per trained update, and three-update repeatability on this allocation are pending.

To reproduce the second trial, use the two-host commands above with the pinned 12B initializer and its bound worker manifest. Set `NODES=2`, `GPUS_PER_HOST=8`, `--rollout-batch 16 --session-batch 16 --group-shard 2 --prefix-batches 4`, `--lookup-backend batched --lookup-tokens 32 --lookup-rows 3`, `--response-quantum 256 --refill-sessions --slice-to-shortest`, and `--score-best-fit`. For both the step and verifier commands use `--target-seconds 206.0709008495199`. For verification select `--student gemma-12b --hourly 32.078 --bf16-tflops-per-gpu 989`. The verifier applies the 20% margin.

Commit `e5c3a32` also skips Gemma's vocabulary projection on intermediate fresh prefill chunks and reuses ordered whole-batch KV storage on incremental prefill. `--prefill-chunk-tokens` can vary the 512-position default to compare prefill block sizes. Qualification rank traces now write the scalar rollout and scoring-plan handoff before starting backward, including native call counts and the scoring token denominator. The two timed trials predate these changes.

### Host-local native TP for Gemma 31B

Commit `7c6b436` adds `--backend tensor_parallel_envscaler --native-tp-size 2` to the ordinary fixture and trainer. On two eight-GPU hosts this creates eight two-GPU BF16 rollout policies. Each update redistributes the current global ZeRO row shards into the projections each policy needs. Row projections go to their TP owners. Column projections exchange their owned input columns. FP32 projection reductions and synchronized draws stay inside each replica. Global episode indices preserve reset seeds and GRPO prompt groups when trajectories return to the 16-rank optimizer. CPU parameter shards are supported. The previous full-world TP configuration remains available.

The exact pinned 31B geometry passed across all 60 layers with TP2, TP4 and TP8 on a 16-rank trainer. The BF16 rollout weights alone require 29.90, 16.27 and 9.63 GiB per GPU respectively. KV, scoring activations and optimizer transients add to those figures. The two-host TP2 fixture passed the normal recipe and backend validators, and the final local suite passed 391 checks with 96 GPU skips.

On four local Gloo ranks, two replicas with distinct prompts each matched all 18 greedy decisions of a reduced BF16 Gemma reference. Across 36 distinct fixed-prefix decisions the maximum absolute logit difference was 0.00684, the maximum next-token total variation distance at temperature 0.8 was 0.001153, and the maximum KL divergence was 0.00000422 nats. The test exercised both native attention widths, sliding-window crossings, K=V, eight forced decode steps and restoration of every original parameter pointer. A separate four-rank test checked both redistribution axes across two weight versions, an idle replica, restored sample order, asynchronous checkpoint writes and node-local optimizer recovery. These CPU checks provide no GPU throughput estimate.

Run the GPU parity check once on the actual allocation before using this new layout. Both commands below run on every host with the same private master address and distinct node ranks.

```bash
export PYTHONPATH="$PWD"
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29649 \
  scripts/qualify_gemma_tensor_rollout.py --native-tp-size 2 --cpu-parameter-shards
```

For the first released-weight comparison use the 31B fixture above with `--backend tensor_parallel_envscaler --native-tp-size 2 --rollout-batch 32 --session-batch 32 --group-shard 2 --prefix-batches 4`. Keep `--cpu-parameter-shards --score-best-fit --score-pack-tokens 32768`, the four local worker endpoints, the 32 × 8 prompt schedule and the ordinary scalar verifier. Use a separate output folder for the 16 independent-replica baseline with the same group sharding and prefix retention. The existing 31B acceptance ceiling is 417.68 s per full update.

On the earlier verified 12B update, the trainer scored 288,572 positions. If a new update has that same scoring load, the 104.54 s rollout would leave 55.67 s for scoring after allowing 3.14 s for AdamW and 1.51 s of other overhead from the earlier receipt. That requires 5,184 scoring positions/s. The recalled trial has no final scoring denominator.

For 31B, the previous complete update generated 436,900 actions and scored 1,211,791 transcript positions. The following phase budgets preserve the 417.68 s target and allow 11.60 s for AdamW and 0.31 s for other overhead. They assume sixteen H200 SXMs and the previous trajectory workload.

| Assumed 31B scoring parameter MFU | Estimated scoring time | Available rollout time | Required rollout actions/s |
| ---: | ---: | ---: | ---: |
| 9.19% | 153.48 s | 252.29 s | 1,732 |
| 15.00% | 94.03 s | 311.74 s | 1,401 |
| 20.00% | 70.52 s | 335.25 s | 1,303 |

The qualification fixture accepts `--overlap-zero3-comm` to overlap parameter prefetch and FP32 gradient reductions on the full training world during scoring. DeepSpeed prefetches up to 50 million BF16 elements plus the last module in a bucket. The pinned 31B geometry gives an estimated transient collective workspace of 13.22 GiB/rank with the original settings and 26.53 GiB/rank with overlap. The trainer checks the corresponding workspace before initialization. The option leaves the loss, advantages, FP32 reduction and optimizer schedule identical. A CPU test loaded both configurations into the pinned DeepSpeed parser and verified the buffer estimates. Both the throughput and peak memory with overlap still require a full GPU update.

### Gemma rollout weight transfer between hosts

With `--backend tensor_parallel_envscaler --native-tp-size 2 --hierarchical-weights`, each host receives the TP projection weights once and distributes them over its local GPU links. The receiving TP replica rotates across projections. The normal trainer rebuilds these shards from the current ZeRO weights at every update. The benchmark records the wall time to enter the live weight context and its CUDA event time in each rank trace.

| Pinned Gemma 31B with TP2 | Projection bytes sent between hosts with direct distribution | Projection bytes sent with local replication |
| --- | ---: | ---: |
| 2 hosts × 4 GPUs | 117,146,910,720 | 58,573,455,360 |
| 2 hosts × 8 GPUs | 234,293,821,440 | 58,573,455,360 |

These counts cover the 410 BF16 projection matrices in one policy refresh. Shared embeddings, other collectives, protocol overhead and GRPO backward contribute additional traffic. The two logical host layouts passed on one CPU machine. The 16-rank run checked every one of 13 projection shards per rank against the dense reduced Gemma fixture, matched 144 of 144 unique greedy decisions across eight TP replicas and restored the original parameter pointers. Maximum total variation at temperature 0.8 was 0.001774. End-to-end speed and GPU peak memory for this transfer mode require a released-weight GPU update.

Run the oracle on each node with the shared coordinator address, a distinct `NODE_RANK`, and the desired local GPU count. Use the same fixture switch for the subsequent normal trainer measurement.

```bash
torchrun --nnodes=2 --nproc-per-node="$GPUS_PER_HOST" --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29569 scripts/qualify_gemma_tensor_rollout.py \
  --native-tp-size 2 --cpu-parameter-shards --hierarchical-weights --time-allreduce-mib 64
```

Use `--family 12b` to run the reduced Gemma unified-text oracle with its single replicated global KV head. On two logical hosts with eight CPU ranks each, the 12B fixture matched 12 BF16 projection shards per rank and all 144 unique greedy decisions. Maximum total variation was 0.000503 at temperature 0.8. For the pinned released 12B text configuration, its 320 TP projections require 87.07 GB of direct cross-host payload or 21.77 GB with local replication on the same 2×8 layout.

### Gemma prefix KV under GPU memory pressure

The 31B released-weight checkout `bc17eb7` offloads whole retained KV snapshots when GPU headroom falls below three times the size of the largest retained snapshot. On eight H200 SXMs, eight independent rollout replicas copied 1.92 TB cumulatively to CPU through 345.95 seconds of the first update. This count sums all device-to-host prefix copies, including successive copies of overlapping prompts.

Commit `9d85a38` offloads the oldest resident layers until the CUDA driver confirms enough free memory. Parents can retain some layers on CPU and others on GPU. Commit `545f6bf` also reuses the native KV layout when all appended suffixes have the same length and releases discarded sliding-window storage. Focused Gemma tests compare next-token logits, per-row KV, retained storage, and unequal prompt lengths across sliding and global layers. The CPU suite passed 396 tests with 97 skips. A focused CPU/CUDA panel passed all 21 checks on a workstation with an RTX 4090.

With a 128 MiB BF16 cache and a simulated 20 MiB memory shortfall on that RTX 4090, the old implementation copied 128 MiB. The new implementation copied 32 MiB. Median copy wall time over seven timed trials was 28.09 ms and 4.19 ms respectively. A full EnvScaler update is needed to measure the effect on H200 rollout throughput. Run the cache regressions in the pinned trainer environment with

```bash
python -m pytest -q tests/test_envscaler_throughput.py \
  -k 'prefix_kv or prefix_batch or incremental_turn_prefill or uniform_suffix or interleaved_prefix'
```

On the dual-socket eight-H200 host, four of eight ranks had 97.95–99.97% of their anonymous host memory on the opposite NUMA node from their GPU. Across all ranks, 53.63% of 319.47 GiB was remote. During a 16-second rollout sample the eight GPUs averaged 34.29% SM activity and transferred 5.85 GB/s in and 7.53 GB/s out over PCIe combined. The container averaged 10.96 occupied CPU cores during a separate eight-second sample, with zero CPU quota throttling. Those intervals cover generation.

For a fresh multi-socket trial, the pinned Torch launcher accepts `torchrun --numa-binding=node` before the regular distributed arguments. Install `numactl` in the trainer image and verify the local PCI device and CPU affinity for each rank on each host. Bind before model initialization so newly allocated CPU parameters, optimizer state and retained KV are first touched near their GPU. In the live single-host investigation, CPU affinity changed on all eight ranks at 158,237 observed actions, preserving specialized thread affinities. No explicit page migration was requested. A later sample placed 5.08% of anonymous memory remotely. That interval cannot measure the full effect of binding from process startup.

The on-demand trial ended during native generation. The eight replicas had produced 296,171 action tokens and 2,986 native worker calls through their last completed generation waves in 874.84 s, or 338.54 rollout actions/s. Prefix reuse reached 93.91% with 4.80 TB of cumulative KV copied to host memory. At the failure, rank 4 requested 5.24 GiB with 4.68 GiB free. The collective error preserved the phase and allocator details. It omitted the allocating operation. Scoring and AdamW had not started. The preceding TP2 trial produced 30,707 actions in 102.35 s through its last mirrored wave and ended after a transient SSH status error triggered teardown. The retry corrected that controller behavior. Both instances were released by 12:54:03 pm PST.

Commit `dc3f9bc` retries a memory allocation failure during independent Gemma prefill once, before sampling. It discards reusable KV and old decode graphs, then computes fresh prefill in chunks of at most 128 tokens. A subsequent failure propagates. TP participants propagate an allocation failure immediately because their peers may already be inside a collective. The qualification trace also records the operation and input sizes for failures elsewhere in generation. On an RTX 4090, both reduced Gemma variants matched the reference's sampled tokens at temperature 0.8 after a deliberately oversized prefill request raised a real CUDA allocator error. The 23-check focused panel passed. Released 31B performance and long-rollout recovery still require a full run on the candidate.

The fastest complete 31B update remains 1,896.60 s on four B200s. The 417.68 s target and the three-update physical multi-host qualification remain open. For 12B the best complete measurement remains 238.46 s on four H200 NVLs. Two physical H200 hosts reached 2,503 rollout actions/s and returned to SFT during scoring. Both Japan trials cost an estimated $19.68 including disk and transfer. At closeout the optimization campaign estimate was $157.21 of $200, with zero active RL-owned rentals.

### Cache BF16 parameters between packed GRPO scoring rounds

On ZeRO-3, `score_weight_cache_bytes` sets a per-GPU budget for unchanged BF16 parameters during one scoring epoch. The trainer gathers each selected parameter when its layer first needs it and retains that view across backward rounds. The optimizer receives partitioned parameters before AdamW. The cache is released before the next rollout and on scoring failure. GPU preflight includes the selected budget. Omitting the option preserves the existing scoring schedule.

For example, pass `--score-weight-cache-bytes 34359738368` to the packed qualification fixture to budget up to 32 GiB per GPU. Choose the budget after measuring the existing scoring peak at the intended pack length. Activation and transient collective allocations still need room on each GPU.

A single-GPU reduced Gemma check used checkpointed sliding and global layers, tied embeddings, two AdamW updates and four backward rounds per update. Each cached epoch gathered 1,215,232 BF16 elements. The baseline gathered 7,324,160 and 4,860,928 elements. The losses and FP32 master weights matched exactly after both updates. Released 31B multi-host update timing for this option is open.


## Gemma 31B rollout on four private-network H200 hosts

Four on-demand VMs each ran one H200 SXM, a colocated BF16 vLLM replica and one ZeRO-3 rank. Warm 64 MiB NCCL all-reduces over private Ethernet took 91.7–94.6 ms. The normal trainer loaded the pinned released IT initializer and ran the established 32 × 8 EnvScaler draw. Allocating all eight samples of each prompt to the same serving replica and allowing 24 active episodes per GPU raised prompt-cache reuse from 22.48% to 95.13%. The measured interval from 25,000 to 100,000 returned actions fell from 217.57 to 41.60 seconds. Time from trainer readiness through 100,000 actions fell from 426.07 to 163.85 seconds.

The complete rollout produced 485,493 actions with 3,467 native tool calls, 256 closed sessions and 20 mixed-reward groups. Rollout and planning took 553.91 seconds, or 876.48 actions/s, exceeding the 417.68-second full-update target before scoring. The trainer assigned 1,257,091 transcript positions to 12 packed scoring rounds. The first backward exhausted device memory. Rank zero requested 22.46 GiB with 22.37 GiB free. This run produced zero Adam updates. Full-update throughput and MFU on four physical hosts are open. [Machine-readable measurements](envscaler-throughput.json)

The Gemma policy objective now limits each FP32 vocabulary tile to 256 MiB and recomputes its token losses during backward. Ordinary policy updates apply the change to both packed and dense Gemma scoring. The H200 control used the released tied projection with 23,000 selected positions, a 262,144-token vocabulary, soft cap 30 and temperature 0.8. Peak memory fell from 103.96 to 59.04 GiB. All loss values, hidden-state gradients and weight gradients were byte-identical. With a 69.90 GiB allocator limit the repaired head passed and the original head exhausted memory. The eight-host test below subsequently exercised the repaired head in a complete update.

## Multi-host rollout and scoring qualification

For Llama 70B, `tensor_parallel_envscaler` accepts a host-local `rollout_tensor_parallel_size`. The native decoder partitions query, key, value, attention output and MLP projections. A four-rank Gloo test used two replicas with the released 64-query-head, eight-KV-head geometry. Logits, KV state and greedy tokens matched the unsharded reference across both live policy versions on the reduced model.

For GPT-OSS, `expert_parallel_envscaler` accepts `rollout_expert_parallel_size`. This width must divide the GPU count on each host. The trainer reconstructs contiguous expert shards for each replica when the live policy changes. Routing reductions during decoding stay in the replica group. Two independent CPU replicas matched the upstream grouped matrix multiplication for 32- and 128-expert layouts with distinct inputs and fresh weights. The qualification launch uses a replicated policy when a complete GPT-OSS 20B BF16 replica fits on one GPU. Larger-model GPU optimizer timings remain open.

For paged Gemma, `rollout_pipeline_weight_sync: true` overlaps staging the next ZeRO weight chunk with its predecessor’s acknowledged HTTP transfer to vLLM. Each buffer is sized for the largest chunk assigned to its slot. Switching slots creates a fresh CUDA IPC reference for the pinned vLLM importer. A separate CUDA process using that importer verified 13 tensor payloads in each of nine changed policies, including an integer buffer and a tied parameter. This local fixture measured correctness. The 31B transfer time on a new fleet remains open.

`compile_policy_loss: true` uses compiled FP32 normalization and chosen-token lookup after the model’s own logit transforms. With 640 BF16 action rows on an RTX 4090, alternating eight warm forward/backward measurements per method gave these medians. Both measurements include the clipped GRPO objective and its nonuniform upstream gradients. The decoder, tool calls, vocabulary projection and optimizer are outside the timing interval.

| Released vocabulary | Eager | Compiled | Loss and backward speedup | Eager / compiled incremental peak |
| --- | ---: | ---: | ---: | ---: |
| Gemma 31B, 262,144 entries | 17.91 ms | 5.65 ms | 3.17× | 1,216 / 704 MiB |
| GPT-OSS 20B and 120B, 201,088 entries | 9.03 ms | 2.45 ms | 3.68× | 1,473 / 491 MiB |
| Llama 70B, 128,256 entries | 5.76 ms | 1.74 ms | 3.31× | 939 / 313 MiB |

Across those widths, maximum absolute chosen-action log-probability error was 1.91e-6 and maximum absolute BF16 logit-gradient error was 4.77e-7. An earlier released 31B forward/backward on 4,096 transcript positions and 2,048 actions took 1.441 s eager and 1.431 s compiled. The full 31B acceptance remains three genuine 256-episode updates, each within 417.68 s. The historical best complete 31B update was 1,896.60 s on four B200s. End-to-end released-model GRPO throughput remains unmeasured for GPT-OSS 20B, GPT-OSS 120B and Llama 70B.

### Assigning complete prompt groups as serving replicas become available

The four-H200 31B serving counters put the gap between each replica’s last generated token and the last replica’s final token at 36–54 s, 0 s, 55–72 s and 17–34 s respectively. Poll intervals bound these values. The mean gap across the four replicas was 27–40 s. Over the trial the servers reported zero KV preemptions.

For a paired timing, `--dynamic-groups` enables `rollout_dynamic_groups: true` on the paged backend. Each serving replica claims a complete prompt group only when a local session slot opens. The siblings stay on that GPU, with the original per-episode sampling seeds, worker reset seeds and global order for GRPO. Rank zero checks complete, unique coverage before scoring. The benchmark records the completed rollout and per-replica weight refresh, generation time, episode count and fresh prefill positions before backward starts.

Controls on four and seven local Gloo ranks each compared two schedules on 32 prompts × eight samples using the pinned 31B tokenizer and eight native worker processes. Fixed scripted Gemma tool calls produced identical transcript digests, action masks and rewards. Every schedule recorded 256 resets, native steps and closes. A seven-rank two-turn check also preserved every masked observation and the native terminal rewards. Each schedule completed 512 tool steps and 256 terminal rewards with the same reward sum of 16.0608. The fixed schedule remains the default while a released-model GPU comparison is outstanding.

The qualification verifier reports both the retained wall-time threshold and the cohort dollar ceiling at the fleet price supplied with `--hourly`. For the measured four-B200 31B update, it reproduced 1,896.60 s and $17.23 against $3.79489 per update. A $38.10451/hour configuration has 358.53 s per update to reach the same dollar ceiling. The 417.68 s historical performance target stays independently visible in the receipt.

### Starting ZeRO-3 from a checkpoint present on every host

When each host already has the full initializer at the same recipe path, set `model.replicated_initializer: true`. Host leaders hash their local files concurrently and compare them to the run contract. Each rank reads the contiguous BF16 slice for its own ZeRO partition. This avoids broadcasting temporary constructor values and gathering and broadcasting the full weights during first-stage initialization. Following stages can still read their portable parent from rank zero alone. The stage report records elapsed time for model construction and loading.

Three local Gloo ranks used the pinned DeepSpeed ZeRO-3 loader on reduced Apertus, Gemma 12B/31B, Llama and GPT-OSS configurations. The tests checked every gathered tensor and the reference logits exactly, checked tied embeddings and partition padding, and detected a changed third-host initializer before constructing the model. They disallowed DeepSpeed weight broadcasts and gathers during replicated loading. The earlier four-H200 trials took 452–475 seconds from trainer start to readiness, including other startup work. The eight-host released-model timing below used the replicated initializer.

## Gemma 31B on eight private-Ethernet H200 hosts

One full 32×8 GRPO update from the verified released initializer completed in **1,523.02 s**, with 563,164 sampled action tokens, 3,356 worker tool calls, 256 closed sessions, 23 mixed-reward groups and a gradient norm of 23.286. End-to-end throughput was **369.77 action tokens/s** and parameter MFU was **3.18%**. All eight hosts used resident BF16 rollout weights. The first backward passed the 23,332-action vocabulary-head case. [Machine-readable results](envscaler-throughput.json)

| Phase | Wall time | Work and throughput |
| --- | ---: | --- |
| Rollout and planning | 517.31 s | 563,164 action tokens, 1,088.64/s |
| Scoring, including backward | 998.25 s | 1,521,211 scored positions, 1,523.88/s |
| AdamW | 7.09 s | One update across eight physical hosts |

The historical wall target was 417.68 s. At the actual fleet price of $43.46/h, the $3.795/update target required 314.32 s. This update cost $18.39. At this single observed pace, 64 updates project to **27.08 h and $1,176.83** before initialization, evaluation, checkpoint writes and export. The trial stopped after its first update. The three-update speed qualification remains open.

Peak sampled device use across serving and training was 125.20 GiB. The trainer separately reported 112.79 GiB peak allocation. Round times on rank zero were 220.7, 140.4, 138.5, 135.6, 123.1, 121.7, 118.3 s. The first round included the initial scoring weight gather. Scoring on subsequent rounds continued to exchange full-model gradients over sockets. The optional BF16 exchange with FP32 shard-owner summation has reduced-model CPU evidence. Its physical speed is unmeasured.

## Complete Gemma 12B and 31B GRPO updates

Both receipts used 32 prompts, eight samples per prompt and BF16. These were separate draws from the released students on different hardware. The 12B run used the gathered native decoder on one four-H200 NVL host. The 31B run used resident vLLM replicas on eight single-H200 SXM hosts with NCCL sockets. Each row is one complete update. The second 12B rollout exceeded device memory.

| Metric | Gemma 12B | Gemma 31B |
| --- | ---: | ---: |
| Generated action tokens | 263,023 | 563,164 |
| Prompt groups with reward variation | 6 of 32 | 23 of 32 |
| Transcript positions scored | 288,572 | 1,521,211 |
| Rollout | 195.09 s | 517.31 s including planning |
| Scoring and backward | 38.73 s | 998.25 s |
| AdamW | 3.14 s | 7.09 s |
| Complete update | 238.46 s | 1,523.02 s |
| End-to-end actions/s | 1,103.02 | 369.77 |
| End-to-end parameter MFU | 6.45% | 3.18% |

The trainer scores trajectories with nonzero group-relative advantages. The 31B draw generated 2.14× as many action tokens and supplied 5.27× as many positions for scoring. Scoring accounts for 959.52 s of the 1,284.57 s gap. Each 31B rank transmitted a median of approximately 822 GB from scoring through Adam, including gradient and weight traffic. The 31B run had 54 scoring packs and seven synchronized backward rounds. The separate two-host 12B measurement of 2,503 actions/s ended before Adam and measures only partial rollout. The 31B wall-time ceiling is 417.68 s. At the measured eight-host price the dollar ceiling requires 314.32 s.

### Bounded gradient accumulation and paired rollout scheduling

The ZeRO scorer can hold selected original BF16 gradients in FP32 CPU accumulators across scoring rounds. On the last round it sends tiled FP32 sums to the existing shard owners. Remaining tensors use the existing BF16 exchange with FP32 owner summation. The scoring packs, signed advantages, action masks, global normalization, clipping and Adam schedule are preserved. The new stage option `rl_host_gradient_cache_bytes` is per rank and requires `rl_gradient_reduction: bf16_exchange_fp32_sum`. Preflight includes the host cache on every local rank, and a collective check requires the cache to be drained before Adam.

For the released 31B layout and the same seven-round draw, a 56 GiB per-rank budget changes the logical remote gradient payload from 752.08 to 244.58 GB per rank. Those figures exclude weight gathers, protocol overhead and host-device copies. Eight CPU/Gloo ranks executed three successive 32×8 updates in each reduced Gemma geometry. The worst full-tensor relative L2 difference across gradients, master updates, both moments and BF16 weights was 5.17×10⁻⁷. All sampled old-policy log probabilities matched. A CUDA full-update speed measurement is pending. [Recipe and payload calculation](../outputs/rl-tool-fix/ops/multinode-31b/firm-cohort-extension/host-gradient-cache/qualification.json)

Paged rollout can now claim two siblings at a time using `rollout_dynamic_groups: true` and `rollout_group_shard_size: 2`. This allows idle replicas to take more work while each prompt retains eight globally ordered samples. A fixed-action control through two isolated, pinned EnvScaler workers matched all 256 transcripts, action masks and rewards with the reference. Each schedule completed 512 tool calls and 256 closes. The full CPU suite passed 416 tests with 102 skips. This change has no released-policy GPU timing yet. [Paired native-worker result](../outputs/rl-tool-fix/ops/multinode-31b/firm-cohort-extension/host-gradient-cache/paired-native.json)
