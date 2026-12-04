# EnvScaler RL qualification

The production unit is one 256-episode GRPO update. The approved recipe draws 32 prompts and samples eight episodes per prompt, allows 24 native tool turns, limits each response to 1,024 tokens, and uses a 16,384-token context. One endpoint receives 64 updates, or 16,384 episodes. The rollout length and the amount of policy scoring depend on the sampled trajectories and rewards.

Per-update counts and memory are available in the measurement file. [Machine-readable results](envscaler-throughput.json)

Each student must complete three consecutive live updates with at least 20% time headroom against its size-weighted production budget. Each update must complete 256 native resets and closes, execute tool steps, include a group with reward variance and produce a finite positive gradient norm. The fixture checks the task and worker fingerprints.

## Model-specific RL targets

The production plan allocates $4,000 to 16 RL continuations across five students, each with 64 updates. The 20% margin puts the projected cost of those updates at $3,200. The 4-H200 price is $22.13/hour including qualification disk. The 8-H200 planning price is $40.87/hour. Initialization, exports, transfers and the 299-task held-out evaluation have separate overhead allowances.

| Student | RL runs | H200s | Size-based time relative to Apertus on this node | Budget s/update | 20%-under ceiling s/update | Hours / 64 updates at ceiling | Cost / 64 at ceiling | Cost for all listed runs at ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apertus 1.5 8B | 3 | 4 | 1.00× | 273.27 | 218.62 | 3.89 h | $86.01 | $258.03 |
| Gemma 4 12B IT | 8 | 4 | 1.50× | 409.91 | 327.93 | 5.83 h | $129.02 | $1,032.13 |
| Gemma 4 31B IT | 3 | 4 | 3.875× | 1,058.93 | 847.15 | 15.06 h | $333.29 | $999.87 |
| GPT-OSS 20B | 1 | 4 | 2.50× | 683.18 | 546.55 | 9.72 h | $215.03 | $215.03 |
| Llama 3.1 70B | 1 | 8 | 4.375× | 1,195.57 | 956.45 | 17.00 h | $694.94 | $694.94 |

For dense models, the speed comparison uses nominal parameter count at matched token work. The budget weights also account for GPU count and node price. The Llama planning row assumes ideal doubling from four to eight H200s. GPT-OSS uses its nominal size for the spending allocation. The pinned GPT-OSS 20B text geometry contains 20.915B parameters. Counting all shared text parameters and four of 32 expert slices per layer gives 4.187B for the reported parameter-FLOP estimate. The timing gate uses full native updates. Multiply the observed Apertus time by the applicable size ratio for a same-work speed reference. Natural episode lengths, prefill tokens, generated tokens and scored tokens can differ substantially by student. The earlier 571.8-second figure came from splitting a six-model cost allocation evenly by update time. GPT-OSS 120B is deferred.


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

Apertus generated 482,325 action tokens and completed 768 native resets and closes. The worker returned from eight calls to `reserve_bed`, with six on update 2 and two on update 3. The dedicated paired reservation probe verifies the resulting tool state. Gradient norms were 0.0916, 0.3641 and 0.1944. Update 3 completed after fixing the DeepSpeed timer capture error and exceeded the economic ceiling by 99.7 seconds. The last generation wave finished 168.6 seconds later on the slowest rank than on the fastest. In that rank's long-context waves, batches of nine or ten trajectories took 11.6–12.0 seconds for 55–150 decode steps. Smaller waves of seven below the previous fixed prefix-offload threshold took 1.0–2.6 seconds for 43–150 steps.

With 64 episodes per GPU, four pinned workers accepted the initial native sessions and all four GPUs generated the first wave. The next wave exhausted H200 memory before the first optimizer update. Rank 0 had 135.0 GiB allocated by Torch, with 2.41 GiB free for a 2.54 GiB allocation. The 32-episode-per-GPU qualification preserves the same global 256-episode update and context limits.

A second 32-row trial spread four samples from each prompt to each of two replicas and kept prefixes on GPU when memory permitted. Its first update took **355.0 s** with 162,883 generated tokens, 517 rollout tokens/s, 459 end-to-end tokens/s, 82.0 GiB peak, 2.16% end-to-end MFU and 14.80% scoring MFU. The slowest replica finished generation 200.7 s after the fastest, with one trajectory repeatedly generating about 685 tokens. The trainer dispatched 622 tool responses before the wave finished. It completed the optimizer update with nine mixed groups and gradient norm 0.2325. Qualification stopped at that receipt.

## Readiness in the requested order

| Student | Real optimizer evidence | Three-update throughput gate |
| --- | --- | --- |
| Apertus 1.5 8B | Three successive 256-episode updates with the repaired worker and distributed AdamW | Two of three passed the 218.6 s ceiling in the 32-episode-per-GPU trial. |
| Gemma 4 12B IT | Earlier trained-SFT-export smoke passed, 16 episodes, 42 generated tokens/s | The four-H200 SXM update took 465.0 s. The optimized four-H200 NVL update took 355.9 s, 27.9 s above the 327.9 s ceiling. |
| Gemma 4 31B IT | Earlier trained-SFT-export smoke passed, 16 episodes, 63 generated tokens/s | Waiting for 12B. |
| GPT-OSS 20B | Existing Harmony and ZeRO-3 regression coverage | Waiting for Gemma 31B. |
| Llama 3.1 70B Instruct | Pinned weight access checked | Waiting for GPT-OSS 20B. A full 70B BF16 rollout replica plus training state requires a different memory layout on H200. |

The first full Gemma 12B batch on the released IT weights generated 192,613 tokens in 355.7 s (541.6 rollout tokens/s) and used 65.6 GiB/GPU. The native worker recorded 256 resets and closes and zero submitted actions. All episodes truncated, all 32 prompt groups had uniform zero reward and the trainer correctly skipped the optimizer. Three replicas finished their local rollouts in 89.8–131.9 s. The fourth took 354.8 s, with one response repeatedly reaching the 1,024-token limit. This batch supplies an inference measurement. A full-update MFU, cost per successful continuation and three-update qualification require actual optimizer updates.

On the same eight native initial prompts, the released Gemma 12B policy emitted tool-call start and end markers eight times through upstream Transformers and eight times through graph replay. Neither decoder emitted a JSON action object. The pinned tokenizer parsed five complete isolated single calls per decoder and the worker returned ten native replies. A separate qualification enables `--action-format gemma_native_or_json` on both the fixture and verifier. It accepts a complete single function call from the pinned response template and sends the function name and argument object through the same native worker endpoint. Multiple calls, truncated envelopes and surrounding prose receive the existing invalid-action feedback. The trial preserves the task manifest, native reward logic, temperature, turn limits and token budgets.

The startup probe selected FlexAttention FA4 for 256-wide sliding policy scoring and FlexAttention Triton for 512-wide global scoring. The pinned FA4 kernel rejected width 512 on SM90. A response handed to the local action parser counts as an early dispatch. The worker's HTTP step counter measures executed submissions.

A full 12B update using the native call parser completed all 256 resets and closes, submitted 1,780 native actions and reached 40 terminal outcomes, including 39 positive rewards. Twelve of the 32 groups supplied reward variance. The distributed update had gradient norm 5.76265. It generated 269,428 action tokens and scored 595,481 transcript tokens. Rollout took 370.21 s, scoring took 85.97 s and the optimizer took 5.52 s. The final generation wave finished at 153.93 s on the quickest rank and 367.90 s on the slowest. At the observed token workload, the 327.93 s budget requires 822 end-to-end generated tokens/s and 5.04% end-to-end parameter MFU. Holding scoring, optimizer and other overhead fixed gives a rollout target of 1,156 generated tokens/s. This update reached 579 and exceeded the ceiling by 137.12 s. Its 64-update projection uses one measurement. The 256-wide sliding scoring layers used FA4, and the 512-wide global scoring layers used FlexAttention Triton.

On four H200 NVLs in Louisiana, the sliced scheduler, two retained prefix batches and 32-token batched verification completed a full update in **355.87 s**, a 23.5% reduction from the earlier 465.05 s observation. Both used the same released Gemma 12B weights and native call parser. The NVL update generated 263,937 tokens, completed 1,777 native calls and closed all 256 episodes. The verifier recorded 45 terminal replies, 43 positive rewards, 12 mixed groups and a gradient norm of 4.8611. Rollout took 275.69 s, scoring 76.23 s for 586,617 transcript tokens, and AdamW 3.59 s. The four replicas spent 201.2, 142.2, 275.3 and 146.5 s in rollout. The verifier stopped after the first timing miss. The remaining gap is 27.94 s, or a further 7.9% reduction. At this workload the target is 805 end-to-end generated tokens/s. Holding the other phases fixed gives a rollout target of 1,065 tokens/s.

The NVL run cost $19.25694 per node-hour including disk. Its estimated cost across eight 64-update 12B continuations is $974.64 at this observed rate, excluding initialization, checkpointing, transfer and evaluation. Its MFU denominator uses 835.5 dense BF16 TFLOP/s per GPU. NVIDIA specifies 1,671 TFLOP/s with sparsity. Packed scoring selected FA4 for sliding head dimension 256 and FlexAttention Triton for global head dimension 512. [NVIDIA H200 specifications](https://www.nvidia.com/en-eu/data-center/h200/)

A second H200 trial used native Gemma tool replies, opened 64 sessions per rank and decoded up to 32 at a time. The last four-rank trace at 10:19:55 UTC recorded 136,943 generated tokens, 945 worker calls and three terminal replies. The rental reached its authorized runtime limit during rollout. This trial has zero completed optimizer updates. Interleaving the 32-row waves also displaced the preceding turn’s prefix cache. On rank 0 the third wave took 6.0 s for 51 decode steps. The preceding trial’s second wave, with prefix reuse, took 3.5 s for 78 steps. The two trials sampled different continuations.

The optional `--response-quantum 256` gives ready episodes decode slots while another action is still generating. A tool sees the assembled response exactly once, at EOS, its original token limit or its remaining context limit. Regression checks covered partial responses, intervening observations, trajectory ordering, masks and both attention geometries after a cache wrap. When a tool reply is outstanding, the sliced scheduler can start a different episode’s next decode batch. A regression test held a native reply through the next decode and checked that both success and a decoder exception drained the outstanding call before session closure. Twelve pipeline and response-slicing checks passed. A released-size timing result is required to select this scheduler. In the native 12B update, 28 long responses used prompt lookup for 24,248 tokens. Those verifications occupied 157.2 s on the slowest rank. The optional `--lookup-backend batched --lookup-tokens 32` verifies proposed tokens together against the current BF16 policy. Local regression checks cover accepted drafts, rejected drafts, EOS, the response cap and cache rollback for both Gemma sizes.

GPT-OSS 120B is deferred. The earlier Gemma smokes have different turn and token caps from this gate. The project has a separate report on Gemma SFT and trained-export RL. [Gemma qualification](fa4-sft.md)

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
