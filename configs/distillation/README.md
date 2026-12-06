# Distillation runs for organizer review

Six student configs specify 17 final SFT endpoints. Each endpoint starts one 16-update EnvScaler GRPO continuation with an eight-update midpoint. Four Gemma controls retain their released weights. Stage and branch checkpoints are also retained for contestant submissions. [Shared settings](common.yaml) · [Config hashes](SHA256SUMS) · [Distillation recipes tab](https://docs.google.com/document/d/1xT5XHQYY7bfC-QCib2RD2SYUXNV_FuLF92ybmG5-T38/edit?tab=t.lap6uczhjvso)

| Student | SFT curriculum | Portable SFT checkpoints |
|---|---|---|
| [Apertus 1.5 8B](apertus-1.5-8b.yaml) | Three independent Large mixtures with 50M, 100M or 250M each of math, reasoning, agentic and IF | 200M, 400M and 1B, each from its own run |
| [Gemma 4 31B IT](gemma-4-31b-it.yaml) | Same three independent Large mixtures | 200M, 400M and 1B |
| [Gemma 4 12B IT](gemma-4-12b-it.yaml) | Shared parent with 250M each of Large IF, Large agentic, Large math and Muse reasoning. Separate 100M finishes from Ergo IF, Ergo reasoning, Maverick IF and Maverick reasoning. | Shared 1B parent, about 1.05B and exactly 1.1B per branch |
| Gemma 4 12B IT | Shared parent with 250M each of Beam math, Beam reasoning, Inkling IF and Inkling agentic. Same four finishes. | Shared 1B parent, about 1.05B and exactly 1.1B per branch |
| [GPT-OSS 20B](gpt-oss-20b.yaml) | Beam math → Ergo IF → Large agentic | 100M, 196,227,146, 296,227,146 |
| [GPT-OSS 120B](gpt-oss-120b.yaml) | Inkling agentic → Muse reasoning → Maverick IF | 100M, 200M, 300M |
| [Llama 3.1 70B Instruct](llama-3.1-70b-instruct.yaml) | Inkling IF → Large math → Beam reasoning | 100M, 200M, 300M |
| Gemma 31B and 12B controls | Untouched IT and pretrained releases | Four controls |

The Gemma 12B branch midpoint is the first completed optimizer update that reaches 50M supervised tokens in the 100M finish. The midpoint preserves the running optimizer and LR schedule. Each of the eight lineages can be inspected at three points. Sharing each parent across four branches yields **18 unique Gemma 12B SFT checkpoints**. The full cohort yields **33 distinct SFT checkpoints, 34 RL checkpoints and four controls**. RL starts at the final SFT endpoint of each run.

## Pool construction and capacity

Each stage selects a teacher and capability. Include every relevant verified dataset from the pinned handoff, including supplemental verified EnvScaler, EnvScaler-SFT and WebShop distillation data for the corresponding teachers. Both GPT agentic stages use the full teacher pool. An unclassified new dataset is surfaced for classification. Within a pool, weight each dataset by its unique eligible supervised tokens after student-specific rendering, held-out exclusions, content review and context checks. Use deterministic largest-remainder rounding to assign integer quotas. Keep the approved teacher and the original source and grading provenance for every row. [Inventory and per-dataset gaps](pool-audit.json)

Use each agentic dataset's shuffled unique rows once before repeating any of its rows. Stop partway through the second pass when the token target is met. Two passes means at most two exposures of any accepted row in that run. Math, reasoning and IF use at most one pass. Replay keeps input context, role masks and accepted reasoning. Only a dataset's terminal draw may need fewer supervised positions to hit its exact budget. The trainer keeps the final supervised positions from that draw. Size comparisons use nested source prefixes within the student. Students can train on the same eligible examples and prompt families. Each student counts supervised tokens with its own tokenizer and loss mask.

The following are **collection-token counts** from the December 3, 19:36 Central handoff. Each student renders and counts the shared examples independently. The audit lists capacities and proportional gaps for every underlying dataset. Both 100M GPT agentic stages fit under the cap at these counts. GPT-OSS 20B remains held until the three rendered stages are bound, including its frozen Ergo IF slice. [Immutable handoff](../../outputs/distillation-dataset-prep-3IFMaU/launch-prep.MKGFrSl1/bulk-collection-v1/handoff-checkpoints/1796348623211642301/verified-handoff.json) · [Ergo selection receipt](../../outputs/fullweight-sft-dec03/source-receipt.json)

| Pool | Unique | Allowed passes | Maximum exposure | Gap at 250M |
|---|---:|---:|---:|---:|
| Large agentic | 54,536,749 | 2 | 109,073,498 | 140,926,502 |
| Inkling agentic | 63,973,772 | 2 | 127,947,544 | 122,052,456 |
| Inkling IF | 232,466,773 | 1 | 232,466,773 | 17,533,227 |

Maverick reasoning has 84,071,044 collection tokens, leaving 15,928,956 at the 100M one-pass target. With cross-student reuse, the verified Large IF supply of 255,529,079 collection tokens covers the largest single-lineage target of 250M in collection units. Ergo and Maverick also cover their 100M IF targets in collection units. Inkling IF is 17,533,227 collection tokens below its largest 250M target. Each training decision uses the student-rendered counts. Report rendered gaps before changing a pool, its exclusions or its repeat cap.

## Binding native version-2 SFT configs

On rented nodes, pull the stage inputs from pinned private Hugging Face dataset revisions when available. Verify their manifest and per-shard checksums against the frozen handoff. Student-rendered Parquet can be staged in a private organizer dataset for direct download. Keep the input datasets separate from contestant checkpoint repositories.

The GPT-OSS 20B Ergo IF stage uses the complete frozen Harmony slice in one pass. Its 96,227,146 supervised tokens require 56 updates, with fresh warmup over the first two. Beam math and Large agentic retain their 100M targets.

Use the pinned released student and tokenizer in each YAML. Llama starts from Instruct. GPT-OSS uses the official release converted to BF16, the Harmony template and its learned attention sinks. All stages use full weights, BF16 AdamW at peak LR 1e-5, gradient clipping at 1, weight decay 0, single-node ZeRO-3, packed FlexAttention/FA4 and fused supervised loss. Each 100M stage inherits portable weights and starts a fresh optimizer with 3% warmup and cosine cooldown. Each update targets 2,097,152 non-padding input tokens globally. The pack limit is 65,536. [Model coverage](../../docs/fa4-sft.md) · [OLMo 3 SFT batch settings, p. 103](https://www.datocms-assets.com/64837/1765558567-olmo_3_technical_report-4.pdf#page=103)

Llama uses eight-way Ulysses sequence parallelism, BF16 packed FlexAttention/FA4, fused supervised loss and ZeRO-3 communication overlap. The training context is 65,536 tokens. Best-fit packing targets 40,960 tokens, or 5,120 per rank. Longer rows retain their complete context and occupy a pack individually. The 63,133-token math row pads to 63,136 and uses 7,892 positions per rank. Activation checkpointing is disabled. For those longer packs, the fused SwiGLU operation keeps its two saved inputs in pinned host RAM for backward. The fresh optimizer and schedule start at each stage boundary. The B200 performance target is 50% useful MFU across the eight GPUs. The trainer reports per-update useful MFU and stage wall-clock MFU including export. The eight-rank CPU regression exercises the exchanges, masks, gradients and optimizer update. GPU throughput and peak memory remain unmeasured for this configuration. [Pinned private native recipe](https://huggingface.co/datasets/d0rb/distillation-sft-inputs-77d3be87/blob/6be23212a1fee647f150c72487059954d95f991c/recipes/llama.throughput.v2.yaml)

The binder takes an initialization identity, local BF16 checkpoint, optional tokenizer and consecutive stage names. A continuation uses the preceding portable export as `run_id/previous_stage_name`. A Gemma branch binds the corresponding shared parent. Stage-end exports live at `<run>/<stage>/`. Intermediate exports live at `<run>/intermediate-checkpoints/<stage>/step-NNNNNN/`.

For each stage, the binding maps its teacher/capability keys to every verified source domain in the handoff. Each domain specifies a rendered frozen dataset `path`, `approved_recipe_sha256` and the SHA-256 of its `dataset.json` as `manifest_sha256`. Supply the complete eligible per-source inventories so the binder can measure the proportions. Each dataset manifest includes `distillation_origin: {source: teacher/domain, handoff_sha256: ...}`. Bind empty eligible inventories explicitly and retain their exclusions. A newer handoff can be supplied with the binding's `handoff` and `handoff_sha256`. Paths in the binding are relative to the binding file or absolute.

Freeze receipts must bind the checksummed input shards, held-out exclusions, selected request and prompt-family IDs, original teacher/source and grading provenance, render template and tokenizer revision, accepted reasoning, mask boundaries and over-context rows/tokens. The binder verifies manifest and shard checksums, student tokenizer files, unique request IDs, label counts, exact exposure and update widths. Record row draws, unique rows, supervised and packed input tokens, stage milestones, gaps and hashes with the run. The portable checkpoint at stage completion is also the initialization for the next stage. The local commands below only produce a capacity report or recipe.

```sh
.venv/bin/python scripts/audit_distillation_pools.py
.venv/bin/python scripts/bind_distillation_sft.py configs/distillation/llama-3.1-70b-instruct.yaml \
  llama-3.1-70b-instruct-curriculum /path/to/reviewed-freeze.yaml /scratch/llama-sft.v2.yaml
```

## EnvScaler RL

Use the shared native v2 EnvScaler recipe for all 17 continuations. Bind `model.checkpoint` to that run's final portable SFT export and resolve the partition paths on the node. GRPO uses 32 prompt groups × 8 samples, one update epoch and 16 updates, with checkpoints at updates 8 and 16. Retain portable weights at updates 32 and 64 of the same optimizer trajectory. The qualified 1,700-scenario RL set supplies all 2,048 prompt draws. Exactly 348 scenarios occur twice. The remaining 1,352 occur once. Each continuation generates 16,384 rollouts. The 299 evaluation scenarios use their own worker and native checklist graders. The 500 original distillation scenarios and the separate EnvScaler-SFT source have disjoint task IDs and environments from RL and evaluation. [RL config](rl/envscaler.yaml) · [Qualified dataset and reward controls](../../outputs/envscaler-webshop-v1/HANDOFF.md)

Use the qualified EnvScaler worker from revision `96d6368e600d6e2548e6072f399ca7a7be8250c8` with the RL and evaluation bundles on their respective ports. The native recipe checks both partition file hashes and worker identities. Its 16,384-token context, 24-turn cap and 1,024-token generation cap come from the qualified reference. Every initial train and evaluation prompt fit all student templates with the full 1,024-token generation allowance. The largest initial prompt used 6,317 tokens on Gemma, 6,127 on Apertus, 5,976 on Llama and 4,664 with GPT-OSS Harmony. The Gemma runtime report gives native-reward, truncation and optimizer results from bounded full-weight continuations. The full 64-update runs and held-out evaluation have their own qualification scope. [Per-student context audit](rl/context-audit.json)

Gemma ZeRO-3 streams the released text backbone. Packed SFT probes the 256-wide sliding and 512-wide global layers separately. The runtime report records the backend, restart and export checks, measured context, and EnvScaler results for each size. [Runtime coverage](../../docs/fa4-sft.md) · [ZeRO-3 loader](../../genealogy_artifacts/posttrain_weights.py)

## Contestant checkpoints

Scoring splits and the mapping from public IDs to training runs stay organizer-only. All 33 retained SFT exports, 34 RL exports and four pinned controls are intended for contestant downloads. Publish each Apache-licensed checkpoint under a separate random ID in `henryac`. The organizer confirmed a temporary public-release arrangement for the three Llama SFT stage checkpoints in the bound 70B curriculum. Each uses an opaque ID and the same generic LICENSE. The organizer retains the governing Llama license, publication time, and rename deadline in the private registry and will change the names and license. The exception is scoped to the full recipe SHA-256 and those three stages in the shared config. Other Llama runs use private staging. [Meta’s standard redistribution terms](https://www.llama.com/llama3_1/license/)

The production command selects the trainer from the bound recipe and starts a separate upload process on a trusted host. The Llama recipe partitions its 80 decoder layers across four GPUs. With a rented trainer and shared organizer storage, run the uploader independently on the trusted host using the same bound recipe, the shared output and the `run --watch` mode. The rented trainer can run the native `posttrain` module directly with the weights-only recipe. SFT writes portable weights at each requested milestone and stage end. Training proceeds while the uploader publishes the preceding export. An interrupted SFT stage replays from its beginning with a fresh optimizer. Between updates in a running stage, AdamW retains its moments. Keep the original exports and private registry on organizer storage and allow one additional checkpoint on uploader scratch.

```sh
.venv/bin/python -m genealogy_artifacts.checkpoint_hub \
  --registry "$PRIVATE_CHECKPOINT_REGISTRY" --scratch "$NODE_SCRATCH" \
  train --recipe "$BOUND_RECIPE" --run "$TRAINER_OUTPUT" --gpus "$GPU_COUNT"
```

Pass trainer settings through `--optimizer-placement` and `--sft-cache` as applicable. Use `--resume` for trainer recovery. To retry uploads independently, use `run --recipe "$BOUND_RECIPE" --run "$TRAINER_OUTPUT"` instead of the `train` arguments. For each released Gemma control, use `control --student <student.yaml> --control <pinned-model-id> --snapshot <local-snapshot>` in place of the `train` arguments. The publisher checks each control shard against the pinned upstream Hub revision. It verifies trained exports against their committed fingerprint and initializer tensor schema. It rebuilds the safetensors headers and uploads only the resulting weights, plus the identical generic LICENSE in every repo. Required tensor names, shapes, and dtypes remain readable. Private trainer metadata, filesystem paths, tokenizers, model cards, split assignments, recipes and answer keys stay off the Hub. Hugging Face supplies the repository owner, timestamps, sizes and default Git attributes. Architecture and ordering can still be inferred from the weights and upload times.

A public checkpoint has one neutral payload commit. The publisher checks the commit history, file inventory, and digests. For the three named Llama stage exports it opens the empty opaque repository after hashing the sanitized files locally, then makes one atomic payload commit under public storage. It verifies the signed-out inventory and a weight download for each public release. Keep the private registry across restarts to reuse each checkpoint ID. Consumers can enumerate the `weights-*.safetensors` shards and read them with `safetensors`. Running inference also requires the compatible model definition and tokenizer.
