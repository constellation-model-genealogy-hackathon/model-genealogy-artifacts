# Apertus model genealogy artifacts

Private organizer repository for synthetic data, full-weight and LoRA hard
distillation, and blind Hugging Face text exports. `configs/cohort-v1.yaml`
drives the cohort workflow. [Review the proposed cohort](COHORT_REVIEW.md).

## Staged post-training recipes

[The example recipe](configs/posttrain.example.yaml) defines an ordered list of
SFT and grouped RL stages. Every stage starts from the previous stage's
weights and creates a new optimizer and schedule. Configure mixtures as
fractions summing to 1. SFT allocates example exposures by these fractions.
RL allocates prompt groups and samples the configured number of completions
per group. The report records the realized per-source exposures and token
counts. Each source is sampled without replacement within a pass and
reshuffled before the next pass. The `stage_dataset_quotas` launch event
reports per-source draws, full epochs, and rows in the partial pass. It also
reports draws remaining on resume. RL epochs count prompt draws, with
rollout quotas reported separately. A dataset's optional `num_samples`
asserts its exact size during `--validate` and launch.

```bash
uv sync --locked --python 3.11 --extra posttrain
uv run python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng
uv run posttrain configs/posttrain.example.yaml --validate
uv run posttrain configs/posttrain.example.yaml --out outputs/posttrain
```

Paths are relative to the recipe. Set `model.checkpoint` to a local
Hugging Face safetensors checkpoint with a chat template. Version 2 recipes
default to full fine-tuning when `model.lora` is omitted or null. Set it to
a mapping to enable LoRA. An empty mapping selects `r: 16`, `alpha: 32`,
`targets: [q_proj, v_proj]`, and `init: random`. Random initialization uses
random A and zero B. Set `init: pissa` to initialize from the top singular
components of each projection in FP32. The portable PiSSA adapter stores the
initial and trained factors. Load a staged adapter with
`genealogy_artifacts.lora.load_adapter(model, adapter_dir, checkpoint)`,
where `model` is loaded from the original checkpoint.
LoRA keeps the trainable adapter and optimizer in FP32 on a BF16 model.

To migrate a version 1 recipe, set `version: 2` and remove `model.method`.
To preserve implicit LoRA, add `lora: {}` under `model`, or keep the
existing mapping and rename its `rank` key to `r`. Use a new output directory for the migrated
recipe.

SFT JSONL accepts a `prompt` and `completion` pair or a `messages`
conversation. A `frozen` source takes
an existing frozen shard directory and its approved `approved_recipe_sha256`
with the exact tokenizer that produced the stored masks.

- `nemotron_if` uses the [NVIDIA training JSONL](https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following).
  `ifbench` uses the released IFBench test JSONL for separate evaluation.
- `dapo_math` reads [processed DAPO](https://huggingface.co/datasets/open-r1/DAPO-Math-17k-Processed)
  Parquet or JSONL. Select a training split and separate evaluation data, and
  screen for prompt overlap when using other math corpora.
- `reasoning_gym` supports `chain_sum` and `countdown` with a seed, size,
  and optional generator arguments. Use disjoint seeds for training and
  evaluation. Countdown checks the arithmetic syntax and operand counts
  before calling the upstream verifier.
- `envscaler` reads released scenario IDs from local JSON or JSONL. Start
  the loopback worker with a bundle containing `tasks.json` and
  `environments.json` keyed by environment ID. Include published
  task rows with their checklists and the corresponding published
  [environment metadata](https://huggingface.co/datasets/XXHStudyHard/EnvScaler-191-Env).
  Point `--upstream` at the [pinned EnvScaler source](https://github.com/RUC-NLPIR/EnvScaler/tree/7ab81e557c5992d62d4533e81bfec3d2ca0ae24b/interact_with_env).
  The worker
  executes scenarios in a network-disabled Docker container and
  scores the state through EnvScaler's published verifier.

```bash
uv run python -m genealogy_artifacts.envscaler_worker \
  --bundle data/envscaler-bundle --upstream data/EnvScaler/interact_with_env
```

Each RL batch uses group-normalized rewards and a clipped policy objective.
With one update epoch, the first policy forward provides the old log
probabilities without a separate scoring pass. Tool observations are
context tokens and receive zero policy-loss weight. The runner records
rollout and policy update time, truncation counts, and groups with
varying rewards. `steps` counts rollout batches even when all samples
in a batch tie. Use `rollout_backend: cached` to prefill identical prompts once
and `logprob_backend: selected` to project only supervised positions on
the supported text architectures. The reference paths are `transformers` and
`dense`.

The runner evaluates the starting weights and each completed stage on
the same evaluation cases. Add `evaluate_at: [8, 32]` to score intermediate
steps within a stage. The runner keeps the optimizer and training randomness
across these evaluations. Read the results in `report.json` and the
stage directories. Resume through the same command and output with
`--resume`. Checkpoints preserve weights, optimizer, RNG, sources, and
the next batch cursor. Stage outputs include either a local LoRA adapter
or full Hugging Face weights.

### GPT-OSS full-weight post-training

Install the pinned ZeRO-3 and verifier extras on a single CUDA node with a
CUDA toolkit, C++ compiler, and Ninja for DeepSpeed CPUAdam. The
[pinned Unsloth BF16 checkpoint](https://huggingface.co/unsloth/gpt-oss-120b-BF16/tree/e7523373bc44b42296b43202e265a1eebf2ee16f)
provides standard safetensors. NVIDIA verified bitwise equality across all
615 tensors against its BF16 export of the pinned official MXFP4 checkpoint.
[Verification record](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/gpt_oss/gpt-oss-120b.html)

```bash
uv sync --locked --python 3.11 --extra zero3 --extra posttrain --extra fa4 --extra fused-loss
uv run hf download unsloth/gpt-oss-120b-BF16 \
  --revision e7523373bc44b42296b43202e265a1eebf2ee16f \
  --local-dir /scratch/gpt-oss-120b-bf16
uv run posttrain configs/posttrain.gpt-oss-120b-zero3.yaml --backend zero3 --validate
uv run torchrun --standalone --nproc-per-node=8 -m genealogy_artifacts.posttrain \
  configs/posttrain.gpt-oss-120b-zero3.yaml --backend zero3 --out /scratch/gpt-oss-run
```

To convert a local [official MXFP4 snapshot](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a),
run `uv run posttrain-prepare-gpt-oss --source /scratch/gpt-oss-120b-mxfp4 --out /scratch/gpt-oss-120b-bf16`.
The converter records source and output SHA-256 checksums.

Set the example's checkpoint and EnvScaler dataset paths to your local copies
and start the EnvScaler worker before launch. The recipe uses 32 global prompt
groups, eight samples per group, 64 steps, and one update epoch. Text and
EnvScaler waves are capped at 32 and eight rollouts respectively. Per-GPU
training microbatches start at one. Some published EnvScaler tool lists
exceed 2,048 Harmony tokens before the task text. Check the rendered prompts
for the selected task IDs, including tool declarations, before launching.
Use IDs whose prompts fit the context or increase the recipe context and
remeasure memory. [EnvScaler environments](https://huggingface.co/datasets/XXHStudyHard/EnvScaler-191-Env)

Resume with the same command and `--resume` on the same process topology.
`resume-zero3.json` identifies the last committed checkpoint. Each completed
stage contains a portable BF16 checkpoint and its report. Resume verifies
the stage export fingerprints and reuses the original chat-template date.
The next stage initializes a fresh optimizer. The step log reports rollout throughput, worker
time, scoring and backward time, optimizer time, checkpoint time, and
per-rank memory peaks.

Plan for about 3 TB of usable host RAM and 4 TB of available scratch for the
initial 120B qualification, plus roughly 234 GB per additional retained stage
export. Check the node's cgroup memory limit, scratch availability, and
`nvidia-smi topo -m` before launch. Qualify H100 SXM/NVSwitch before H200. Run a
short text and EnvScaler smoke, including a nonzero update, fresh-process
checkpoint resume, and portable export reload. Measure one 256-rollout step at
the example's full shape before running all 64 steps. A completed full run
accounts for 16,384 training rollouts in the stage report.

### Staged full-weight SFT and hard distillation

The ZeRO-3 runner accepts the extracted Apertus v1.5 text checkpoint and BF16
GPT-OSS 20B or 120B checkpoints. Omit `model.lora` or set it to null. For a first
SFT qualification run, set `model.activation_checkpointing: true` and use the
following stage settings with approved local dataset paths.

```yaml
stages:
  - name: sft
    kind: sft
    mix: {teacher: 1.0}
    steps: 3
    batch_size: 32
    micro_batch_size: 1
    context: 2048
    lr: 0.00001
    checkpoint_every: 1
    evaluate_at: [1]
evaluations:
  heldout:
    limit: 32
    context: 2048
    batch_size: 1
```

`batch_size` is the global training example count per optimizer update.
`micro_batch_size` is the per-GPU example cap for each forward. ZeRO-3 groups
examples of similar lengths within the update and reports loss per supervised
next token across all ranks. A supervised evaluation source must be separate
from training and uses its own per-GPU batch size. The report includes its
example IDs, supervised token count, and mean teacher-forced NLL at each
evaluation point. Supervised sources are checked for overlapping prompts and
frozen prompt-family IDs across training and evaluation. Verifier evaluations
keep their existing settings and metrics.

A `kind: frozen` source uses its approved tokenizer-matched IDs and labels.
If the original pinned tokenizer assets are in a separate local directory,
set `model.tokenizer` to that path. The runner checks that the override uses
the checkpoint's token-ID mapping and special tokens. A `kind: frozen_text` source takes
`path` and `approved_recipe_sha256` and renders accepted teacher reasoning and
answers with the student tokenizer. Reasoning defaults to on. Use
`visible_reasoning: false` for an explicit final-answer-only control. The
renderer uses the reasoning channel in Apertus, GPT-OSS, and Gemma 4
templates that support it. Other templates receive the reasoning and final
answer in the assistant's text. The cache reports student-token counts.

```bash
uv run posttrain sft.yaml --prepare-sft-cache /scratch/sft-cache
uv run posttrain sft.yaml --backend zero3 --optimizer-placement hybrid \
  --sft-cache /scratch/sft-cache --validate
uv run torchrun --standalone --nproc-per-node=8 -m genealogy_artifacts.posttrain \
  sft.yaml --backend zero3 --optimizer-placement hybrid \
  --sft-cache /scratch/sft-cache --out /scratch/sft-run
```

Cache preparation takes place offline and leaves a per-row diagnostic in
`over-context.jsonl` if an example exceeds a configured context. Correct the
recipe or dataset and build a fresh cache before training. Run the training
command again with `--resume` to restore the last committed step. Match the
optimizer placement, world size, and cache from the initial run. The stage
export can be used as `model.checkpoint` in a subsequent recipe.

CPU optimizer placement is the default. Hybrid placement is available for
ZeRO-3 recipes made up of SFT stages. The 120B hybrid preflight checks eight
B200s with NVLink connectivity across ranks and 4 TB of free scratch for a new
run. It calculates host and device memory requirements from the model's
padded subgroup layout. The expected training-state footprint is about 131 GB
per GPU and 1.52 TB of host RAM. Allow additional space for activation,
communication, and resume transients. Start production qualification on a
node with about 2 TB of usable host RAM. Production-scale throughput and fit
remain to be measured.

During qualification, compare microbatch sizes with the same global batch,
seed, and sample IDs. Use the step and checkpoint timings, token rates, and
memory peaks to evaluate each run. Restore timing is logged per rank. The run
report also tracks elapsed active time through the final export and uses it
for end-to-end token rates. These rates exclude downtime and work lost before
the latest committed checkpoint. Test two
ranks before eight, verify held-out NLL and updates to an expert and attention
weights, and reload the stage export in a fresh process.

The tiny GPT-OSS CUDA fixture runs via
`POSTTRAIN_ZERO3_CUDA=2 uv run pytest -q tests/test_posttrain_zero3.py` on a
two-GPU node.

## Set up and review

```sh
uv sync --locked --python 3.11
uv run synth review
uv run synth manifest --recipe held-balanced --out data/manifests/held-balanced
```

The manifests contain reference answers. Keep them and the SQLite response store on organizer storage. Manifest preparation only reads pinned source Parquet files. The sources are GSM8K under MIT and SciQ under CC BY-NC 3.0. Preserve their attribution and use terms when handling derived data. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [SciQ](https://huggingface.co/datasets/allenai/sciq)

**Cohort generation, dataset freezing, training and export require organizer approval of the recipe SHA-256 shown in the review.** Pass that approved value through `--approved-recipe-sha256`. The proposed budget is 65,536 supervised tokens per fine-tuned model. Independent reference targets cleared that budget in source-only preflight. Joint teacher acceptance and the available token margin are pending. The first cohort reuses two teacher routes across recipes.

## Collect and freeze

```sh
uv run synth collect --manifest data/manifests/held-balanced \
  --store data/responses.sqlite --approved-recipe-sha256 "$APPROVED_SHA" \
  --live-requests "$APPROVED_REQUEST_COUNT"
uv run synth freeze --manifest data/manifests/held-balanced \
  --store data/responses.sqlite --approved-recipe-sha256 "$APPROVED_SHA" \
  --out data/frozen/held-balanced
uv run synth account data/frozen/dev-balanced data/frozen/held-balanced
```

Source recipes can use `adapter: columns` for a pinned Parquet file. Set
`columns.question` and `columns.answer` to its prompt and reference-answer
columns. Add `columns.reasoning` if the recipe needs independently authored
reasoning. Teacher-bound requests carry the prompt and format instructions;
the reference answer stays in the organizer manifest for verification.
Within a manifest, normalized question families are deduplicated across source
domains before their teacher allocations are filled.

- Use one response store for all recipes. `collect` can import a JSONL file using `--import-file`, or call the configured endpoint with a bounded `--live-requests` count. Independent targets come from the pinned sources. Collecting without the live flag issues zero teacher requests.
- Live and Batch collection keep the provider's returned reasoning and
  supervise it with the verified final answer. A distinct answer-body
  explanation is also retained. `final_only` describes the requested JSON
  body and still accepts the provider's separate reasoning channel. Truncated
  responses retain returned reasoning in their receipt and contribute zero
  tokens to the verified quota. Routes can configure reasoning effort or a
  bounded reasoning budget. Collection rejects requests that suppress the
  reasoning channel.
- Import rows specify `request_id`, `status`, `final`, `visible_reasoning`, `actual_model`, `actual_provider` and `generation`. Include `native_reasoning` for provider-returned reasoning text. The `generation` object carries `endpoint`, `provider_route` and `parameters`. Include the upstream response ID, finish reason and usage when available. Status is `complete`, `incomplete` or `invalid_format`.
- Set `--workers N` to overlap teacher HTTP requests and reuse connections.
  The `--live-requests` cap still applies across all workers in the invocation.
  A failed request stops new submissions, while replies from requests already
  sent are drained into the response store. Collection defaults to one worker.
- SQLite claims prevent two collectors from issuing the same request concurrently. After an ambiguous interruption, reconcile the stable request ID with the provider. Use `synth retry` only once the original collector has stopped and any provider response has been reconciled. A completed result can be imported using that same ID.
- For each shared-family group in the recipe, supply the other two manifests with repeated `--match-manifest` flags. Freeze intersects verified families and gives each common family the same supervised-token allocation in all three models. Where a quota shortens supervision, the mask preserves the answer suffix. Frozen rows retain full visible responses and the exact training labels.
- `dataset.json` records candidate mix, verifier dispositions, realized example and supervised-token fractions, and shard SHA-256s. `account` deduplicates selected teacher outputs across datasets by request ID and adds the student exposure independently. The approval budget assumes one pass per cohort recipe.

## Collect an OpenRouter campaign

Campaigns use a JSON specification approved by its SHA-256. The specification
pins the recipe SHA-256, route settings, spend cap, and every prompt shard's
SHA-256. `plan` validates and stages the shards into a new SQLite ledger. It
reports deduplicated request counts, token demand, estimated spend, and launch
blockers before any inference requests are made.

```sh
uv run synth --recipes approved-recipes.yaml campaign plan \
  --spec approved-campaign.json --approved-campaign-sha256 "$CAMPAIGN_SHA" \
  --state data/campaign
uv run synth campaign status --state data/campaign
uv run synth campaign run --state data/campaign
```

The specification uses these fields.

| Field | Required contents |
| --- | --- |
| `version`, `scope`, `recipe_sha256` | Version `1`. Scope `pilot` accepts smaller approved recipes. Scope `cohort` requires every nonempty training recipe at 1B supervised tokens and fixes the 105-minute collection and 15-minute finalization budgets. |
| `manifests` | Recipe name to `{"primary": [{"path": "shard.jsonl", "sha256": "..."}], "reserve": [...]}`. Paths are relative to the specification. Rows use the existing prompt manifest format. Primary counts follow each recipe's cell allocation. Reserve families must be disjoint from all primary families. Matched members must have the same families in each partition. |
| `account_concurrency`, `spend_cap_usd` | Account-wide limit for HTTP operations in this campaign and approved USD ceiling for the estimate. The estimate covers remaining eligible primary and reserve requests at their token budgets and approved route prices. Use a provider-side key limit if a hard billing ceiling is required. |
| `routes` | Teacher to `live_concurrency`, `input_overhead`, `live_input_usd_per_million`, and `live_output_usd_per_million`. The input budget uses UTF-8 message bytes plus the approved per-request framing allowance. Cohort routes also require concurrent measurements in `tokens_per_prompt`, `live_tokens_per_second`, and `live_requests_per_second`. Measure yield over all attempted requests, including failures. |
| `routes.<teacher>.batch` | Optional Batch route with `provider`, `provider_name`, `chunk_rows`, `chunk_bytes`, `max_pending`, `input_usd_per_million`, and `output_usd_per_million`. Mistral Medium 3.5 is the first candidate and Maverick is live-only. Set `metadata_model` when the batch acknowledgement and status use a different model ID. Set `result_model` when completion bodies use a different model ID. Optional `submit_concurrency` and `poll_concurrency` allow overlapping operations on distinct batches within the account cap. Both default to one. Cohort Batch routes require measured `turnaround_seconds`, `qualified_requests`, and `qualified_tokens` at the concurrent load. |
| `qualification`, `bucket_measurements` | Cohort qualification references pilot evidence via `evidence` and records `offline_finalize_tokens_per_second`, `shared_live_tokens_per_second`, `freeze_seconds`, `offline_teacher_tokens_per_second`, `offline_dataset_tokens_per_second`. A matched group also requires measured joint `tokens_per_prompt` and `live_tokens_per_second` under its first recipe name. To supply per-cell measurements for other recipes, use `recipe/domain/teacher` keys. |
| `storage_budget_bytes` | Approved peak local footprint, required for cohorts. Include the ledger, encoded responses, SQLite staging, and Parquet artifacts. |
| `reuse_pools` | Optional prior campaign state directories as `[{"path": "old-state", "campaign_sha256": "..."}]`. Matching requests reuse verified replies from those ledgers, including late arrivals, after checking the route and verifying them with the current tokenizer. |
| Optional run settings | `poll_seconds`, `shard_rows`, and `finalize_workers`. Pilots may override `collection_seconds` and `finalization_seconds`, and set `collect_all_primary` to measure the full approved primary shard even if quotas are met early. |

The teacher recipe's `parameters.max_tokens` caps reasoning and final output
together. For long completions, set the optional
`routes.<teacher>.live_read_timeout_seconds` in the approved campaign spec.
Live campaign requests default to 60 seconds and honor the time remaining
in the collection window. The student's recipe `context`
limits the rendered example, including the prompt and response. Rows that
exceed that context remain in the ledger and do not count toward the quota.

For an approved paid pilot, prepare representative disjoint shards at each
ramp size and keep both teacher routes active. Record verified tokens per
second, acceptance yield, Batch turnaround, reported spend, and the time from
snapshot to checksum verification. The status output includes per-transport
receipts and shows which batches have settled cost data. Review the shared
capacity and reserve coverage before approving a cohort specification.

`run` resumes the same ledger, so keep the state directory and use it on every
restart. Confirmed 429s release claims after the route's `Retry-After` delay.
Ambiguous submissions are held for reconciliation. If a Batch submission lost
its acknowledgement, find the provider batch ID using the claim details from
`status`, then attach it to the recorded claim.

```sh
uv run synth campaign run --state data/campaign \
  --attach-batch "$LOCAL_CLAIM" "$OPENROUTER_BATCH_ID" --drain-seconds 120
```

`--drain-seconds` gives pending batches an additional read-only polling
window after new submissions stop. Use it on a later run to import late replies
into the ledger. Manual Batch attachments remain provisional until a result page
matches the local claim's request IDs. The recorded snapshot determines the exact
matched family allocations and the checksummed Parquet under `STATE/datasets`.
`STATE/finalization.json` records the dataset report hashes and verification
time. Use `status --verify` to rehash existing shards against the receipt.
Dataset reports include candidate dispositions at snapshot time. Their Parquet
accounting covers selected rows. Live-rate projections account for remaining
route and shared capacity and the measured finalization time.

Use the opt-in CPU verification pipeline on an approved state directory.

```sh
uv run synth campaign run --state data/campaign \
  --verify-workers 4 --verify-buffer-mib 512
```

The worker counts are `0`, `1`, `2`, and `4`. Inline verification is the
default. The byte budget covers reserved HTTP response capacity, durable
receipts awaiting verification, and submitted verification groups. Pick at
least 64 MiB and enough for one configured operation. These local knobs are
independent of the approved campaign SHA and its paid route limits.
The four-worker, 512 MiB profile improved median verified teacher throughput
by 25% across three paired 12-dataset offline runs. Peak queue credits were
283 MiB in the paired runs and 400 MiB in a 60-second mixed replay.
Budget separately for the tokenizer and runtime memory of each process.

The collector can resume durable live replies with `--verify-workers 0`.
Use this version of the collector to replay a ledger with `received` rows
before using an older binary. Batch results are replayed from the last
committed cursor. `status` includes the last run's `local_pipeline` summary,
with backend activity, response-to-commit timing, queue pressure, and
finalizer timings. It reports usable Apertus tokens per dataset, unique
verified teacher tokens by route, and finalized tokens across the cohort.

Run the offline comparison with the cached pinned tokenizer. It uses mocked
HTTP, fresh copies of one staged ledger per paired run, and a separate
finalizer sweep on one snapshot. Compare the rates and refill latency from
the paired results. Record host pressure alongside them.

```sh
RAYON_NUM_THREADS=8 CAMPAIGN_LOAD_ROWS=5500 CAMPAIGN_LOAD_COPIES=4 \
  CAMPAIGN_LOAD_WORKERS=320 CAMPAIGN_LOAD_BATCH_WORKERS=4 \
  CAMPAIGN_LOAD_CHUNK_ROWS=1375 CAMPAIGN_VERIFY_BUFFER_MIB=512 \
  CAMPAIGN_LOAD_SWEEP=1 CAMPAIGN_LOAD_FINALIZER_SWEEP=1 \
  uv run pytest -q -s tests/test_campaign.py -k offline_load
```

Set `CAMPAIGN_VERIFY_WORKERS` for a single run, or set `CAMPAIGN_LOAD_PAIR` to
compare a single worker count with inline in three pairs. Set
`CAMPAIGN_LOAD_PACE_SECONDS=60` and `CAMPAIGN_LOAD_TARGET_TPS` to exercise
paced mixed traffic at the manifest-derived teacher target. The replay
calibrates request rates using the pinned tokenizer and the fixture's
rejection rates. It reports the target, the mock's scheduled token rates
by route, and the verified throughput measured in the ledger. The workload
size grows with the target and duration. Check available disk and peak
fixture size before running it. Use `CAMPAIGN_REQUIRE_RATE=1` when
qualifying collection and aggregate finalization. Set
`CAMPAIGN_LOAD_OFFERED_TPS` above the required rate to leave room for
response-length variation and Batch release intervals.

## Distillation cost pilot

The cost pilot samples six prompt families from each of four length strata per
source. Teachers for the same source see the same 24 families. Two canaries
gate each pool. Live collection and Mistral Medium Batch run concurrently.
Keep manifests, verifier references, raw replies, and ledgers on organizer
storage.

```sh
uv run python -m genealogy_artifacts.text_pilot_sources --help
uv run --extra posttrain python -m genealogy_artifacts.text_cost_pilot select --help
uv run --extra posttrain python -m genealogy_artifacts.text_cost_pilot build --help
uv run --extra posttrain python -m genealogy_artifacts.text_cost_pilot run \
  --repo "$repo" --manifest "$manifest" --env-file "$env_file" \
  --approved-sha256 "$manifest_digest"
uv run --extra posttrain python -m genealogy_artifacts.text_cost_pilot report \
  --repo "$repo" --manifest "$manifest" --workbook "$workbook" --out "$report"
```

Keep the same manifest and ledger when resuming. A confirmed 429 permits one
retry. Ambiguous requests retain their claims. The report includes paid
rejections in the cost numerator and counts supervised Apertus tokens at
contexts from 4K to 64K. Import prior semantic and math reviews with
`report --audit` and `report --math-audit` for diagnostic comparisons.
Fresh text manifests use each pinned route's advertised completion limit,
clamped to the context left after the prompt. `build --max-usd LIMIT` can
enforce a lower total quote. Math and NaturalReasoning send the source
messages directly. The grader reads the normal text and native reasoning
fields and scores math from the final expression. Use a new output directory
for each new manifest.

`report` writes `responses.jsonl` with raw receipts, the extracted response
fields, a boolean `accepted` column, and a disposition for every recorded
text outcome. The acceptance flag requires a deterministic math match or an
enabled Decisions accept. Pass `--agentic-ledger` to include live tool-call replies
with their episode verdicts.
Use `agentic-cost --ledger ... --frozen ... --out ...` with a settled live
agentic ledger and its Apertus views. Pass the resulting JSONL to
`report --agentic` to update the workbook estimate for those pairs.

## Calibrate distillation judges

Use `uv run --extra posttrain python -m genealogy_artifacts.judge_calibration
--help` for the calibration commands. Keep the manifests, source evidence,
teacher and judge receipts, and review artifacts in the private workspace.

1. Use `teacher-quote` for a bounded fresh sample from the pinned source rows.
   Pass prior manifests for family exclusion. Set `--max-usd` to bound the
   quote including credit fees, and pin `--completion-limit` when the study
   uses a tighter output ceiling. Use the quoted manifest with
   `text_cost_pilot run --approved-sha256` after quote review. For the shadow
   sample, use `teacher-quote --matched N --exclude-manifest ...` to assign the
   same fresh families to every teacher in each dataset.
2. Use `split` with the historical response archives and regression ID files.
   Supply fresh manifest and archive or ledger pairs with `--fresh-archive`.
   The sampler takes Numina cases from the deterministic non-pass queue and
   balances the qualifying sample across teachers and reply-length strata.
3. Run `sol-quote`, then `sol-submit` with the approved quote hash. For a
   qualification split, pass the frozen cutoff file with `sol-quote --lock`. Use
   `sol-collect` after Batch completes. Grade the blinded review packet and
   provide one row per reviewed case with `id` and
   `review: {reviewer, verdict, evidence}`. A null verdict records an unresolved
   case. Use `freeze-labels` to seal the reference artifact. Pass the Luna math
   review packet to `--math-issues` to include keys flagged by either judge.
4. Quote and run `luna --phase development`. Use `lock` to freeze the rubric,
   development-fitted cutoffs, and qualification split. Quote and run
   `luna --phase qualification --lock ...`, then use `qualify` with the frozen
   reference labels. Supply old qualification splits through
   `--retired-qualification` when migrating an older study. The project family
   registry binds dispatched qualification cases to their first cutoff lock.
5. Build the operational shard with `shadow-split` and quote and run
   `luna --phase shadow`. Use `promote` with the qualification and shadow
   artifacts to produce a versioned policy. Each verdict needs 60 or more
   independent families and a one-sided 95% exact lower precision bound of at
   least 95%. The policy records shadow observations for each verdict.

Pin the policy with `text_cost_pilot build --judge-policy` to stage Decisions
after teacher collection, or supply it with `text_cost_pilot judge --judge-policy`
for a settled pilot. `judge` prints a quote and takes its hash in
`--approved-quote-sha256` for dispatch. Run
`report` with the same policy to read the Decisions receipts beside the
admission flag. OpenRouter credit fees apply to teacher estimates. The report
adds direct OpenAI charges separately.

For `synth campaign`, embed the policy as `judge_policy` in the approved
campaign spec. Use a supported source dataset and revision, and
`response_format: native` with the `nemotron_chat` adapter for the full
instruction-following conversation. Optional deterministic IF verifier
metadata uses the existing Nemotron checkers. Set `credit_fee_rate` in the
spec when it applies to the OpenRouter budget. The campaign records teacher
receipts before dispatching Decisions and only credits resolved accepts;
requests with ambiguous delivery remain archived for review. The snapshot
captures admitted families and never revises them after it is frozen.
Decisions use `OPENAI_API_KEY`. Sol high runs through the separate reference
Batch workflow.

## Prepare and qualify Apertus

Use an authorized snapshot of the final `swiss-ai/Apertus-v1.5-8B` checkpoint at the recipe revision. The Hub currently gates the snapshot files. Extraction checks all source hashes and writes the text backbone, exact LM head and pinned tokenizer. The tokenizer pin uses Swiss AI's tool-call template fixes for agentic evaluations. [Official checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) · [Pinned Swiss AI implementation](https://github.com/swiss-ai/transformers/tree/0c5e12f18a5ff5c93cb1ef755aebbd557e26e884)

```sh
uv run distill extract --source-snapshot "$APERTUS_SNAPSHOT" --out data/apertus-text
uv run distill source-parity --source-snapshot "$APERTUS_SNAPSHOT" \
  --text-checkpoint data/apertus-text --report data/source-parity.json
```

Source parity runs text prompts through the upstream conditional-generation
model. It loads the original text tensors and head under their published keys
and leaves the unused image and audio modules on the meta device.

For GPU qualification, install the locked `zero3` and `fa4` extras.
The harness uses Accelerate for shared batch scheduling and supports
TRL's chunked NLL and Liger fused loss. The optional fused xIELU
extension is pinned at commit `2a55f6b9efa64954bf173e63297a2b2f99741b69`.
[Swiss AI fine-tuning recipes](https://github.com/swiss-ai/apertus-finetuning-recipes/tree/fe94ada7eb220bb8831728237a65d550901683bd) · [xIELU build instructions](https://github.com/nickjbrowning/XIELU/tree/2a55f6b9efa64954bf173e63297a2b2f99741b69)

```sh
uv run --no-sync distill qualify --recipe held-balanced \
  --data data/frozen/held-balanced --text-checkpoint data/apertus-text \
  --approved-recipe-sha256 "$APPROVED_SHA" --test-fused-xielu \
  --report outputs/numerical.json
```

The numerical check compares individual examples using eager attention and
dense loss with packed examples using the requested attention and loss kernels.
On CUDA it recomputes decoder activations during backward, samples gradients
as they arrive, and releases each full gradient before continuing. The loss
uses one denominator over all supervised tokens across ranks and accumulation.

## Matched 8×H100 benchmark

Use the same H100 node, local dataset path, checkpoint interval and settings for both backends. Freeze the standalone `evaluation` recipe first. Choose benchmark steps and repeat count from the frozen pack count, then record the settings for both runs. Use repeated passes for throughput qualification only. A default full single pass gives the cohort exposure.

```sh
uv run --no-sync accelerate launch --multi_gpu --num_processes 8 \
  --mixed_precision bf16 -m genealogy_artifacts.distill train \
  --backend "$BACKEND" --recipe held-balanced \
  --data data/frozen/held-balanced --eval-data data/frozen/evaluation \
  --text-checkpoint data/apertus-text --approved-recipe-sha256 "$APPROVED_SHA" \
  --epochs "$BENCHMARK_PASSES" --steps "$BENCHMARK_STEPS" \
  --eval-every "$EVAL_EVERY" --checkpoint-every "$CHECKPOINT_EVERY" \
  --out "outputs/$BACKEND"
```

Run once each with `zero3` and `fsdp2`. Use identical options for `--micro-batch-packs`, `--accumulation`, `--xielu`, `--loss`, `--attention` and `--gradient-checkpointing`. After the fused xIELU check passes, `--xielu fused` enables it. The benchmark reports useful BF16 MFU for training and end to end, supervised tokens/s, peak allocated and reserved VRAM, and phase wall times. The useful work estimate includes decoder matrix multiplies on input tokens, the LM head on supervised tokens, and causal attention based on individual sequence lengths. Set `--peak-tflops` for the actual H100 SKU. The default is 989 dense BF16 TFLOP/s for H100 SXM. The target is **50% useful training MFU**. [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)

For each backend, replay the same command with `--resume` pointing to an intermediate checkpoint and `--out` pointing to a new directory. Checkpoints contain model, optimizer, scheduler, per-rank RNG and the next pack and request ID. Leave checkpoint writes and evaluation enabled in the throughput run. Use `distill check-restart` to compare the resumed and uninterrupted step metrics and full saved weights.

## Export and check with the starter

```sh
uv run distill export --recipe held-balanced --run "outputs/$BACKEND" \
  --data data/frozen/held-balanced --delivery "outputs/delivery-$BACKEND" \
  --registry "outputs/private-$BACKEND" --approved-recipe-sha256 "$APPROVED_SHA" \
  --qualification-only
uv run distill check-export --starter ../model-genealogy-starter \
  --model "$BLIND_MODEL_DIRECTORY" --run "outputs/$BACKEND" \
  --registry "outputs/private-$BACKEND" --report "outputs/$BACKEND-export.json"
uv run distill check-restart --reference "outputs/$BACKEND" \
  --resumed "outputs/$BACKEND-resumed" --source-parity data/source-parity.json \
  --export-check "outputs/$BACKEND-export.json" --report "outputs/$BACKEND-checks.json"
uv run distill compare --zero3 outputs/zero3 --fsdp2 outputs/fsdp2 \
  --zero3-checks outputs/zero3-checks.json --fsdp2-checks outputs/fsdp2-checks.json \
  --numerical outputs/numerical.json
```

Use `--qualification-only` on export when a benchmark repeats or caps the approved exposure. Keep those exports in benchmark directories. For base anchors, pass `--text-checkpoint` instead of `--run` and `--data`. The delivery folder contains full BF16 text weights and tokenizer files under blind IDs. Development configs include `model_ancestry`. The separate private registry contains the recipe key and held-out scoring answers. Keep the registry on organizer storage. Sync the participant starter's locked environment before `check-export`. It loads the delivery directory and computes token loss without receiving the answer path. The scoring subprocess takes its prediction and the organizer answers. [Participant starter](https://github.com/constellation-model-genealogy-hackathon/model-genealogy-starter)

The backend comparison selects FSDP2 when its qualification passes and its end-to-end supervised throughput exceeds ZeRO-3 by at least 5%. Use ZeRO-3 if FSDP2 fails qualification or misses that threshold. Apertus 8B throughput, FlashAttention parity and fused xIELU are pending production evidence.

A blind export retry verifies the source and delivery once each and reuses
the recorded blind ID.
Base anchor export links its temporary weight shards into the delivery
directory when both are on the same filesystem. Otherwise it copies them.

## Offline tests

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 uv run --locked pytest -q
```

## Single-GPU RTX 4090 qualification

Use the approved recipe, frozen evaluation split, and extracted Apertus text
checkpoint from the commands above. Compare the two local backends with the
same packed data, batch settings, and checkpoint and evaluation intervals.
`zero2-local` keeps BF16 model weights resident on the GPU and offloads the
optimizer, reducing parameter transfers. `zero3-local` also offloads weights
and is the lower-VRAM baseline. Reserve enough host RAM for offload and check
free GPU memory first. Both default to FP32 master weights and optimizer
state. Use `--local-bf16-master` for BF16 offloaded master weights and
gradients with FP32 Adam moments. `--local-bf16-optimizer` also stores the
moments in BF16. Choose the precision at the start of a run.
Local ZeRO defaults to 33,554,432 elements per gradient reduction bucket. With
BF16 staging and overlap, this uses two 64 MiB buffers per staged dtype in
ZeRO-2. Use `--local-reduce-bucket-elements` to tune it during a matched run.
Resumes use the saved bucket size when the option is omitted.
Local ZeRO resumes privately memory-map zip-format optimizer shards,
which avoids eagerly copying the entire file into RAM. Legacy checkpoints
use DeepSpeed's original loader.
For `zero2-local`, `--local-zero2-low-memory-grad-norm` computes clipping
norms in bounded chunks when CUDA needs to cast gradients to FP64. Use the
same setting on resume.
With BF16 master weights and PyTorch host pinning,
`--local-zero2-direct-weight-copy` sends updated weights from their pinned
master buffer to the GPU. Use the same setting on resume.

With `zero3-local` and BF16 master weights, `--local-zero3-share-bf16-weights`
shares pinned CPU storage from engine initialization. Adam retains separate
gradients and moments. The final Apertus 8B text parameters occupy 16.04 GiB
in BF16, so sharing can avoid one weight-sized host allocation. On a
two-subgroup CUDA fixture, peak and steady pinned allocation each dropped
by 6 MiB. Its losses, weights and Adam moments exactly matched stock ZeRO-3
for continuous runs and for runs resumed from the same update. Use the same
weight sharing option on resume.

`--local-zero3-share-bf16-gradients` also shares the pinned accumulation and
CPU Adam gradient buffers. It is for dense Apertus SFT, where each backward
computes every trainable parameter's gradient, including a dummy microbatch.
The option saves one additional logical gradient buffer of 16.04 GiB on
final Apertus 8B. On the CUDA fixture it reduced peak and steady pinned
allocation by a further 6 MiB. Losses, gradient norms, weights and Adam
moments matched the separate-buffer configuration with activation
recomputation, clipping, a partial final batch and checkpoint resume.
Use the same setting on resume.
With gradient accumulation, the first microbatch writes its gradients
directly to the pinned accumulator and skips the immediate copy back to
the GPU. At the optimizer boundary, the copy to the Adam gradient is
skipped when it aliases the accumulator. A CUDA comparison across two
accumulation windows produced bit-identical losses, weights, and Adam
moments with both transfer changes.
With Triton on CUDA, large contiguous BF16 partitions now fuse the cast and
FP64 sum of squares. An isolated norm at the final Apertus embedding size
matched the stock result and took 5.05 ms with 2.04 MiB of workspace,
compared with 21.60 ms and 1,908 MiB for DeepSpeed's buffered norm.
The shared gradient buffer initializes directly in pinned memory. This
avoids a temporary pageable copy, which would be 16.04 GiB at full 8B size.
In a matched CUDA run with a 96 MiB gradient buffer, direct allocation
reduced the process's peak host RSS during setup by 86.6 MiB. Losses,
weights and Adam moments matched bit for bit after two updates.
With both sharing options enabled, the final Apertus 8B checkpoint
initialized all 8,609,083,456 parameters and the ZeRO-3 engine in 26.0 s
on the RTX 4090. With a 16 MiB PyTorch host-cache threshold and a
500-million-element subgroup target, initialization peaked at 32.57 GiB
of pinned host allocations, 33.87 GiB of process RSS, and 4.13 GiB of
allocated VRAM. These measurements end before the first backward pass
and the lazy allocation of the Adam moments.

When preparing an 8B run with the pinned PyTorch build, set
`PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:1024` to skip power-of-two
rounding and release host allocations above 1 GiB once their transfers
complete. A 16.04 GiB flat buffer otherwise rounds to 32 GiB. This controls
allocator overhead. The BF16 Adam moments still need their own host storage.
In a CUDA check with a 20 MiB allocation, the default reserved 32 MiB and
kept it cached after free. A 16 MiB cache threshold reserved 20 MiB and
released it after free.

For `zero3-local`, tune `--local-zero3-subgroup-elements` to trade smaller
temporary host buffers for more optimizer calls. DeepSpeed keeps entire
parameter tensors together and starts a new subgroup after reaching this
target, so an individual subgroup can exceed it. The option defaults to
DeepSpeed's grouping and resumes use the saved grouping.

In `zero3-local`, `--local-zero3-prefetch-elements` sets the parameter
look-ahead bucket. The default is 50 million elements and zero disables
prefetch. `--local-zero3-live-elements` is the live parameter budget used
when prefetching. `--local-zero3-reuse-elements` controls how far ahead
DeepSpeed looks when deciding to keep a parameter resident for reuse.
Both default to one billion elements. A BF16 parameter takes two bytes.
The prefetch budget does not cap the memory required by the current module,
activations, or optimizer buffers. Resumes inherit the recorded settings.
`--local-zero3-persist-param-elements` sets the largest individual tensor
eligible to stay on the GPU between module calls.
`--local-zero3-persist-total-elements` caps the total number of such elements.
The runtime report records the number selected by DeepSpeed. Measure the
step time and peak VRAM together when raising the persistence budget.

The ZeRO offload optimizer can be built and checked while CUDA is hidden.
Use the same extension cache for the check and the training launch:

```sh
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/model-genealogy-artifacts/torch-extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
CUDA_VISIBLE_DEVICES='' DS_ACCELERATOR=cpu MAX_JOBS=2 uv run --no-sync python -c \
  'import torch; from deepspeed.ops.adam import DeepSpeedCPUAdam; p = torch.nn.Parameter(torch.ones(8)); p.grad = torch.ones_like(p); DeepSpeedCPUAdam([p]).step()'
```

Use `OMP_NUM_THREADS` to tune the host optimizer in matched runs. Each run
report records this setting, `OMP_PROC_BIND`, `OMP_PLACES`, and PyTorch's
intra-op thread count.

```sh
uv run --no-sync torchrun --standalone --nproc-per-node=1 \
  -m genealogy_artifacts.distill train --backend zero2-local \
  --recipe held-balanced --data data/frozen/held-balanced \
  --eval-data data/frozen/evaluation --text-checkpoint data/apertus-text \
  --approved-recipe-sha256 "$APPROVED_SHA" --gradient-checkpointing \
  --out outputs/4090
```

On the RTX 4090, this command uses 165.2 dense BF16 TFLOP/s per device for
MFU. Pass `--peak-tflops` explicitly for other local GPU models.
Run logs report training and end-to-end MFU separately. The local goal is at
least 60% useful training MFU on the real Apertus recipe.

`--gradient-checkpointing` recomputes every decoder layer during backward.
To trade activation memory for less recomputation, set
`--gradient-checkpointing-interval 2` to checkpoint layers 1, 3, 5, and so on.
Use a negative interval to checkpoint most layers and retain activations
every Nth layer. For example, `--gradient-checkpointing-interval -8` retains
layers 8, 16, 24, and 32 for backward.
Use `--gradient-checkpointing-scope xielu` to recompute only the activation
inside each selected layer and skip recomputing its matrix multiplications.
This targets the saved tensors from the reference xIELU implementation. The
`mlp-up` scope also recomputes the MLP up-projection, keeping its narrower
input for backward. The `attention` scope recomputes self-attention and its
projections, preserving dropout RNG. Use `attention+mlp-up` to combine
both scopes on the same layers. With `layer+attention`, the interval selects
whole-layer recomputation and the other layers recompute attention only.
For example, an interval of `-8` retains MLP activations in layers 8, 16,
24, and 32. Compare scopes at the largest microbatch that fits.
For local synthetic ZeRO-3 runs, `--local-zero3-offload-checkpoint-inputs`
stores the boundary activations of whole-layer checkpoints in pinned host
memory and copies them back for recomputation. The option applies to the
whole-layer portion of `layer+attention` as well.
The scope, interval, and input-offload setting are part of the restart contract.
For whole-layer or selective recomputation, pass the same
`--gradient-checkpointing-scope` and `--gradient-checkpointing-interval` to
`distill qualify`. The MFU checker
requires a numerical report for the selected scope and interval.
During CUDA qualification, the backward hooks retain only sampled gradient
values and copy them to the host together after each comparison pass.

CUDA SFT uses packed FlexAttention with the FlashAttention-4 backend.
Resume requires the same recorded attention backend. See the [packed SFT
guide](docs/fa4-sft.md) for hardware and model compatibility.

To compare the fused loss, install the locked `fused-loss` extra alongside
`zero3`, then run `distill qualify --test-fused-loss` with the same checkpoint
and attention backend. On the training command, `--loss fused` sends only
supervised positions to the Liger kernel. Compare it against `--loss chunked`
with the same packs, optimizer precision, and checkpoint and eval schedule.
With `--fused-loss-chunk-multiplier 2` or `4`, Liger can process more
supervised tokens per chunk, reducing passes over the output-head weights
at the cost of more temporary logits memory. The default multiplier is 1.
Pass the same multiplier to `distill qualify --test-fused-loss`. Resumes
inherit the saved multiplier.

On the local RTX 4090, a randomly initialized 1.24B-parameter Apertus
fixture had four decoder layers, width 4,096, intermediate width 16,384,
32 query heads, eight key/value heads, and a 65,536-token vocabulary.
It passed BF16 loss and sampled-gradient checks for the historical packed-loss probe with TRL chunked loss and Liger fused loss. With 3,904 input
tokens and 1,312 supervised tokens, the following medians cover forward and
backward. The fixture omits optimizer steps, evaluation, and checkpoint I/O.

| Recomputed activations | Liger multiplier | Median wall time | Peak allocated VRAM | Useful BF16 compute utilization |
|---|---:|---:|---:|---:|
| None | 1 | 217.82 ms | 7.74 GiB | 53.2% |
| None | 4 | 204.37 ms | 7.74 GiB | 56.7% |
| Attention | 4 | 217.13 ms | 6.99 GiB | 53.4% |
| MLP up-projection and xIELU | 4 | 232.69 ms | 6.19 GiB | 49.8% |
| Whole decoder layer | 4 | 250.65 ms | 5.50 GiB | 46.2% |

Use `--xielu compiled` to compile Apertus's reference activation with
TorchInductor. It preserves eager BF16 intermediate rounding and needs no
separate xIELU extension. Pass `--test-compiled-xielu` to numerical
qualification for this mode. The first call can spend time compiling.

With Liger multiplier 4 and no activation recomputation, a matched follow-up
on the same fixture measured 203.96 ms, 7.74 GiB, and 56.8% useful BF16
compute utilization with reference xIELU. Compiled xIELU measured 161.37 ms,
5.89 GiB, and 71.8%. With attention recomputation it measured 174.04 ms,
5.14 GiB, and 66.6%. All three loss paths passed sampled-gradient parity
with compiled xIELU on the fixture.

Use `--compiled-rmsnorm` on both training and numerical qualification
to fuse the Apertus normalization operations. With compiled xIELU and
Liger multiplier 4, enabling it on the same fixture reduced median
forward-and-backward time from 162.17 to 138.19 ms and peak allocation
from 5.90 to 5.11 GiB. Useful BF16 compute utilization rose from 71.5%
to 83.8% over those passes.

The same 1.24B fixture was also timed through the single-GPU ZeRO-2
optimizer loop with CPU offload, compiled xIELU, Liger multiplier 4, and
eight host threads. Every optimizer step processed 31,232 input tokens
and 10,496 supervised tokens. The medians exclude the first two warm-up
steps. The optimizer boundary includes gradient finalization and the
update. Evaluation and checkpoint I/O are outside this fixture.

| Packs per microbatch | Master weights | Adam moments | Optimizer step | Update boundary | Useful BF16 MFU |
|---:|---|---|---:|---:|---:|
| 1 | BF16 | FP32 | 4.455 s | 1.835 s | 20.8% |
| 2 | FP32 | FP32 | 4.577 s | 2.552 s | 20.3% |
| 2 | BF16 | FP32 | 3.630 s | 1.730 s | 25.5% |
| 2 | BF16 | BF16 | 3.242 s | 1.393 s | 28.6% |
| 4 | BF16 | BF16 | 2.948 s | 1.327 s | 31.4% |

The four-pack run used the bounded gradient norm and peaked at 15.51 GiB
allocated. With the same 17.63 GiB allocator cap, the standard norm failed
when it needed a 2.00 GiB FP64 copy.

In a separate matched pair of four-pack runs, direct weight copies reduced
active pinned host allocations from 12.5 to 8.5 GiB. Median optimizer-step
time fell from 2.935 s to 2.708 s, and useful MFU rose from 31.6% to 34.2%.
The update boundary fell from 1.313 s to 1.078 s. The CPU AdamW update took
0.64–0.67 s across the pair.

At the same 31,232-token optimizer batch size, putting all eight packs
in one microbatch with `attention+mlp-up` used 11.50 GiB of peak allocated
VRAM and reached 33.7% useful MFU. Whole-layer recomputation also used
11.50 GiB and reached 30.5% in that pass. Four-pack runs without
recomputation peaked at 15.51 GiB and ranged from 27.2% to 34.2% useful
MFU with direct weight copies. Attention-only recomputation hit the
20.22 GiB allocator cap at eight packs with reference RMSNorm. Compiled
RMSNorm let that configuration complete at 16.68 GiB and 31.4% useful MFU.

On the randomly initialized 1.24B fixture, eight packs per microbatch with
four accumulation steps processed 124,928 input tokens and 41,984 supervised
tokens per update. The ZeRO-2 run used BF16 CPU offload, direct weight copies,
bounded gradient norms, compiled xIELU and RMSNorm, and `attention+mlp-up`
recomputation. With `OMP_PLACES=cores`, `OMP_PROC_BIND=spread`, and
`OMP_DYNAMIC=FALSE`, eight threads reached 53.5% useful training MFU
in 6.93 s per step. Sixteen threads reached 51.7% in 7.18 s, even though
they were faster in the isolated CPUAdam benchmark. Both runs peaked at
14.32 GiB of allocated VRAM. The measurements use the median of two steps
after two warmup steps and exclude checkpoint and evaluation I/O.

At the same token count and example order, 16 packs per microbatch and two
accumulation steps hit the 20.22 GiB allocator cap with `attention+mlp-up`.
Releasing the unused full decoder output for sparse supervision let a run
with Liger multiplier 1 finish the head computation before hitting the cap
in backward. Whole-layer recomputation with multiplier 4 fit at 16.85 GiB
and reached 50.4% useful MFU in 7.36 s per step. The eight-pack rerun in this
comparison reached 49.2% in 7.53 s, below its earlier 53.5% measurement.

Keep communication overlap enabled for this eight-pack ZeRO-2 fixture.
In a matched pass at 124,928 input tokens per update, disabling overlap
saved 64 MiB of peak allocated VRAM. Median step time rose from 7.44 s to
8.76 s and useful MFU fell from 49.8% to 42.3%. Both runs used BF16 CPU
offload, eight host threads and the same packs.

Increasing accumulation with eight host threads kept peak allocation at
14.32 GiB and spread the update overhead over more tokens.

| Accumulation steps | Input tokens per update | Supervised tokens per update | Median step time | Useful MFU |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 124,928 | 41,984 | 6.93 s | 53.49% |
| 8 | 249,856 | 83,968 | 13.03 s | 56.93% |
| 16 | 499,712 | 167,936 | 24.73 s | 59.98% |

The 16-step run spent 2.60 s at the optimizer update boundary. Each update
at eight or sixteen accumulation steps exceeded the proposed Apertus 8B
recipe's 65,536-supervised-token budget per model. Use the approved batch
and sequence distribution to measure the 8B MFU target.

A CPU preflight on the held-independent source answers reached 65,536
supervised tokens over 706 examples and 152,139 total input tokens. At a
4,096-token context and seed 42, next-fit used 39 packs and windowed
best-fit used 40, so the trainer would select next-fit. The final Apertus
model's useful work for those examples is 6.61 PFLOP. At the RTX 4090's
165.2 dense BF16 TFLOP/s, 60% MFU requires one pass in at most 66.7 seconds
of measured training time. Matched teacher outputs can change this pack
schedule and time threshold.

A forward/backward probe used the final 8B checkpoint with synthetic
224-token sequences, whole-layer recomputation, compiled xIELU and RMSNorm,
Liger multiplier 1, and ZeRO-3 BF16 CPU offload. The prefetch limit was
140 million elements, live parameter limit 400 million, reuse distance
zero, and reduction bucket size 8,388,608 elements. The table averages two
warmed passes at each shape. Those passes accumulated gradients and ended
before boundary clipping norms, the optimizer update, evaluation, and
checkpointing.

| Packs | Input tokens | Supervised tokens | Mean forward/backward | Peak allocated VRAM | Useful BF16 utilization |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16,128 | 6,912 | 7.42 s | 8.93 GiB | 57.16% |
| 6 | 24,192 | 10,368 | 10.59 s | 12.67 GiB | 60.08% |
| 8 | 32,256 | 13,824 | 13.70 s | 16.41 GiB | 61.91% |
| 10 | 40,320 | 17,280 | 17.42 s | 20.16 GiB | 60.86% |

A matched two-microbatch probe with eight packs each processed 64,512
input tokens and 27,648 supervised tokens through boundary clipping-norm
calculation. Dropping the two redundant gradient transfers cut mean time
from 28.34 s to 27.64 s across two windows per path and increased useful
utilization from 59.84% to 61.36%. Both measurements stopped before the
Adam update.
In a single warmed comparison with the direct transfers enabled, replacing
the buffered norm with the fused norm reduced time from 27.41 s to 27.14 s
and raised useful utilization through the clipping boundary from 61.88% to
62.50%. On 130 large gradient partitions from the final checkpoint, the
largest relative difference between the two norms on the same gradients was
2.16e-16.

Increasing Liger's chunk multiplier did not improve this final Apertus
shape. With two eight-pack microbatches and the fused norm, multiplier
1 averaged 27.08 s and multiplier 4 averaged 27.22 s over two warmed
windows each. The single multiplier-2 window took 27.18 s. All three
peaked at 16.41 GiB of allocated VRAM. Multiplier 4 changed each
synthetic loss by about 3.3e-6. The baseline uses multiplier 1.

Keeping the last decoder layer's activations took 27.44 s on average
across two warmed eight-pack, two-microbatch windows, versus 27.16 s
with whole-layer recomputation throughout. Keeping the final two layers'
activations took 27.64 s in one window and raised peak allocated VRAM
from 16.41 GiB to 20.43 GiB. The baseline uses whole-layer recomputation.

An isolated BF16 CPUAdam probe used the 14 subgroup sizes of the final
Apertus model and eight host threads. The sum of the per-subgroup medians
was 5.40 s for a warm update. The sum of first updates, including lazy
moment allocation, was 11.70 s. The probe used scratch tensors and
measured the Adam kernel and state initialization independently of
DeepSpeed clipping, scheduling, and checkpointing.
For the 66.7-second held-independent preflight budget, those isolated
CPUAdam timings imply a required utilization of about 65.3% before a
warm Adam update or 72.8% before the first update, assuming the phases
run serially. Additional optimizer overhead would increase these
requirements. These are projections for the preflight workload.
In a later matched scratch comparison, the summed first-update times
were 6.43 s with stock moment allocation, 10.00 s with anonymous mappings,
and 76.51 s with anonymous mappings advised to use huge pages. Warm times
were all about 3.9 s. A separate host-thread sweep measured 3.77–4.43 s
warm with eight threads, 3.92 s with 12, 4.68 s with 16, and 4.57 s with
four. Stock allocation and eight host threads remain the local baseline.

Try `--packing best-fit` to group sequences into fuller packs. It preserves
all examples and their FlashAttention boundaries, and falls back to next-fit
if it cannot reduce the pack count. The resulting schedule is part of the
checkpoint contract. Use the same schedule for a matched backend or loss
comparison. Recheck the total number of steps before capping a run.
The trainer validates frozen token and label columns in Arrow batches, keeps
them as compact Arrow-backed arrays, and materializes tensors for the current
microbatch. Repeated epochs reuse one pack schedule in memory. Run logs report
pack preparation time within setup.
Token and attention-pair accounting reuses cumulative totals for that
schedule across epochs. A CPU fixture with 706 examples and 38 packs
reduced 5,000 window queries from 126 ms to 4.3 ms, with identical counts
for windows that crossed epoch boundaries or ended in a partial batch.
FlashAttention batches transfer tokens and sequence offsets together.
With fused loss, the same transfer carries compact supervised targets.
A contiguous target span uses a view of the corresponding hidden states.
On the eight-pack synthetic fixture, CPU assembly of 31,232 input tokens
and their supervision took a median 0.10 ms before the device transfer.
On CUDA, `--pin-pack-memory` assembles each batch directly in page-locked
host memory before its nonblocking transfer. Use it for a matched throughput
comparison with the default pageable buffer. Resumes inherit the saved choice.

Use the saved run and its numerical, restart, and export checks to verify the
local target:

```sh
uv run distill check-local-performance --run outputs/4090   --checks outputs/4090-checks.json --numerical outputs/4090-numerical.json
```

The checker binds restart and blind-export evidence to the exact timed run.
It recomputes MFU from the saved step token counts, model FLOP terms,
training wall time, and the RTX 4090's dense BF16 peak. New numerical
reports record the model FLOP terms independently from the training log.
New training logs record how many packs are scheduled so the checker can
apply the smaller token budget of a partial final step. It also checks the
final held-out evaluation and checkpoint timings and reports end-to-end MFU.
Pass `--data` with the training run's frozen dataset directory to verify
the manifest and shard hashes, reconstruct the pack order, and compare
every optimizer step's counts with that schedule.
Add `--window FIRST_STEP LAST_STEP` to report MFU and median step time for a
specific inclusive range alongside the full-run qualification result.
Startup verifies checkpoints and frozen dataset shards. Ranks on the same
host share one checksum pass per physical copy. Each distinct copy gets its
own verification pass.
`--checkpoint-verify-workers` can hash independent model shards concurrently
within that pass. The default is one worker. A four-shard, 128 MiB fixture on
warm tmpfs took 88 ms with one worker and 27 ms with four. Both produced the
same fingerprint and rejected the corrupt-shard control. The actual 8B
startup impact depends on filesystem throughput and page-cache residency.

Unprofiled runs record per-step host wall time in
`training_phase_seconds` in `run.json`. On ZeRO, the DeepSpeed optimizer
update is measured inside backward, so its duration is part of the backward
duration. These timings measure host elapsed time, including synchronization
waits, and may overlap device execution.
The local ZeRO-3 report also breaks out gradient clipping, CPU Adam subgroup
updates, and update finalization within the DeepSpeed update. CPU Adam time
includes the optimizer-state hooks when Adam moments use file backing.

Add `--profile-step 3` to a diagnostic training run to capture one optimizer
step as a Chrome trace. The step index is global and one-based, including on
resume. The trace records batch preparation, transfers, forward and backward,
optimizer work, and loss synchronization. For ZeRO it labels the DeepSpeed
engine update inside backward. Use a separate unprofiled run for MFU
qualification.
Add `--profile-microbatch 4` to capture only the fourth microbatch of
that update, with the rest of the update and its data order intact.
Select the last microbatch to include the optimizer boundary. On packed
ZeRO-3 runs the trace also marks weight loads and gradient accumulation.
`--log-synthetic-microbatches-every 4` prints cumulative host phase times
and CUDA allocator retries after the first and last microbatch and every
fourth microbatch in between. The last report includes the optimizer
boundary. The option adds no CUDA synchronization.

## Local synthetic training qualification

See [Apertus 1.5 SFT with FlashAttention-4](docs/fa4-sft.md) for the
`flex_fa4` backend, long-context workloads, and profiler commands.

Use `distill train --synthetic-packs N --text-checkpoint data/apertus-final-text-1519de0`
with the pinned final checkpoint. Each pack contains 4,032 synthetic input
tokens in short examples with assistant-only supervision. The same seed
and pack count give both methods the same example order. Synthetic runs
bypass teacher collection and the cohort recipe gate. Full synthetic runs
only write measurements by default. `--save-qualification-state` also
writes restart checkpoints and exports final weights for `distill check-restart`.
ZeRO-3 runs that save only measurements release Adam state before the
final weight digest, when requested, and process shutdown.
Use `--synthetic-length-profile mixed` to include one 1,280–2,176-token
sequence and one 448–1,024-token sequence per pack, then fill the remaining
space with short sequences. This provides a separate long-context stress
test. Use the same profile for both arms of a matched comparison. Resume
uses the saved profile.
Cohort training still requires the approved
recipe hash and its frozen training and evaluation sets.
Pass `--qualification-weight-digest` to a synthetic single-rank ZeRO-3
run to hash the updated CPU weight partitions without exporting the model.
The hash covers tensor names, shapes, dtypes, and contents. Matched run
comparisons report equality when both runs record a digest. Digest time
is included in end-to-end time and itemized under finalization.

For a single cold ZeRO-3 update, use `--steps 1 --discard-cold-adam-state`
to release each subgroup's Adam moments after its update. This reduces
host memory during the diagnostic and produces no resumable optimizer state.
With fused CPU AdamW, the vector kernel skips moment allocations and writes
for this cold-only diagnostic. The scalar remainder uses the stock update.
For a retained-state synthetic comparison, use `--local-zero3-file-backed-adam`
with `--local-bf16-optimizer` and `--local-zero3-share-bf16-gradients`.
It uses temporary files in the run output directory for a single local rank.
The required disk space equals twice the size of the BF16 master parameters.
Set `--local-zero3-file-backed-adam-gib` to cap file backing and keep the
remaining optimizer subgroups in RAM.
Linux can reclaim the file-backed pages as memory pressure rises. The
temporary files disappear when the trainer exits. Restart state is stored
in checkpoints written by `--save-qualification-state`.
For an in-memory alternative, add `--local-zero3-compressed-adam` to a
synthetic run using `--local-zero3-fused-cpu-adam`. It stores the BF16
moments losslessly between updates. CPU AdamW decodes, updates, and repacks
one tile at a time using a reusable pair of dense moment tiles capped at
64 MiB combined. The checkpoint retains the compressed representation. The run report
records packed tensor bytes and the time spent encoding and decoding.
`--local-zero3-compressed-adam-spill-gib` sets a disk bound in GiB of
uncompressed state for the subgroups selected for spill. Those subgroups
write compressed payloads to temporary files. The run report separates
their packed bytes from the reserved logical file capacity.

On synthetic restart with shared gradients, restored moments selected by
the backing cap are copied before the full pinned gradient buffer is
allocated. `resume_adam_migration_within_setup` in `run.json` records that
copy time inside setup and end-to-end runtime.
Add `--qualification-intermediate-checkpoints` for a full-weight synthetic
restart comparison. It writes intermediate checkpoints and final BF16
weights for `distill check-restart`. Use `--checkpoint-every 1` to save the
state immediately before the final update. With shared ZeRO-3 gradients,
the trainer releases their pinned buffer during checkpoint writes and loads
and rebuilds the same layout for the next update. A small CUDA ZeRO-3 fixture
matched uninterrupted and resumed weights bit for bit. The first 8B
attempt began before the gradient-buffer change and reached its time bound
while writing a 27.31 GB partial checkpoint.

Use `--method lora --backend cuda-local` for resident BF16 weights on the
RTX 4090. The default adapters use rank 16 and alpha 32 on the query and
value projections. The checkpoints store adapter, optimizer, scheduler,
and restart position. The final adapter export loads with
`distill serve --checkpoint data/apertus-final-text-1519de0 --adapter PATH`.
Adapter metadata binds the exact base checkpoint. The LoRA FLOP model
counts adapter matmuls and removes frozen base-weight gradients. Both
training methods record per-step times, training and end-to-end useful MFU
and supervised throughput, plus peak allocated and reserved VRAM and peak
process RSS.

The first RTX 4090 synthetic runs used final Apertus revision
`1519de0ae7f3d114879291810a58259966f64c99`. Both used compiled xIELU,
compiled RMSNorm, whole-layer recomputation, and the fused loss. Useful MFU
uses the card's dense BF16 peak and excludes recomputation from the FLOP
numerator. Training time includes the optimizer update. End-to-end time
also includes startup and any checkpointing and export performed by the run.

| Mode | Packs per update | Step times | Supervised tokens/s (training / end to end) | Useful MFU (training / end to end) | Peak allocated VRAM | Peak trainer RSS |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Full BF16 ZeRO-3, 8 packs per microbatch, cold Adam update | 40 | 88.95 s | 776 / 474 | 47.68% / 29.16% | 16.41 GiB | 38.49 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, cold Adam update | 40 | 86.26 s | 800 / 567 | 49.17% / 34.88% | 8.93 GiB | 38.49 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, cold Adam update | 40 | 83.80 s | 823 / 542 | 50.61% / 33.30% | 10.80 GiB | 38.49 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, direct load and fused cold AdamW | 40 | 81.96 s | 842 / 601 | 51.75% / 36.92% | 10.80 GiB | 38.51 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, cold AdamW without moment writes | 40 | 94.81 s | 728 / 391 | 44.73% / 24.05% | 10.80 GiB | 37.79 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, patched fused xIELU | 40 | 189.01 s | 365 / 116 | 22.44% / 7.15% | 10.15 GiB | 37.34 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, mixed lengths and verification during loading | 40 | 175.69 s | 394 / 253 | 24.45% / 15.72% | 10.80 GiB | 37.62 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, cold AdamW without moment writes | 40 | 112.32 s | 614 / 168 | 37.76% / 10.31% | 16.41 GiB | 37.73 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, verify shards during load | 40 | 153.91 s | 448 / 260 | 27.56% / 16.00% | 16.41 GiB | 37.48 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, 128 MiB gradient staging | 40 | 104.68 s | 659 / 357 | 40.52% / 21.96% | 16.54 GiB | 37.50 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, overlapping 128 MiB gradient staging | 40 | 79.33 s | 870 / 461 | 53.46% / 28.31% | 16.54 GiB | 37.78 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, overlapping 128 MiB gradient staging | 192 | 375.07 s | 883 / 701 | 54.28% / 43.12% | 16.54 GiB | 37.67 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, serial 128 MiB gradient staging | 192 | 337.97 s | 980 / 773 | 60.24% / 47.53% | 16.54 GiB | 37.79 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, last layer retained, single-rank reduction, deferred pinned AdamW, no-swap scope | 192 | 326.88 / 329.17 s | 1,010 / 932 | 62.06% / 57.27% | 17.34 GiB | 44.43 GiB |
| Full BF16 ZeRO-3, same 192-pack serial configuration repeated | 192 | 341.06 s | 971 / 863 | 59.69% / 53.06% | 16.54 GiB | 37.80 GiB |
| Full BF16 ZeRO-3, 192-pack serial staging with single-rank reduction | 192 | 341.64 s | 969 / 797 | 59.59% / 48.99% | 16.54 GiB | 37.80 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, mapped gradient accumulation | 40 | 125.44 s | 550 / 334 | 33.81% / 20.50% | 16.41 GiB | 37.70 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, mapped gradients with 50M prefetch | 40 | 108.59 s | 635 / 335 | 39.06% / 20.57% | 16.41 GiB | 37.63 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, 50M prefetch and patched fused xIELU | 40 | 181.17 s | 381 / 188 | 23.41% / 11.58% | 15.29 GiB | 37.72 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, mapped gradients with 50M prefetch and non-expandable CUDA segments | 40 | 114.24 s | 604 / 360 | 37.12% / 22.12% | 16.42 GiB | 37.79 GiB |
| Full BF16 ZeRO-3, 8 packs per microbatch, mapped accumulation through clipping | 40 | 124.26 s | 555 / 280 | 34.13% / 17.18% | 16.41 GiB | 36.87 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, stream-ordered fetch and identity reduction | 40 | 181.15 s | 381 / 167 | 23.41% / 10.26% | 10.80 GiB | 37.69 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, 6 GiB GPU gradient budget | 40 | 138.04 s | 500 / 205 | 30.72% / 12.60% | 16.66 GiB | 32.86 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, 8 GiB GPU gradient budget and cold CUDA AdamW | 40 | 115.32 s | 598 / 134 | 36.78% / 8.26% | 18.77 GiB | 29.70 GiB |
| Full BF16 ZeRO-3, 5 packs per microbatch, 2 GiB GPU parameter residency budget | 40 | 99.26 s | 695 / 305 | 42.73% / 18.74% | 12.79 GiB | 38.51 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, retained Adam state | 40 | 122.11 / 375.47 s | 277 / 237 | 17.05% / 14.55% | 8.93 GiB | 64.69 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, all Adam moments file-backed | 40 | 321.66 / 197.88 s | 266 / 237 | 16.33% / 14.56%¹ | 8.93 GiB | 38.30 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, 8 GiB file-backing cap | 40 | 97.84 / 180.40 s | 496 / 321 | 30.49% / 19.73% | 8.93 GiB | 60.30 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, mixed CUDA AdamW and compressed spill | 40 | 199.13 / 236.42 s | 317 / 271 | 19.47% / 16.63% | 19.67 GiB | 36.87 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, mixed CUDA AdamW and compressed RAM | 40 | 86.62 / 91.64 s | 774 / 590 | 47.58% / 36.28% | 15.76 GiB | 52.04 GiB |
| Full BF16 ZeRO-3, same 40-pack layout with exponent escape, implicit signs, and direct packing | 40 | 120.08 / 96.44 s | 637 / 481 | 39.17% / 29.55% | 15.76 GiB | 49.22 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, 6 GiB GPU gradients and exponent escape | 40 | 111.92 / 168.90 s | 491 / 433 | 30.20% / 26.59% | 17.72 GiB | 48.87 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, 120M-element subgroup target, 5 GiB GPU gradients and exponent escape | 40 | 126.85 / 318.63 s | 310 / 279 | 19.04% / 17.14% | 15.95 GiB | 48.29 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, compressed RAM and patched fused xIELU | 40 | 110.14 / 252.05 s | 381 / 311 | 23.42% / 19.14% | 15.28 GiB | 50.94 GiB |
| Full BF16 ZeRO-3, 4 packs per microbatch, 6 GiB GPU gradients, 4 GiB GPU moments, chunk-local CPU AdamW | 40 | 112.70 / 531.35 s | 214 / 198 | 13.17% / 12.16% | 19.67 GiB | 47.90 GiB |
| BF16 LoRA, rank 16 query and value, 2 packs per microbatch | 16 | 21.80 / 18.66 s | 1,364 / 1,041 | 56.01% / 42.74% | 19.85 GiB | 15.77 GiB |
| BF16 LoRA, rank 16 query and value, 3 packs per microbatch | 12 | 16.27 / 13.93 s | 1,371 / 989 | 56.28% / 40.61% | 21.72 GiB | 15.77 GiB |
| BF16 LoRA, rank 16 query and value, 3 packs per microbatch, mixed lengths | 12 | 20.89 / 15.38 s | 1,144 / 269 | 47.79% / 11.25% | 21.72 GiB | 15.65 GiB |

The 40-pack full cold runs used the same 720 examples in the same pack order and
released the Adam moments after each subgroup updated. The four- and five-pack
runs had zero CUDA allocation retries. The five-pack run completed the
training step 2.46 s faster and took longer end to end. The eight-pack run
experienced
nine cache flushes. Changing only the allocator to PyTorch's default gave
92.88 s and ten flushes. A separate profiled step recorded 14.51 s in the
update boundary and 15.05 s of aggregate host-to-device and device-to-host
copies. Of the 14.63 s spanned by at least one copy, 12.29 s overlapped
GPU kernels. Host-to-device copies spent 1.86 s outside GPU kernels.
The GPU recorded about 1 ms of activity during the 14.51 s optimizer
boundary. CPU profiling attributed 4.89 s to zeroing Adam moments on the
cold update and 2.50 s to gradient scaling. On the same 40 packs, the
unprofiled 83.80 s step needs to fall to 70.69 s to reach 60% useful MFU.
A CUDA probe compared the default BLAS selection with cuBLASLt on the
8B model's 32,256-token MLP and attention projection shapes. Across those
GEMMs, weighted by forward, recomputation, and backward calls, the total
fell from 335.20 to 333.38 ms per layer. Main MLP operations differed by
less than 1% in time. Several BF16 outputs differed by up to 0.00390625
on the synthetic inputs. Training keeps the default BLAS selection.
An isolated BF16 CPU Adam test with 32 million parameters found a 26.6 ms
median first update with standard moment initialization, 42.1 ms with lazy
anonymous pages, and 245.2 ms when requesting transparent huge pages. All
three produced the same weight and moment hashes. The 8B trainer retains
standard initialization for its anonymous moments.
A separate 16.8-million-parameter BF16 probe interleaved gradient scaling
and DeepSpeed CPU Adam on cache-sized slices. The best warm median was
8.31 ms versus 8.44 ms for the stock whole-subgroup update, with identical
weights, gradients, and moments. All sliced variants took longer on the
first update. The trainer keeps the whole-subgroup update.
For a matched synthetic test, `--local-zero3-fused-cpu-adam` combines
BF16 gradient clipping and CPU AdamW. It avoids a separate initialization
pass over cold moments. It requires AVX-512 and an OpenMP C++ compiler.
On 8.4 million BF16 elements with two CPU threads, median cold and warm
update times fell from 7.72 to 3.82 ms and from 4.48 to 3.34 ms, respectively.
The CPU probe matched weights and moments bitwise. A separate test verified
serialized resume with both ordinary and file-backed moments, including
unaligned subgroups. The 8B run fused all 14 subgroups and used stock AdamW
for 64 scalar tail elements. Against a stock control with the same loader
and 40 packs, the optimizer boundary took 9.06 s instead of 14.80 s.
Forward time varied from 20.83 s on the stock control to 36.60 s on the
fused run. The full training steps took 88.54 s and 98.50 s, respectively.
The phase report times the first forward of each update separately.
A repeat in a lower-I/O window reached 51.75% useful MFU at an identical
loss on the same 40 packs. Its first forward took 4.26 s, total forward
time was 18.53 s, and the optimizer boundary took 10.57 s.
The 6 GiB GPU-gradient run reproduced that update's loss and saved 5.65 GiB
of peak host RSS. Its optimizer boundary took 5.83 s, including 0.24 s of
gradient staging. It incurred 11 CUDA allocation retries and spent 41.43 s
in its first forward during a high-I/O period. Checkpoint verification
took 128.18 s and recording the final weight digest took 7.23 s.
The repeat with host gradients and no moment writes completed the update
boundary in 3.07 s with zero CUDA allocation retries. Both new runs
reproduced the reference loss. Their final weight digests differed.
The 8 GiB repeat ran CUDA AdamW on eight subgroups and reproduced the
same 40-pack loss. The final weight digest differed from the host-gradient
control that also skips moment writes. CUDA and CPU AdamW took 6.03 s and
1.08 s respectively within a 7.73 s update boundary. The run avoided
7.97 GiB of pinned gradient storage and recorded 21 CUDA allocation retries.
Checkpoint verification
took 338.63 s under sustained shared I/O pressure. This run used eight
OpenMP threads without the reference run's explicit core binding.
The eight-pack run without moment writes preserved the same order and
loss across the 40-pack update. It recorded seven CUDA allocation retries
and a different final weight digest from the five-pack run. Checkpoint
verification took 242.96 s during sustained disk contention.
Stream-ordered fetch and identity reduction exercised 5,026 ordered waits
and 2,328 identity buckets on the same 40 packs. The run reproduced the
control's loss and produced a different weight digest. It spent 60.92 s
in the first forward and incurred six CUDA allocation retries. The
optimizer boundary took 4.16 s.
On synthetic single-GPU ZeRO-3 runs with shared BF16 gradients, use
`--local-zero3-gpu-gradients-mib` to keep whole gradient subgroups on the GPU.
The CPU optimizer stages one selected subgroup at a time using a reusable
pinned buffer. The run report includes the selected subgroup count, GPU
gradient bytes, and the net reduction in pinned host storage.
For a one-step diagnostic with fused AdamW and discarded moments,
`--local-zero3-gpu-cold-adam` updates these subgroups directly on the GPU.
It stages the pinned master weights on the GPU instead of staging the
gradients on the CPU. The remaining subgroups use fused CPU AdamW.
Use `--local-zero3-gpu-adam-moments-mib` to keep BF16 moments for a
bounded subset of GPU gradient subgroups across updates. The moment budget
is separate from the gradient budget. Checkpoints store the regular AdamW
state, and restored moments move back to the GPU on first use.
The step timing reports CPU AdamW, CUDA AdamW, and copies of GPU-resident
gradients to the CPU staging buffer as separate phases.
Run reports record the CUDA allocator backend. The allocator retry count
is reported for PyTorch's native allocator.
The `cudaMallocAsync` backend matched the native backend's losses and
31-tensor weight digest on the small CUDA fixture, and all eight Adam
moment tensors matched after resume. On final Apertus 8B it ran out of
device memory before completing the matched five-pack microbatch run.
Driver-reported trainer memory reached 23,904 MiB before the failed
826.88 MiB allocation. Training retains the native allocator.

An isolated BF16 GEMM check on the 4090 compared cuBLAS and cuBLASLt for
the final Apertus MLP and attention projection dimensions. Across one
forward, input-gradient, and weight-gradient multiplication for each of
the four projection shapes, cuBLASLt took 142.54 ms versus 146.26 ms with
cuBLAS at 20,160 tokens (five packs). At 32,256 tokens (eight packs) it
took 229.06 ms versus 226.61 ms. Some gradient results differed in BF16.
The trainer keeps the default BLAS selection.

The pinned upstream xIELU extension built locally for CUDA 13.0 and SM 8.9.
The upstream BF16 input gradient at zero was 0.5 for unit upstream
gradient, versus -0.30078125 in the reference. The local CUDA patch applies
the reference derivative through the minimum clamp, including the equal
split at the clamp point. It matched the directed clamp checks and passed
packed-loss and gradient qualification on a small CUDA Apertus model.
On an isolated five-pack MLP activation, the patched scalar and vector
kernels took 5.85 ms and 4.79 ms for forward and backward, versus 10.47 ms
compiled. The kernels still differ in BF16 operation rounding. The
patch, build script, and measurements are in
`outputs/local-final-apertus-qualification-20261120/upstream-xielu-cu130`.
The matched five-pack 8B run peaked at 10.15 GiB allocated versus
10.80 GiB with compiled xIELU. Both had zero allocation retries. The
seven forwards after the first took 14.26 s in total versus 24.12 s.
Backward took 56.65 s versus 55.87 s. In heavy disk contention its first
forward took 116.99 s versus 14.62 s and the complete step took 189.01 s
versus 94.81 s. The absolute loss difference was 0.00416. Compiled xIELU
remains the comparison default.
At eight packs with mapped accumulation and 50M prefetch, the patched
xIELU run reduced peak allocated VRAM from 16.41 to 15.29 GiB and recorded
five retries versus six. After the first forward, the other four forwards
took 13.97 s versus 28.35 s. Backward stayed near 61 s. The first forward
took 105.38 s during disk contention, and the complete step took 181.17 s
versus 108.59 s in the compiled control.

Use `--local-zero3-single-rank-reduction` to qualify an alternative
single-GPU gradient path. Matching contiguous gradients flow directly to
ZeRO-3's gradient accumulation without calling reduce-scatter. The trainer
reports how many buckets used the identity path and how many used the stock
implementation. The requested mode is recorded in the restart contract.
Use `--local-zero3-mapped-grad-accumulation` to qualify mapped pinned host
storage with shared BF16 ZeRO-3 gradients. Eligible large buckets between
the first and last microbatches of each update accumulate directly into the
host buffer on the reduction stream, avoiding a temporary CUDA copy of the
accumulator. The run reports how many partitions used the kernel.
An isolated output-projection gradient test was bitwise equal and took
74.23 ms versus 86.68 ms for two transfers and a device add. These timings
measure one gradient partition. A CUDA ZeRO-3 training fixture exercised
four mapped updates and matched the stock per-microbatch losses, final
weights, and Adam moments bitwise, including a resume at microbatch 3.
The eight-pack Apertus 8B run used the kernel on 390 partitions. Against
the matched single-pass-loader control, retries dropped from six to five
and peak allocated VRAM measured 16.41 GiB in both runs. First-forward
time fell by 29.61 s and backward time increased by 0.48 s amid
different disk pressure. Loss matched and final weight digests differed.
The mapped path remains opt-in.
Reducing the prefetch budget from 140 million to 50 million elements
reduced the measured 40-pack step from 125.44 s to 108.59 s. Peak allocated
VRAM stayed at 16.41 GiB, allocator retries rose from five to six, and
end-to-end throughput remained close across the two runs. Loss matched
and the final weight digests differed.
On this 50M-prefetch workload, disabling expandable CUDA segments raised
allocator retries from six to seven. The measured step increased from
108.59 s to 114.24 s while the first forward increased from 19.16 s to
25.62 s. Backward took 60.87 s and 60.83 s, respectively. Loss matched and
the final weight digests differed.
With mapped accumulation enabled, add `--local-zero3-mapped-grad-boundary`
to also reuse the incoming device gradient for the last microbatch's
clipping norm. A CUDA ZeRO-3 fixture exercised four boundary partitions
and resumed at microbatch 3 with bitwise-identical weights and Adam
moments compared with stock.
The 8B update exercised 130 boundary partitions. It matched the loss
of the 140M prefetch control, recorded four allocator retries versus
five, and reached the same 16.41 GiB peak allocation. Its backward phase
was 4.42 s slower and final weight digests differed. Boundary mapping
remains opt-in.
Use `--local-zero3-grad-staging-mib 128` to qualify one reusable CUDA
buffer for host-resident BF16 gradient accumulation. Eligible partitions
use bounded transfers on the ZeRO-3 reduction stream. On the last
microbatch, the accumulated gradient stays in the incoming device tensor
for clipping. The setting is inherited on resume and is an alternative
to mapped gradient accumulation.
On the final Apertus output projection's gradient shape, temporary
allocated CUDA memory fell from 1 GiB to about 128 MiB. A single
round-trip probe measured 85.29 ms versus 95.14 ms for stock. A separate
CUDA ZeRO-3 fixture exercised eight staged partitions, including four at
the update boundary, and preserved losses, final weights, and Adam moments
bit for bit after resuming at microbatch 3.
The 8B 40-pack update staged 520 partitions, including 130 at the update
boundary. It reproduced the loss and recorded six allocation retries, as
did the control. The final weight digests differed. Total backward time
fell from 58.67 s to 56.75 s, while the first forward fell from 51.73 s to
13.52 s under different host conditions. Whole-step peak allocated VRAM
rose by 128 MiB despite the smaller temporary transfer allocation.
Add `--local-zero3-grad-staging-duplex` to split the same budget across two
slots and overlap transfers on separate CUDA copy streams. An isolated
1 GiB output-projection gradient with a 128 MiB budget took 72.32 ms
versus 86.03 ms before the optimizer boundary and 73.60 ms versus
87.41 ms at the boundary. The sampled BF16 values matched. The CUDA
ZeRO-3 resume fixture preserved the losses, weights, and moments bit for
bit and resumed at microbatch 3.
The 8B 40-pack cold update matched the serial staging loss and processed
520 staged partitions. Allocated VRAM and reserved VRAM were identical.
Allocation retries fell from six to five. Backward time fell from 56.75 s
to 54.83 s, while forward time fell from 47.79 s to 24.50 s under
different host conditions. The final weight digests differed, and the
mode remains opt-in.
The separate 192-pack cold diagnostic processed 3,434 examples across 24
microbatches. It spent 48.00 s in the first forward and 4.06 s at the
optimizer boundary. The same useful work would need to finish within
339.30 s for 60% training MFU. It recorded 25 CUDA allocation retries.
The serial control used the same 192-pack schedule and matched the loss.
Its first forward took 8.60 s and its backward phase took 248.76 s,
including a 4.91 s optimizer boundary. It recorded 30 CUDA allocation
retries and a different final weight digest. The serial run sustained
lower shared I/O pressure and reached 60.24% useful training MFU.
Both runs discarded Adam moments.
Repeating the serial configuration reproduced the loss and took
341.06 s, within 3.09 s of the first serial run. It reached 59.69%
useful training MFU and 53.06% end to end. The repeat recorded 34 CUDA
allocation retries and produced a different final weight digest.
Single-rank reduction exercised 6,984 buckets on the same 192 packs.
It matched the loss and took 341.64 s. Backward took 246.64 s versus
248.76 s in the 60.24% run, while first forward took 13.47 s versus
8.60 s. Microbatches 2 through 20 averaged 13.65 s of host wall time
each. This run also discarded Adam moments.
With Adam state retained, the 192-pack serial run completed its first update
in 342.93 s at 966 supervised tokens/s and 59.36% useful training MFU. The
loss matched the single-update control. The optimizer boundary took 12.33 s
versus 4.91 s in that control. The host-memory watchdog ended the run during
the second update at 7.41 GiB available system RAM, with 51.92 GiB trainer
RSS and zero sampled trainer swap. These logs provide a first-update timing.
A two-update capacity check kept the eight-pack microbatch and reduced
accumulation to two. The 20 GiB dense spill cap stored 11.18 GB of packed
moments in temporary files. System RAM available stayed above 23.1 GiB,
peak trainer RSS was 43.5 GiB, and sampled trainer swap reached 0.86 GiB.
The 124.35 and 117.32 s updates averaged 228 supervised tokens/s and 14.04%
useful training MFU. The warm optimizer boundary took 89.70 s, including
45.86 s decoding and 36.90 s encoding. Shared I/O pressure increased
during the run. The smaller batch qualifies spill capacity and timings for
that workload. Its throughput is outside the matched 192-pack comparison.
A second capacity check used the same 16-pack batch with four packs per
microbatch, 6 GiB of GPU gradients, 4 GiB of resident GPU moments, and
streamed CUDA AdamW for eligible in-RAM tiles. The first update took
201.79 s. Its streamed CUDA tiles took 5.99 s, while CPU packing took
87.93 s under file writeback pressure. The runtime watchdog stopped the
second optimizer update at 600 s of process wall time. Sampled available
system RAM stayed above 14.4 GiB, and trainer swap peaked at 4.57 GiB.
Use `--local-zero3-stream-ordered-fetch` to qualify single-rank parameter
prefetch with CUDA stream dependencies. The ZeRO-3 coordinator orders the
compute stream after the copy stream. Other gather callers keep their
blocking waits. The run report counts waits through each path.
On a fresh local synthetic run with shared BF16 weights,
`--local-zero3-direct-weight-load` constructs the model and copies the
verified safetensors into the CPU parameter partitions in file order.
It allocates the flat partitions directly in pinned memory and skips
copying the temporary construction values into them. Temporary single-rank
BF16 partitions use placeholders until the pinned buffers replace them.
An 8B construction-only check used 774 bytes of partition tensor storage
for 17.2 GB of logical partitions, before allocating the pinned buffers.
The partition copy took 2.68–23.36 s across the 8B runs. The CLI reports
that time within setup. A small CUDA Apertus
fixture matched initial weights, both step losses, and updated weights
bitwise against stock loading and AdamW.
Add `--local-zero3-verify-during-load` to test a single-pass load on one
rank. The trainer verifies the checkpoint controls before setup and
checks each shard's SHA-256 from its file header and the bytes in the
copied partitions. Shard verification time is included in
`direct_partition_load_within_setup`.
On the matched eight-pack update, verification plus direct load took
73.06 s versus 274.66 s for separate verification and loading. Both runs
used the same weights and pack order and produced identical losses. The
final weight digests differed. The runs experienced different host I/O
pressure and the single-pass run remains opt-in.
The two-update run retained the Adam moments in host RAM. Paging stalled
the GPU during the run, and peak trainer RSS increased by 26.2 GiB.
The mixed CUDA AdamW and compressed spill run retained 4.19 GB of BF16
moments on the GPU and 20.81 GB of compressed CPU moments, including
12.41 GB in anonymous temporary files. The CPU optimizer phases took
118.74 s and 155.55 s. The CUDA optimizer phases took 0.20 s and 0.70 s.
The run had 35 CUDA allocation retries and a maximum step-loss difference
of 0.000422 versus the matched 8 GiB file-backed reference.
The no-spill configuration kept 22.48 GB of compressed CPU moments in RAM
and 2.10 GB of BF16 moments on the GPU. It completed the two updates in
86.62 s and 91.64 s with 19 CUDA allocation retries. The optimizer boundary
took 10.31 s and 18.28 s.
The patched fused xIELU run kept the same 40-pack updates and optimizer
layout and recorded 12 allocator retries. Its second optimizer boundary
took 171.75 s. Compressed moment decoding took 153.90 s versus 4.29 s in
the control, and the trainer had 6.77 GiB of swap at the end of the run.
The run retained zero file-backed moment bytes.
A native CPU prototype keeps each chunk's moment decode, AdamW update,
and encode on the same worker. On 16.8 million synthetic BF16 elements
and eight CPU threads, two runs reduced warm tile times by 15–29% for
step 2 and 23–26% for step 3. The final weights and serialized moment
payloads matched bitwise. This result measures resident CPU buffers.
The prototype is in
`outputs/local-final-apertus-qualification-20261120/chunk-local-adam-codec`.
Set `--local-zero3-chunk-local-adam` with
`--local-zero3-compressed-adam` to qualify this path on warm, aligned
CPU tiles in RAM. The report records the native tile count and combined
decode, update, and encode time. The state uses the existing compressed
checkpoint format, so the execution flag can change on resume.
An integrated CPU repeat on 16.8 million BF16 elements produced identical
checkpoint bytes. The two warm tiles took 26.69 and 25.26 ms with the new
path and 27.06 and 22.88 ms with separate decode, update, and encode.
The flag remains opt-in.
The matched in-RAM 8B launch timed out before starting with less than its
62 GiB available-RAM threshold.
A second 8B run used 6 GiB for GPU gradients, 4 GiB for GPU moments,
50M prefetch, and verification during loading. The same 40 packs per
update exercised 446 chunk-local tiles in 438.79 s. Peak trainer RSS
fell from 52.04 to 47.90 GiB and sampled trainer swap reached 10.71 GiB.
The second optimizer boundary took 448.66 s. The combined settings and
paging pressure prevent isolating the chunk-local kernel's throughput.
The trainer wrote the complete run report before the launcher's
twelve-minute limit expired during process shutdown.
Synthetic runs also flush a `distill.train_step` JSON record after each
completed update, with timed phases, throughput, and useful MFU.

CPU probes ran 64 updates with BF16 weights and gradients to measure
approximate moment storage. Block-scaled int8 allowed large weight
excursions on heterogeneous and sparse gradients. The better FP8
variant stored the square root of the second moment and used 53.13% of
dense BF16 moment bytes at block size 64. Its relative L2 difference
in accumulated updates ranged from 9.11% to 16.79%. A block-local
logarithmic eight-bit encoding used 56.25% of dense BF16 moment bytes at
the same block size, with relative update differences of 6.39–7.02%.
These are synthetic CPU results. The 8B qualification runs use the
existing BF16 AdamW path.

With compressed Adam, `--local-zero3-adam-exponent-escape` can reduce
the host memory occupied by BF16 moments. It uses three or four bits for
common exponents and stores outliers as exact bytes. It requires AVX-512
VBMI2 and is inherited on resume. The option changed no BF16 values in
round-trip or serialized AdamW resume tests.
On a dense synthetic sample of 8,388,608 values per moment, the first
moment used 70.78% of its dense size, down from 75.53%. The second used
76.92%, down from 81.63%. Median combined encode and decode times differed
by less than 4% for either dense moment. Sparse and heterogeneous fixtures
saw negligible size reductions. In the two-update CUDA ZeRO-3 fixture,
packed state fell from 26,994,228 to 25,720,596 bytes. The resumed run
started at microbatch 3 and matched the continuous losses, weights, and
decoded moments bit for bit.
On two matched 40-pack 8B updates with the same 2 GiB GPU moment
budget, exponent escape reduced packed CPU moments from 22.48 GB to
21.19 GB. The run also increased the GPU gradient budget from 4 to 6 GiB
and verified shards during direct loading. Peak trainer RSS fell from
52.04 GiB to 48.87 GiB. The trainer reached 7.03 GiB of sampled swap and
spent 69.49 s decoding moments during the second update, compared with
4.29 s in the reference. The second optimizer boundary took 84.44 s
versus 18.28 s. Loss differed by at most 0.000209 across the two updates.
Host pressure and the gradient placement change limit the throughput
comparison.
Reducing the subgroup target from 500M to 120M elements and the GPU
gradient budget from 6 GiB to 5 GiB reduced the pinned CPU gradient
staging buffer from 1,000 MiB to 248 MiB. Four subgroups used CUDA AdamW
and 20 retained gradients on the GPU. Peak allocated VRAM fell by
1.77 GiB, and CUDA allocation retries fell from 24 to 17. The trainer
still reached 7.88 GiB of sampled swap under greater shared I/O pressure.
The warm optimizer boundary rose to 242.37 s. Its loss was within
0.00013 of the retained-state reference.

With compressed Adam, `--local-zero3-adam-direct-pack` measures chunk
lengths and writes the encoded bytes to their final buffer. An eight-thread
probe on 16M BF16 elements per moment produced identical payloads and
reduced dense-moment packing time by 11% to 34% across the standard and
exponent-escape codecs. Temporary storage fell from about 34 MiB to
192 KiB in the probe. Chunk-local warm Adam updates still use their
fused packing path. The flag can change on resume.

With compressed Adam and BMI2 available, `--local-zero3-adam-implicit-sign`
omits the sign bits of 256-element BF16 blocks whose sign bits are all clear.
Blocks containing negative zero or other negative values retain their signs.
On the CUDA ZeRO-3 fixture, this reduced packed moments from 25,720,596 to
24,613,652 bytes. Resuming at microbatch 3 reproduced the losses, final weights,
and decoded moments bit for bit.
With exponent escape and implicit signs enabled together, the decoder uses
AVX-512 byte expansion for the seven-bit mantissas. An eight-thread isolated
probe reproduced the encoded payloads and decoded tensors byte for byte.
Median decode time fell from 2.73 to 2.65 ms on the second-moment fixture
and from 2.88 to 2.66 ms with injected outliers. The CUDA resume check
also reproduced the losses, weights and decoded moments bit for bit.
On the matched 8B 40-pack runs, exponent escape, implicit signs, and direct
packing reduced the packed CPU state from 22.48 GB to 20.29 GB at the same
GPU gradient and moment budgets. The candidate also verified shards during
direct loading and ran under higher shared I/O pressure with 0.88 GiB of
sampled trainer swap. The first and second Adam boundaries rose from
10.31 and 18.28 s to 34.43 and 20.06 s. Training throughput fell 17.7%.
The largest step loss difference was 0.000752, and the final weight digests
differed. The three codec flags changed together, and the combined
configuration remains opt-in.

Run reports record compressed Adam encoding and decoding per optimizer step
under `training_phase_seconds`. These times are included in the CPU Adam
phase. When chunk-local Adam is active, its combined decode, update, and
encode time is recorded separately within the same CPU phase.

Use `--local-zero3-cpu-adam-threads` to tune the fused CPU update and moment
codec independently of PyTorch's CPU thread count. Without the option, both
use PyTorch's thread count. The run report records the requested optimizer
thread count. It can change on resume. In two isolated 16.8-million-element
BF16 runs with direct packing, 16 threads reduced the warm tile times by
16–31% compared with eight threads and reproduced checkpoint bytes exactly.
With PyTorch held at eight threads, the 16-thread optimizer reduced warm
tile time by 7–11% and again reproduced checkpoint bytes exactly.
The 8B training throughput impact still needs a matched run.

On a 16.8-million-element BF16 warm tile, a dense CUDA AdamW probe matched
the compressed CPU update's weights and moments bit for bit. Median time was
10.01 ms with sequential pinned host copies versus 18.38 ms for the 16-thread
compressed CPU update on this fixture. A second probe overlapped upload,
update, and download using two staging buffers. Its best tile size of
2,097,152 elements reduced median time from 9.70 to 8.35 ms with the same
results. These CUDA timings include all host transfers and start with dense
pinned moments. They leave compressed moment handling outside the timed path.
A separate indexed CUDA codec kept the moments losslessly compressed in
pageable host memory between updates. With packing, unpacking, and all host
transfers included, a 16.8-million-element warm tile took 13.20 ms versus
17.05 ms for the 16-thread CPU path. Updated weights and decoded moments
matched bit for bit. The CUDA format used 46.26 MB for the two moments
versus 45.93 MB for the CPU format, including indices.

Use `--local-zero3-cuda-streamed-adam` with compressed Adam and shared
BF16 weight and gradient storage to qualify the streamed path on local
synthetic runs. CPU Adam handles spilled, small, and unaligned tiles.
The restart contract records the CUDA moment format. A ZeRO-3 checkpoint
and resume fixture reproduced the CPU losses, weights and decoded moments
bit for bit and resumed at microbatch 3. The report records the streamed
tile count and time. Matched 8B throughput still needs measurement.

Use `--local-zero3-adam-anonymous-moments` to allocate in-RAM packed tiles
in pageable anonymous mappings. The mapping is released when the tensor
storage is freed. In a six-update CPU AdamW fixture with 67.1 million
parameters and direct packing, the largest sampled end-of-step RSS above
the initial model and gradient buffers and live payload fell from 206 to
65 MiB. After releasing the moment state, excess RSS fell from 226 to
1.2 MiB. Weights and packed checkpoint bytes were identical. The option
does not change the checkpoint format and can be enabled on resume.
Applying LZ4 or Zstandard level 1 to the packed format did not reduce the
dense synthetic moment payloads. On a half-zero fixture the smaller result
saved 0.55% and added 14.4 ms of packing time to a 16.8-million-element
tile. The trainer uses the single-stage BF16 codec.

A pinned-gradient compression probe used an Apertus MLP projection's
88.1-million-element shape. Reusing pinned compressed storage reduced host
capacity from 176.16 to 142.30 MB and accumulation from 13.99 to 11.53 ms
with a 67.9 MB CUDA workspace. The restored BF16 gradient was bitwise
identical. Allocating fresh pageable storage for each update took 54.04 ms
on the dense fixture. The pinned path is an isolated probe. Trainer
throughput still needs a matched 8B measurement.

Use `--local-zero3-packed-gradients` to opt into packed pinned gradient
storage for eligible CPU subgroups on the synthetic ZeRO-3 path. A tile
starts with its observed packed size plus a small growth allowance. The
buffer can grow up to 80% of the dense tile, then falls back to dense BF16
for the rest of the update. On the isolated MLP shape, adaptive allocation
used 129.37 MB of pinned storage versus 176.16 MB for dense staging and
matched the sum bit for bit. Before AdamW,
the trainer materializes one subgroup at a time into the shared pinned
staging buffer. The run report includes extra staging bytes when that
buffer grows. A ZeRO-3 fixture matched dense-gradient losses, weights,
and optimizer moments bit for bit, including a resume at microbatch 3.
Adaptive allocation saved 2.88 MB of pinned storage on that fixture after
accounting for the additional 17.70 MB subgroup staging buffer.
With packed gradients and streamed CUDA AdamW enabled together, eligible
in-RAM subgroups decode directly into the optimizer's CUDA tiles. The CPU
fallback uses one pinned tile. On the 88.1-million-element MLP fixture, the
warm update fell from 139.77 to 122.62 ms and produced identical weights
and packed moments. The direct path avoided a 176.16 MB pinned staging
buffer on that shape. Its ZeRO-3 resume fixture also matched the control.

The same codec was tested on actual BF16 weights from the pinned final
Apertus checkpoint. The first MLP up-projection used 129.37 MB of pinned
storage versus 176.16 MB and fetched in 5.59 ms versus 6.77 ms. The attention
query projection and a slice of the output head also fetched faster. All
three fetches reproduced their input weights bit for bit. These timings
cover read-only weight fetch.

The streamed CUDA AdamW tile can also load a packed BF16 weight directly
into its device work buffer and save the updated tile back to packed host
storage. On the first MLP up-projection from the pinned checkpoint, this
path matched dense weights and packed Adam moments bit for bit through
three synthetic updates. It exported the weights and moments after
update two and reloaded both before the third update. Storage was
131.60 MB versus 176.16 MB for dense weights. The measured warm updates
took 95.29 and 88.27 ms versus 94.93 and 89.96 ms for the dense reference.

A streaming capacity probe measured all 451 tensors in the initial text
checkpoint. The codec and its pinned allocation policy would use 12.81 GB
of host storage for 17.22 GB of BF16 weights, saving 4.40 GB before ZeRO-3
runtime overhead. This excludes optimizer state, gradients, workspace,
and any growth in packed tiles as training proceeds. The two probes are
under `outputs/local-final-apertus-qualification-20261120/packed-apertus-weight-fetch/`.
The packed weight store follows AdamW subgroup tile order and shares
one CUDA codec workspace across subgroups. Ranged fetches can span
multiple tiles, and CPU fallback updates materialize at most one pinned
weight tile. The subgroup regression exercises a streamed CUDA tile,
a CPU tail, cross-tile fetch, and save and reload with bitwise parity.
Use `--local-zero3-packed-weights` with streamed CUDA AdamW for a synthetic
local ZeRO-3 run. ZeRO-3 fetches exact BF16
weights from the packed store and releases the original dense host buffer.
Use the pinned allocator setting below so the original large allocation
is returned to the system. The run report records the packed footprint,
and `--qualification-weight-digest` hashes one restored parameter at a time.
Packed-weight qualification can save and resume with
`--save-qualification-state`. The local ZeRO-3 checkpoint stores packed
BF16 weight tiles alongside the optimizer state. Resume inherits the
packed-weight setting and builds the model from the verified source
config before restoring those tiles. The final export uses standard
text-model safetensors with 1 GiB shard staging.
On the two-layer Apertus smoke fixture with activation checkpointing,
both retained updates matched the dense control bit for bit in loss,
weights, and Adam moments. Host allocator pinned bytes fell from
37.23 MB to 27.59 MB immediately after packing. The smoke used a 1 MiB
pinned cache cutoff for its small tiles. Results are under
`outputs/local-final-apertus-qualification-20261120/packed-zero3-fetch-smoke/`.
The interrupted run restored at microbatch 3 and matched the
uninterrupted run in the remaining losses, final weights, and optimizer
moments. See
`outputs/local-final-apertus-qualification-20261120/packed-zero3-resume-smoke/`.
Subgroups with GPU-resident gradients and moments also read and update
packed weights in bounded CUDA tiles. Their ZeRO-3 smoke matched the
dense control across both retained updates and after resume. See
`outputs/local-final-apertus-qualification-20261120/packed-zero3-resident-adam-smoke/`.

Add `--local-zero3-direct-pack-weight-load` to the packed-weight and
direct-weight-load options to build packed tiles from the checkpoint in
safetensors file order. ZeRO-3 starts with a scalar-backed flat view.
The loader stages only tiles that cross parameter boundaries and
keeps slices of the mapped checkpoint until a tile is ready. It then
copies them into one reusable 32 MiB pinned tile. Shard verification during loading
continues to hash the source bytes in physical file order. Native resume
inherits the deferred layout and restores the saved packed tiles.
On the pinned final 8B checkpoint, all 451 tensors matched after packed
readback. The weight payload used 12.69 GB of pinned storage against
17.22 GB dense. The loader held at most 1.89 GB of pageable source slices
while assembling tiles. See
`outputs/local-final-apertus-qualification-20261120/direct-packed-8b-load/`.

With streamed CUDA AdamW and a capped compressed-moment spill enabled
together, eligible file-backed tiles use the indexed CUDA codec. The
GPU transfers use two reusable pinned tiles totaling 64 MiB. On the
88.1M-element Apertus MLP probe, the staged file-backed path took
459 and 523 ms for the warm updates. The file-backed CPU codec took
619 and 673 ms in the same probe. The in-RAM CUDA path took
144 and 122 ms. Trained weights and decoded moments were bitwise
identical across all three paths. The probe did not control filesystem
cache and writeback. See
`outputs/local-final-apertus-qualification-20261120/gpu-packed-adam-spill-probe/`.
The matched 192-pack launcher uses a 16 GiB spill cap. Its measured
initial weight footprint and exact subgroup sizes project about 32.3 GiB
in major resident buffers when file pages are reclaimable. The launcher
admits the run at 46.5 GiB available and stops it at 8 GiB available.
The projection and its assumptions are recorded in
`outputs/local-final-apertus-qualification-20261120/packed-8b-admission/result.json`.
The matched 192-pack spill run completed both retained updates in
446.92 and 805.16 s, with 82.44 and 412.23 s in AdamW. It averaged
529 supervised tokens/s and 32.52% useful training MFU. End-to-end
throughput through the run report was 512 tokens/s and 31.50% MFU.
The first loss matched the dense 192-pack control exactly. The worker
used up to 8.52 GiB of swap and the warm update logged 24 CUDA allocation
retries. This run qualifies capacity with disk spill and documents its
cost. See `outputs/local-final-apertus-qualification-20261120/packed-8b-timing/completed-training.json`.
On the same ordered 192 packs per update, the RAM-only configuration
with four packs per microbatch retained AdamW state across two updates.
The updates took 375.30 and 372.20 s. This gives 886 supervised tokens/s
and 54.47% useful training MFU, with 819 tokens/s and 50.34% MFU
end-to-end. Peak allocated VRAM was 19.16 GiB and peak process RSS
was 36.31 GiB. The worker had no sampled swap or CUDA allocation retries.
On the warm update, backward excluding the optimizer took 272.27 s.
The optimizer step took 10.86 s.
See `outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb4-ram-completed.json`.

Six packs per microbatch completed the same two updates in 372.55 and
422.97 s. It averaged 833 supervised tokens/s at 51.18% useful training
MFU, with 750 tokens/s and 46.10% MFU end-to-end. Peak allocated VRAM
was 19.74 GiB and peak process RSS was 35.28 GiB. The run recorded 73
CUDA allocation retries and 1.17 GiB of peak sampled swap. Warm AdamW
took 44.00 s, up from 10.86 s in the four-pack run. The first loss
matched the eight-pack timing control within `9.54e-7`.
See `outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb6-ram-completed.json`.

Eight packs per microbatch with packed gradients and ordinary pinned
AdamW moments completed the same updates in 384.05 and 551.25 s.
It averaged 708 supervised tokens/s at 43.53% useful training MFU,
with 623 tokens/s and 38.29% MFU end-to-end. Peak allocated VRAM
was 17.52 GiB and peak process RSS was 39.62 GiB. The first loss
matched the eight-pack control exactly. There were zero CUDA
allocation retries and 3.02 GiB of peak sampled swap.
AdamW took 30.86 and 170.72 s. The warm update experienced hundreds
of thousands of major page faults even though the optimizer had
no file-backed spill. Including process teardown under the same I/O
pressure, throughput was at most 539 tokens/s and 33.15% useful MFU.
See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-packed-ram-completed.json`.

Eight packs with dense gradients and ordinary AdamW moments completed
the first update in 340.77 s at 972 supervised tokens/s and 59.74%
useful training MFU. The first loss matched the eight-pack control
exactly. The second update took 416.10 s, including 71.95 s in AdamW.
Across both updates, throughput was 875 tokens/s and 53.79% useful
training MFU, with 783 tokens/s and 48.13% MFU end-to-end. Peak allocated
VRAM was 17.58 GiB and peak process RSS was 49.45 GiB. The run recorded
zero CUDA allocation retries and 2.79 GiB of peak sampled swap. See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-dense-ram-completed.json`.

The eight-pack run with deferred first moments, all eligible AdamW
subgroups pinned, and two gradient subgroups resident on CUDA took
365.43 and 393.24 s. AdamW took 6.99 and 14.30 s. The run averaged
873 supervised tokens/s at 53.67% useful training MFU and 794 tokens/s
at 48.80% MFU end-to-end. Peak allocated VRAM was 18.53 GiB and
peak process RSS was 33.56 GiB. There were zero CUDA allocation
retries and 1.13 GiB of peak sampled swap. The first loss again matched
the eight-pack control exactly. The finished optimizer state recorded
265.88 MB of pinned block indexes and all 508 deferred tiles were
restored. See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-all-pinned-ram-completed.json`.

Dense gradients with deferred, fully pinned AdamW moments and final
subgroup release averaged 961 supervised tokens/s at 59.10% useful
training MFU. The two updates took 340.30 and 348.59 s. AdamW took
5.04 and 12.47 s. The run reported 850 tokens/s at 52.27% MFU end-to-end.
Including launcher and process exit, the measured interval bounds
throughput to 812–816 tokens/s and MFU to 49.90–50.15%.
Peak allocated VRAM was 17.58 GiB and peak process RSS was 41.95 GiB,
with zero CUDA allocation retries and 1.22 GiB peak sampled swap.
AdamW released all 16.17 GB of dense host gradients during the
final update. See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-dense-final-release-completed.json`.
The matched ordinary-moment comparison confirmed the same starting
weights, dataset, pack order and work per update. The maximum loss
difference was `1.31e-4` and the final weight digests differed.
See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-dense-final-release-matched.json`.
An identical repeat reached 60.29% on its first update and 54.46% on
its warm update, with an average of 57.23% useful training MFU
and 931 supervised tokens/s. The warm forward took 21.57 s longer
than in the first run, with increased paging and I/O pressure.
The two runs differed by up to `2.91e-4` in loss and had different
final weight digests. The observed digest differences therefore also
occur under identical training settings. See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-dense-final-release-repeat-matched.json`.
Retaining the last layer's activations and using single-rank gradient
reduction reached 62.17% useful training MFU at 1,011 supervised tokens/s
in the first update. The warm update fell to 55.42% during shared I/O
pressure and paging. The 192-pack run averaged 953 tokens/s and 58.60%
useful training MFU, with 842 tokens/s and 51.73% MFU end-to-end.
It exercised 13,968 identity reduction buckets and no fallback buckets.
See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-last-layer-completed.json`.
The matching two-layer CUDA fixture also retained its last layer and
used only identity reductions. It matched reference losses, weights,
and moments bit for bit and resumed at the correct microbatch.
See
`outputs/local-final-apertus-qualification-20261120/zero3-last-layer-release-smoke/result.json`.
The same 8B command completed both updates above 60% useful training MFU
when the trainer ran in a transient user scope with a zero-byte swap limit.
The first update reached 62.28% and the warm update reached 61.85%.
The first loss matched the reference exactly and the maximum loss
difference from the same command with swap enabled was `5.72e-6`. Their
final weight digests differed. The scope recorded zero swap, and the
trainer recorded one CUDA allocation retry. Without any file-backed
optimizer state, all 508 deferred AdamW tiles were restored and all
16.17 GB of dense host gradients were released at the final update.
Including launcher startup and process exit, throughput was
921–926 supervised tokens/s at 56.64–56.95% useful MFU.
See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-last-layer-no-swap-completed.json` and
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/mb8-last-layer-no-swap-matched.json`.

To reproduce the synthetic qualification on the local Linux host, use the
verified text checkpoint and a fresh output directory. The recorded run
started with 61.74 GiB of available RAM. The benchmark supervisor used a
57 GiB admission threshold and an 8 GiB live stop reserve.

```sh
systemd-run --user --scope --quiet --property=MemorySwapMax=0 \
  env PYTORCH_ALLOC_CONF=backend:native,pinned_max_cached_size_mb:16,expandable_segments:True \
  .venv/bin/torchrun --standalone --nproc-per-node=1 -m genealogy_artifacts.distill train \
  --backend zero3-local \
  --synthetic-packs 192 \
  --local-bf16-optimizer \
  --local-zero3-share-bf16-weights \
  --local-zero3-share-bf16-gradients \
  --local-zero3-subgroup-elements 500000000 \
  --local-zero3-prefetch-elements 140000000 \
  --local-zero3-live-elements 400000000 \
  --local-zero3-reuse-elements 0 \
  --local-reduce-bucket-elements 8388608 \
  --text-checkpoint data/apertus-final-text-1519de0 \
  --loss fused \
  --xielu compiled \
  --compiled-rmsnorm \
  --gradient-checkpointing \
  --epochs 2 \
  --qualification-weight-digest \
  --checkpoint-every 1 \
  --steps 2 \
  --out outputs/apertus-8b-noswap-repro \
  --micro-batch-packs 8 \
  --accumulation 24 \
  --local-zero3-fused-cpu-adam \
  --local-zero3-direct-weight-load \
  --local-zero3-verify-during-load \
  --local-zero3-grad-staging-mib 128 \
  --local-zero3-gpu-gradients-mib 1024 \
  --local-zero3-compressed-adam \
  --local-zero3-adam-exponent-escape \
  --local-zero3-adam-direct-pack \
  --local-zero3-adam-implicit-sign \
  --local-zero3-cuda-streamed-adam \
  --local-zero3-adam-anonymous-moments \
  --local-zero3-cpu-adam-threads 16 \
  --local-zero3-packed-weights \
  --local-zero3-direct-pack-weight-load \
  --local-zero3-adam-pin-moments-mib 32842 \
  --log-synthetic-microbatches-every 4 \
  --local-zero3-defer-first-adam-moments \
  --local-zero3-release-final-dense-gradients \
  --gradient-checkpointing-interval -32 \
  --local-zero3-single-rank-reduction
```

Packed synthetic runs release gradient staging before reading back
weights and include explicit engine and packed-weight cleanup in
finalization time. The resume fixture kept bitwise parity while releasing
all pinned allocations. The actual 8B load/readback probe released
12.87 GB of pinned allocations in 1.03 s after checking all 451 tensors.
See `outputs/local-final-apertus-qualification-20261120/direct-packed-8b-teardown/`.

`--local-zero3-adam-pin-moments-mib` sets a dense-size budget for pinning
compressed CUDA moment payloads on host. The trainer selects complete
RAM-backed subgroups within the budget. A warm update reuses a pinned
payload when its capacity fits the newly encoded tile. The block index
has a fixed size per tile and stays pinned and reusable across updates.
For the pinned 8B text checkpoint, covering every host subgroup requires
32,842 MiB of dense-equivalent budget. The allocation stores the compressed
payloads and indexes.
Streamed AdamW can keep a subgroup's gradient resident on CUDA while
keeping its moments on host. On the Apertus smoke fixture, this removed
the 16 MiB whole-subgroup staging allocation and matched losses, weights,
and decoded moments through resume. See
`outputs/local-final-apertus-qualification-20261120/packed-zero3-direct-gpu-gradient-smoke/`.

`--local-zero3-defer-first-adam-moments` stores the first raw BF16
gradient for each eligible streamed AdamW tile and reconstructs the
two initial moments using the saved clipping and decay coefficients.
The second update replaces that representation with the ordinary
two-moment format. The optimization accepts dense and packed gradients.
Packed gradients are released after each subgroup updates to bound the
peak during conversion. The packed-gradient resume fixture
restored the deferred state with bitwise parity. A separate dense-gradient
Apertus fixture with pinned indexes matched the reference losses, weights
and decoded moments, and matched the uninterrupted run after resuming at
microbatch 3. See
`outputs/local-final-apertus-qualification-20261120/zero3-dense-deferred-adam-smoke/result.json`.
For dense hybrid gradients, `--local-zero3-release-final-dense-gradients`
uses separate pinned allocations and releases each CPU subgroup during the
last AdamW update of the invocation. Pair it with
`PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:16` to return large freed buffers
to the host. A CUDA fixture matched reference weights and moments bit for
bit, including after resume at microbatch 3. See
`outputs/local-final-apertus-qualification-20261120/zero3-dense-gradient-release-smoke/result.json`.
The matched 8B single-update diagnostic released all 16.17 GB of
dense host gradients and reproduced the control loss exactly. Its
fourth microbatch spent 3.27 s in forward and 10.18 s in backward.
CUDA activity included 12.92 s in kernels and 4.23 s in copies, with
3.76 s of overlap. The seven largest BF16 GEMM kernels accounted for
10.30 s. The profiled update is excluded from throughput comparisons.
See
`outputs/local-final-apertus-qualification-20261120/full-192packs-mb8-ga24-dense-deferred-profile-mb4/trace-summary.json`.
Linking GEMMs to the operations that launched them attributed 2.61 s
of the microbatch to replaying 192 decoder linear projections during
backward. Other backward GEMMs took 5.38 s. See
`outputs/local-final-apertus-qualification-20261120/full-192packs-mb8-ga24-dense-deferred-profile-mb4/recompute-gemms.json`.
On an 88.1M-element
Apertus projection, first-update state fell from 250.76 MB to 125.54 MB,
and final weights and moments matched after three updates. The calibrated
47 GiB launch threshold applies to the two-update no-spill qualification
and retains an 8 GiB stop reserve. See
`outputs/local-final-apertus-qualification-20261120/packed-8b-timing/deferred-adam-runtime-calibration.json`.

`--local-zero3-packed-gradient-duplex` fuses BF16 addition with decode
and overlaps packed downloads with the next tile's upload. The Apertus
MLP-shaped probe fell from 11.48 to 9.50 ms with the same pinned storage.
The two-stream regression and native ZeRO-3 resume fixture verified
bitwise parity. See
`outputs/local-final-apertus-qualification-20261120/gradient-duplex-probe/`.
The duplex path reserves 0.5% of the raw tile size on initial allocation
and adds 2% if a tile grows. In the 24-microbatch MLP projection probe,
peak pinned storage fell from 129.37 MB to 126.62 MB, with no growth or
dense fallback. Run reports include unused packed capacity before the
last optimizer update. See
`outputs/local-final-apertus-qualification-20261120/packed-gradient-reserve-probe/`.

The no-spill launcher can also use six packs over 32 microbatches or
four packs over 48 microbatches. Both retain the 192-pack effective
batch. Their GPU gradient budgets are 7 and 10.5 GiB, with projected
host savings of 4.25 and 6.52 GB from the measured 8B subgroup layout.
The three schedules have identical ordered request IDs, tokens, and
labels for both updates. The six- and four-pack options wait for
43 and 41 GiB of available RAM, respectively, with an 8 GiB stop
reserve.

With compressed Adam enabled, `--local-zero3-adam-prefetch-mib` limits
the bytes submitted for read-ahead before the last microbatch and before
decoding each next CPU tile. The trainer uses Linux `MADV_WILLNEED` on
interior payload pages and reports the advised bytes, errors, and
pre-microbatch submission time. The hints preserve the moment format on
resume and provide no residency guarantee.
On a two-update CUDA ZeRO-3 fixture, enabling read-ahead preserved the
step losses, final weights, and decoded Adam moments bit for bit. The
interrupted run resumed at microbatch 3 and reproduced the continuous run.
The 8B read-ahead configuration still needs a matched throughput measurement.
Full checkpoint and restart were checked on a CPU fixture and a small BF16
CUDA ZeRO-3 fixture. The CUDA check suspended the shared pinned gradient
buffers during both save and restore and verified bitwise-identical final
weights after the resumed update. Synthetic resume now initializes the
shared gradient views with a scalar placeholder and allocates the full
pinned buffer only after loading the checkpoint. The synthetic restart path
also releases the shared gradient buffer, about 16 GiB for Apertus 8B, before
gathering the final export. A small CUDA fixture verified that the export
still matched the weights gathered before release, including after resume.
For a single-rank synthetic resume, pass `--qualification-restart-reference`
with the completed reference run directory alongside `--resume` and
`--qualification-intermediate-checkpoints`. The trainer compares each live
BF16 CPU partition with the reference safetensors using the same tolerances
as `check-restart`. It writes `restart.json` with the maximum weight difference
and both run digests. The reference still writes its regular export. This
avoids a second 17.2 GB export and a full-model gather in the resumed run.
For that local ZeRO-3 check, `--qualification-skip-base-weight-load` can
construct the model only from config. Source files still pass the same
SHA-256 verification. The native restart must then load every master
partition with the expected shape and dtype. A small BF16 CUDA Apertus
fixture, with its base tensor file unavailable at resume, reproduced the
reference's remaining losses, model buffers, and final weights exactly.
The 8B full-weight restart reference completed two distinct 40-pack updates
and committed checkpoint 1 at pack 40, request `720`. On the shared host,
the optimizer archive took 1,286.69 s to write and export/finalization took
252.94 s. The two updates took 165.07 s and 511.69 s, with host paging
during the second update. The reference reached 12.53% useful training MFU
and 3.69% end-to-end MFU, with 8.93 GiB peak allocated VRAM and 58.75 GiB
peak trainer RSS. The matched restart comparison uses this exported reference.
The resumed run started at pack 40 and reproduced the second update's loss
exactly. All 451 tensors passed the restart tolerance against the
uninterrupted export, with a maximum absolute difference of `1.75e-5`.
The resume and export comparison took 456.35 s, including a 257.00 s update.
The all-file-backed run reserved 34.44 GB and spent substantial time in
filesystem writeback. Its peak trainer RSS fell by 26.39 GiB. Both runs
used the same packs and had a maximum loss difference of 0.00024.
The capped run file-backed two whole subgroups using 6.18 GiB. Its second
loss differed from the earlier retained-state run by 0.00033. The retained
comparisons used the same data and had different host paging conditions.
The 8 GiB cap reached 23.51% useful MFU on the second update, compared with
21.43% using all file-backed moments and 11.30% keeping all moments in RAM.
Stock and file-backed CPU Adam matched bitwise after serialized resume on
a small CPU check.
An offline lossless codec probe sampled 14 MiB of BF16 Adam moments from
the real step-one 8B checkpoint. It preserved each value's sign and
mantissa and encoded block-relative exponents. The codec round-tripped
the samples and all 65,536 BF16 bit patterns exactly. It used 73.28% of the
raw sample size. On a 112 MiB working set formed by repeating the sample,
eight CPU threads encoded at 14.95 GB/s and decoded at 13.47 GB/s, measured
against the original byte count. Those timings exclude allocation and use
preallocated output buffers. The codec has yet to run inside the optimizer.

¹ The initial all-file-backed run timed end to end through the run report.
The process took about 175 s more to exit and reclaim its files. Including
process startup and exit, useful MFU was at most 11.17%. The trainer now
closes its moment files before recording end-to-end time.
The capped run's reported 19.73% includes closing the moment files.
The full launch-to-exit observation gives at most 16.43% useful MFU.

On the same 40-pack cold update, four-pack attention and MLP-up
recomputation and four-pack alternate-layer recomputation exceeded VRAM.
Two packs per microbatch ran in 102.00 s at 41.58% useful MFU with
`attention+mlp-up` versus 112.23 s at 37.79% with whole-layer recomputation.
The two scopes peaked at 21.31 GiB and 7.14 GiB allocated, respectively.
The `mlp` scope recomputes the whole feed-forward block while retaining
attention activations. At two packs per microbatch it took 113.03 s at
37.52% useful MFU and peaked at 18.43 GiB allocated with 31 allocation retries.
At four packs it exceeded VRAM with both 140-million and 50-million-element
parameter prefetch budgets.

At five packs, retaining activations for four layers with interval `-8` took
88.66 s at 47.83% useful MFU. It used 18.75 GiB allocated VRAM and had
22 allocation retries. The matched whole-layer run completed in 83.80 s
with zero retries. A later run with direct loading and fused AdamW used
`layer+attention` at interval `-8`. It took 91.77 s at 46.21% useful MFU,
with 16.87 GiB peak allocated VRAM and 12 allocation retries. Its matched
whole-layer control took 81.96 s with zero retries. The absolute loss
difference was `1.37e-4`.
Offloading the 28 whole-layer inputs in the same hybrid run lowered peak
allocated VRAM from 16.87 to 12.72 GiB and reduced allocation retries from
12 to zero. The loss matched the hybrid run and the step took 112.77 s
at 37.61% useful MFU. Raising the process-local pinned cache limit to 192 MiB
and lowering its rounding threshold to 64 MiB produced a 125.64 s step,
50.80 GiB peak trainer RSS, and five CUDA allocation retries.
Using 16 host threads for whole-layer recomputation
took 94.11 s at 45.07% useful MFU.
A six-pack microbatch with four packs in the final microbatch covered the
same 40 packs in 87.97 s at 48.21% useful training MFU. It peaked at
12.67 GiB allocated VRAM and encountered six allocation retries.
At five packs, increasing the ZeRO-3 reuse distance from zero to 140 million
elements took 89.07 s at 47.62% useful training MFU, with zero allocation retries.
On the same 40-pack update, the 2 GiB residency budget kept 1,069,822,016
parameter elements resident. Loss was identical, and the run recorded seven
CUDA allocation retries versus zero for the baseline. Checkpoint verification
took 97.26 s versus 10.44 s for the baseline, so end-to-end MFU also reflects
different storage conditions. The trainer retains the baseline residency setting.

The 16-pack LoRA run's warmed second step reached 60.71% LoRA-specific
useful MFU. On the matched 12-pack update, two and three packs per
microbatch reached 60.80% and 61.01% in 13.98 s and 13.93 s respectively.
The mixed-length profile also fit at three packs with no allocation
retries and unchanged frozen parameter versions. Each 12-pack update
covered 111 examples, 48,384 input tokens, and 20,751 supervised tokens.
Checkpoint verification took 112.80 s in that run.
Four packs exceeded available VRAM. On actual 8B, both two-pack and
three-pack LoRA resumed from checkpoint 1 and finished checkpoint 2
with maximum adapter differences of 1.76e-5 and 1.78e-5 from their
continuous runs. Both exports reloaded on CUDA against the pinned checkpoint.
Multiplying the fused-loss chunk size by two did not pass the comparison
tolerance for adapter weights.

Use `distill compare-synthetic-runs --reference RUN_DIR --candidate RUN_DIR`
to verify the starting weights, dataset and pack-order fingerprints, effective
batch size, and work per update before comparing local synthetic runs. It
reports supervised throughput, training and end-to-end MFU, per-step MFU
and times, peak allocated and reserved VRAM, and trainer RSS. It also shows
the maximum step loss difference. Compare the same update window when
one run pays more compilation or other first-step overhead.

The 192-pack serial control used
`full-cold-192packs-mb8-ga24-staged128m-serial.command.json` under
`outputs/local-final-apertus-qualification-20261120`. The fastest
recorded 40-pack single-update full diagnostic used
`full-cold-mb8-ga5-fused-verify-during-load-staged-grad128m-duplex.command.json`
under `outputs/local-final-apertus-qualification-20261120`. It used the
OpenMP settings below and
`PYTORCH_ALLOC_CONF=backend:native,pinned_max_cached_size_mb:16,expandable_segments:True`.
Use a fresh output path for a repeat. The following commands cover the
five-pack cold control, the fastest retained-state run, and the two
LoRA configurations.

```sh
OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE \
PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:16,expandable_segments:True \
  .venv/bin/torchrun --standalone --nproc-per-node=1 -m genealogy_artifacts.distill train \
  --text-checkpoint data/apertus-final-text-1519de0 --backend zero3-local \
  --local-bf16-optimizer --local-zero3-share-bf16-weights --local-zero3-share-bf16-gradients \
  --local-zero3-subgroup-elements 500000000 --local-zero3-prefetch-elements 140000000 \
  --local-zero3-live-elements 400000000 --local-zero3-reuse-elements 0 \
  --local-reduce-bucket-elements 8388608 --synthetic-packs 40 --micro-batch-packs 5 \
  --accumulation 8 --epochs 2 --steps 1 --checkpoint-every 1 --discard-cold-adam-state \
  --local-zero3-fused-cpu-adam --local-zero3-direct-weight-load \
  --loss fused --xielu compiled --compiled-rmsnorm --gradient-checkpointing \
  --out outputs/qualify-final-8b-full-cold

OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE \
PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:16,expandable_segments:True \
  .venv/bin/torchrun --standalone --nproc-per-node=1 -m genealogy_artifacts.distill train \
  --text-checkpoint data/apertus-final-text-1519de0 --backend zero3-local \
  --local-bf16-optimizer --local-zero3-share-bf16-weights --local-zero3-share-bf16-gradients \
  --local-zero3-subgroup-elements 500000000 --local-zero3-prefetch-elements 140000000 \
  --local-zero3-live-elements 400000000 --local-zero3-reuse-elements 0 \
  --local-reduce-bucket-elements 8388608 --synthetic-packs 40 --micro-batch-packs 4 \
  --accumulation 10 --epochs 2 --steps 2 --checkpoint-every 1 --qualification-weight-digest \
  --local-zero3-fused-cpu-adam --local-zero3-direct-weight-load --local-zero3-compressed-adam \
  --local-zero3-gpu-gradients-mib 4096 --local-zero3-gpu-adam-moments-mib 2048 \
  --loss fused --xielu compiled --compiled-rmsnorm --gradient-checkpointing \
  --out outputs/qualify-final-8b-full-retained

OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE \
  .venv/bin/python -m genealogy_artifacts.distill train --text-checkpoint data/apertus-final-text-1519de0 \
  --method lora --backend cuda-local --synthetic-packs 16 --micro-batch-packs 2 \
  --accumulation 8 --epochs 2 --checkpoint-every 1 \
  --loss fused --xielu compiled --compiled-rmsnorm --gradient-checkpointing \
  --out outputs/qualify-final-8b-lora

OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE \
  .venv/bin/python -m genealogy_artifacts.distill train --text-checkpoint data/apertus-final-text-1519de0 \
  --method lora --backend cuda-local --synthetic-packs 12 --micro-batch-packs 3 \
  --accumulation 4 --epochs 2 --checkpoint-every 1 \
  --loss fused --xielu compiled --compiled-rmsnorm --gradient-checkpointing \
  --out outputs/qualify-final-8b-lora-three-packs
```

## Capability benchmarks

The pinned final 8B run logs verify 10 distinct scored examples each for
MMLU-Pro, Omni-MATH, and SWE-bench Verified, and nine for Arena-Hard-Auto.
Tau-bench Text v1 has eight scored airline cases plus two scored smoke
cases with a 24-step cap. Earlier runs cover MATH-500, GPQA Diamond, and
IFBench. The local evidence index is
`outputs/local-final-apertus-qualification-20261120/eval-smoke/coverage.json`.

Install the Inspect runtime separately from the training environment:

```sh
uv tool install inspect-ai==0.3.291 \
  --with 'openai>=2,<4' \
  --with 'inspect-evals[swe-bench]==0.29.0' --with swebench==3.0.15 \
  --with math-verify==0.9.0 \
  --with 'ifbench @ https://github.com/allenai/IFBench/archive/488918665d53f867fa908a293769ec6e71e74aec.tar.gz'
```

Point the runner at an OpenAI-compatible inference server hosting the checkpoint.
To evaluate a local checkpoint, install the serving extra and start the loopback
server in a separate terminal. The local server supports text evaluation for
Apertus 1.5, Gemma 4 12B and 31B, GPT-OSS 20B and 120B, and Llama 3.1 70B. The
checkpoint needs its tokenizer and the chat template used for evaluation.

```sh
uv sync --locked --inexact --extra serving
uv run --no-sync distill serve --checkpoint /scratch/model/weights --model-alias student
OPENAI_API_KEY=local uv run --no-sync distill benchmark math-500 --model openai/student \
  --model-base-url http://127.0.0.1:8000/v1 --log-dir outputs/eval/student
```

The local server accepts the resolved absolute checkpoint path as its model ID.
Use `--model-alias` when a benchmark requests a fixed model name. The alias
routes to that checkpoint on both Chat Completions and Responses endpoints.
`GET /v1/models` reports the pinned model or its alias and can check readiness
before starting a benchmark.
CUDA serving defaults to BF16 with PyTorch SDPA. GPT-OSS uses eager attention
to preserve its learned attention sinks, and its responses use Harmony parsing.
Use `--device auto` to let Transformers place larger checkpoints across
devices. This option uses standard generation.
For tool-use benchmarks, the endpoint must return structured tool calls.
Use a tool-capable endpoint for Llama 3.1 unless the local tokenizer ships a
compatible response template.

On supported single-GPU checkpoints, `--continuous-batching` uses paged SDPA.
Adjust the batching token cap with `--max-batch-tokens`, and control evaluator concurrency
with `--max-connections` and `--max-samples`.
Use `--inspect-max-tasks N` with `benchmark` to overlap small Inspect tasks
that leave model connections idle. Inspect caps each task's active samples
with `--max-samples` and controls model request concurrency with
`--max-connections`. In a loopback test with six samples each from Omni-MATH
and MMLU-Pro, two concurrent tasks reduced the request span from about 3.0 s
to 2.0 s with the same 18 requests and per-sample scores. The loopback server
added 0.9 s per response to measure scheduling overlap.
[Inspect parallelism](https://inspect.aisi.org.uk/parallelism.html)
Use `--cache-page-size` to tune the KV cache. Smaller pages let paged SDPA
reuse shorter shared prompt prefixes.
Set `--cache-memory-fraction` to limit the share of remaining GPU memory
the continuous batcher budgets for its cache and associated buffers.
Use `--compiled-xielu` to apply the same compiled activation during serving.
Use `--no-prefix-cache` to disable prefix sharing for a controlled comparison.
On the RTX 4090, alternating runs of an eight-layer, width-512 BF16
Apertus fixture improved greedy decoding from 3,999 to 4,715 tokens/s
with compiled xIELU. The fixture used paged SDPA, 96 prompts, 32 generated
tokens per prompt, and disabled prefix sharing. Generated token IDs matched.
Serving uses reference RMSNorm. In a separate fixed-batch CUDA generation
test with a randomly initialized eight-layer, width-512 model, compiling
RMSNorm changed 73 of 512 generated token IDs and did not improve decode
time. Repeated runs within each implementation returned identical IDs.
On the final 8B checkpoint, GPQA Diamond and IFBench each completed a
three-sample loopback smoke run. A paged SDPA repeat of the same three
greedy IFBench samples produced different completions for all three.
The strict and loose scores matched on those samples. Record the serving
backend when comparing evaluation results.
Continuous batching uses one decoding configuration per server process.
Each request can set its token limit and EOS tokens. Use a fresh server for
evaluation groups with different sampling settings, or omit
`--continuous-batching` to allow sampling settings to vary by request.
The server converts Apertus tool-call arrays into OpenAI function calls and
stops generation at the tool-call terminator so the evaluator can run the tools
and return their results.
It combines system and developer messages into one leading system message
for the Apertus text template. User, assistant and tool turns keep their order.

```sh
OPENAI_API_KEY=local uv run --no-sync distill benchmark math-500 mmlu-pro gpqa-diamond ifbench \
  --model "openai/$(realpath outputs/4090/weights)" \
  --model-base-url http://127.0.0.1:8000/v1 --inspect-chat-completions \
  --log-dir outputs/eval-smoke --limit 2
```

Remove `--limit` for a full run. MATH-500 grades symbolic equivalence on
the pinned test split in worker processes so scoring can overlap inference.
The evaluator sends the final boxed answer to the grader without copying the
full completion between processes.
Pairs of canonical integers are graded directly. On the 500 saved
completions, all 295 direct grades matched Math-Verify, including 61 unequal
integer pairs that previously went to the worker. The 61 additional grades
took a median 0.03 ms together versus 14.28 ms with warm symbolic parsing.
Other answers use Math-Verify.
The pinned grader accepted all 500 reference answers. It rejected all 311
controls made by adding one to an integer reference.
The final Apertus 8B checkpoint scored 70.0% on the full pinned split
(350 of 500). Paged SDPA used 24 concurrent requests, 64-token cache pages,
a 4,096-token batch budget, and no prefix sharing. The evaluation produced
321,170 output tokens in 975 seconds. Seven responses ended at the
4,096-token output cap.
Use `--inspect-max-tokens` to set an explicit output token limit for Inspect
benchmark generation. Inspect records the limit in the evaluation log for retry.
MATH-500, Omni-MATH, MMLU-Pro, and SWE-bench Verified reuse checksum-verified
source files from `INSPECT_EVALS_CACHE_DIR` after the first download.
MMLU-Pro uses a reproducible question order so limited runs retain their
question selection on retry.
Its Parquet loader reads the six fields used by the upstream sample
converter. All 12,032 samples matched the full-column load, including
the source order and the default shuffled order.
For a standalone MMLU-Pro run, exact numeric `--inspect-sample-id` selectors
and `--limit` restrict which rows the loader converts to Inspect samples.
The original seeded order is preserved. For eight selected IDs, median task
load fell from 330 ms to 23 ms. For a ten-row shuffled prefix it fell from
316 ms to 23 ms. Both timings use eight paired loads of the cached split.
For limited runs, the loader now reads only Parquet row groups that cover
the sampled positions or requested numeric IDs. On the pinned split, median
row selection fell from 16.2 to 12.9 ms for the shuffled ten-row prefix and
from 15.3 to 12.6 ms for the ten scored IDs. Both selections reproduced
the exact Inspect samples and order from the full task.
IFBench reports strict and loose accuracy over prompts
and over individual instructions.
For the pinned NLTK version, the verb-prefix check stops sentence segmentation
once it has the tokens needed by the tagger. Replaying all 300 saved responses
reproduced every prompt and per-instruction score. Median scoring time for the
six affected responses fell from 1.90 ms to 1.09 ms over ten paired trials.
The final Apertus 8B checkpoint completed all 300 IFBench samples with
paged SDPA, 24 requests in flight, 64-token cache pages, prefix sharing
disabled, and a 4,096-token output cap. The run took 399 s and generated
87,709 tokens. Strict and loose prompt accuracy were 35.7% and 39.3%, and
strict and loose instruction accuracy were 38.1% and 41.9%. Eight responses
ended at the output cap.
SWE-bench Verified uses the upstream Inspect task and requires Docker and its
per-instance execution environments. Tune `--max-sandboxes` independently of
HTTP concurrency when running SWE-bench. Repeat `--inspect-sample-id` to
select exact instances. Standalone exact-ID requests and `--limit` create
sandbox specifications only for the selected rows. On the cached pinned
split, ten exact IDs loaded in 28.5 ms and a ten-row prefix in 20.7 ms,
compared with 92.8 ms for all 500 rows. The selected samples and sandbox
specifications matched the original loader. With `--inspect-sandbox-prebuilt`,
Inspect fails at startup if a selected image is missing. With paged SDPA
and one local sandbox at a time, the pinned 8B checkpoint scored all nine
selected Astropy cases in about 15 minutes including server startup. The
previous run adds a tenth scored case. All ten received zero, with no
execution errors across the scored cases.
MMLU-Pro uses the pinned test split
and the zero-shot chain-of-thought prompt from Inspect. GPQA Diamond uses a
checksummed CSV and defaults to Inspect's four epochs. Set `--gpqa-epochs 1`
for a single pass. The override applies only to GPQA Diamond.
The final Apertus 8B checkpoint scored 24.7% (49 of 198) in one pass
with paged SDPA, 24 concurrent requests, and the 4,096-token output cap.
Inspect parsed a choice from 177 responses. Twenty capped responses and
one response that stopped earlier had no parseable choice. The evaluation
took 1,012 seconds and generated 177,349 output tokens.

Resume an interrupted Inspect task from its local log with
`uv run distill benchmark-retry outputs/eval/my-run.eval --max-connections 8`.
Inspect preserves completed items and uses the task, model and scorer settings
recorded in the log. Only resume logs from your own trusted evaluation runs.
When a log's header confirms complete scoring, the wrapper reuses that log
directly. When Inspect's Python environment can be identified, the wrapper
checks all requested headers in one process without loading transcripts.
For long Inspect agent runs, use `--inspect-checkpoint turn:10` to save
in-progress samples every ten turns. Pass the same trigger or checkpoint config
path to `benchmark-retry` so Inspect can find the saved state.
The runner checks each terminal Inspect task status and exits with an error
when a task fails or a terminal record is missing. The emitted `done` record
lists the log path for each task.

[Inspect Evals](https://inspect.aisi.org.uk/evals/) ·
[IFBench](https://github.com/allenai/IFBench) ·
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

For Omni-MATH, pass a judge explicitly. The task uses the pinned test set
and the authors' GPT evaluation prompt. A standalone `--limit` or exact
`--inspect-sample-id` selection loads only the requested samples, preserving
the original IDs and ordering. For `--limit 10`, median task construction
fell from 34.8 ms to 6.7 ms over twelve paired loads of the cached split,
including checksum verification. A judge other than GPT‑4o
can produce different results from the published leaderboard. Use
`--omni-judge-base-url` to route the judge to a separate endpoint.

```sh
uv run distill benchmark omni-math --model openai/apertus \
  --model-base-url http://localhost:8000/v1 --omni-judge openai/local-judge \
  --omni-judge-base-url http://localhost:8001/v1 --inspect-chat-completions \
  --log-dir outputs/omni-math --limit 2
```

Use the upstream τ-bench 2.0 runtime and its pinned text-v1 task pack.
The official runtime records the per-cell results, simulator settings, and
resumable trajectories. Leave domain and language unspecified for the full
18-cell benchmark. The wheel does not bundle the task assets. Set
`--tau-data-dir` (or `TAU2_DATA_DIR`) to the `data` directory of the
same pinned checkout, containing `tau2/benchmarks/text.json`.
Set `--tau-workers` to distribute the task matrix across worker processes.
`--max-connections` caps active simulations across the workers.
Run the same command with the same output directory to resume completed cells.
Only one controller can write to an output directory at a time.
The wrapper checks scored coverage of the requested scope before returning
success, including for a sample or a slice of the official matrix.
Use `distill benchmark-tau-score --results MATRIX_DIR --tau-python "$TAU_PYTHON"`
to recompute the official and requested-scope summaries from saved trials.
Set `--tau-data-dir` if the pinned runtime needs the checkout's task assets.
This path reads the original frame and results and makes no model requests.
`all_requested_trials_scored` is true only when every requested trial has a score.
Repeat `--tau-task-id` to select exact released task IDs within one domain and
language.
For a bounded smoke run, set `--tau-max-steps` with `--tau-task-id` or
`--limit`. This changes the simulation conditions, so use a separate log
directory for the capped run.
Set `--tau-agent-max-tokens` to give the agent an explicit per-turn generation
budget. A turn that exhausts its budget during reasoning can leave the
orchestrator without a message or tool call.
By default the runner uses the released preset's user simulator. For a local
smoke test or a custom simulator, select it with `--tau-user-model` and, for a
custom endpoint, `--tau-user-base-url`. The simulator model is part of the
scoring configuration. Set `--tau-communicate-judge` and
`--tau-communicate-judge-base-url` to route the semantic communication judge
to a local endpoint too. Changing the judge changes the scoring conditions.
The retail cells use a separate natural-language assertion judge. Use
`--tau-assertion-judge-base-url` to route its requests to a local endpoint.
The endpoint must accept the pinned runtime's requested model ID
`gpt-5.4-mini-2026-03-17` on the Responses API. Set explicit endpoints for the agent, simulator,
and communication judge where applicable. Keep the assertion endpoint record
next to the output directory when resuming the run.

```sh
uv tool install --python 3.12 \
  'tau2 @ git+https://github.com/sierra-research/tau2-bench@c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4'
uv run distill benchmark tau-bench-text-v1 --model openai/apertus \
  --model-base-url http://localhost:8000/v1 --log-dir outputs/tau-text \
  --tau-data-dir "$TAU_CHECKOUT/data" --tau-domain retail --tau-language en --limit 2 --dry-run
```

Arena-Hard-Auto uses the official v2.0 generator, pairwise judge and scoring
scripts. Use upstream commit `196f6b826783b3da7310e361a805fa36f0be83f3`,
its benchmark assets and its Python requirements. In the checkout, set
`model_list` to the single candidate in both generation and judgement YAML files.
Put the candidate and judge API settings in a private endpoints file. HTTP
generation and judging use each endpoint's `parallel` setting up to
`--max-connections` and reuse OpenAI client connections within each phase.
Both OpenAI adapters honor the selected endpoint's `api_base` and `model_name`.
Generation reads the selected candidate's answers. Judging loads that
candidate, the benchmark baselines, and the candidate's saved judgments.
Answers and judgements are stored under the checkout's `data/arena-hard-v2.0`
directory. To use `distill serve`, set the candidate's `api_type` to `openai`
and set its endpoint's `api_base` to the loopback `/v1` URL and `model_name`
to the resolved absolute checkpoint path. The candidate key remains the
alias used in `model_list` and `--model`.

```sh
uv run distill benchmark arena-hard-auto --model apertus-checkpoint \
  --arena-checkout "$ARENA_CHECKOUT" --arena-python "$ARENA_PYTHON" \
  --arena-endpoints "$ARENA_ENDPOINTS" --arena-phase answers --log-dir outputs/arena
```

Run with `--arena-phase judge` to collect both prompt orders, then
`--arena-phase score` to compute results from the saved files. Scoring needs no
endpoint configuration. It reads the selected candidate's judgment file
and scores the current question IDs for the selected category. Repeat
`--arena-question-id UID` to use an exact subset for generation, judging, or
scoring. Scoring intersects those IDs with `--arena-category` and passes
only those judgment rows to the upstream verdict conversion. Scoped resume
preserves saved rows for prompts outside the selected IDs.
The wrapper checks that all candidate
and baseline answers exist before judging and that the selected category has
two valid verdicts per prompt before scoring. Use `--arena-category creative_writing`
for the creative-writing results. Scoring retains the upstream score mapping
and 100-round bootstrap while reusing per-model score arrays across rounds.
Rerunning HTTP generation or judging reuses usable rows. If a row is incomplete or
unusable, the wrapper preserves the original file and retries that UID. Judging
checks that both saved prompts match the current questions, answers and template.
It retries both orders for incomplete or stale pairs. Scoring performs the same
check when the candidate and baseline answer files are available.

[Omni-MATH](https://github.com/KbsdJames/Omni-MATH) ·
[τ-bench text-v1](https://github.com/sierra-research/tau2-bench/blob/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4/docs/running-the-benchmark.md) ·
[Arena-Hard-Auto](https://github.com/lmarena/arena-hard-auto/tree/196f6b826783b3da7310e361a805fa36f0be83f3)

### Transfer evaluations across student checkpoints

The transfer runner uses BFCL multi-turn (800 cases), IFBench (300 cases), and
one pass of GPQA Diamond (198 cases). It pins the revisions listed in the
challenge and non-challenge Hugging Face collections, including the two
challenge subcollections. It uses greedy decoding and a 4,096-token generation
limit and checks that every model sees the same case IDs. BFCL uses the four
standard multi-turn categories in [Inspect Evals](https://inspect.aisi.org.uk/evals/).

```sh
evaluator="$HOME/.cache/model-genealogy-transfer/evaluator"
uv venv --python 3.11 "$evaluator"
uv pip install --python "$evaluator/bin/python" \
  inspect-ai==0.3.295 'inspect-evals[bfcl]==0.30.0' 'openai>=2,<4' \
  'ifbench @ https://github.com/allenai/IFBench/archive/488918665d53f867fa908a293769ec6e71e74aec.tar.gz'
uv sync --locked --inexact --extra serving

transfer_root=/scratch/genealogy-transfer
uv run --no-sync python -m scripts.evaluate_transfer --root "$transfer_root" plan
jq -r '.models | keys_unsorted[]' "$transfer_root/models.json"
```

The plan reads metadata only. Use a new manifest path with `--manifest` to
refresh the collection at a later date. `prepare` uses the revisions from that
manifest and links existing safetensors into a loadable checkpoint without
copying the weights. Weights-only Gemma, Apertus, and Llama releases use
compatible pinned tokenizer and model metadata. The Llama metadata requires
Hugging Face access to the pinned Meta release. The local server supports
Llama's JSON function calls on the non-streaming Chat Completions path used by
BFCL.

Use `--only LABEL` on both commands to stage and evaluate selected models on
scratch. Repeat it to compare several models, or omit it for the whole manifest.
The server loads one model at a time. Use `--device auto` when a model needs
multiple GPUs. Each run records Inspect logs and a matched `summary.json`.
Pass `--smoke` to score one case per benchmark in a separate output directory.

```sh
transfer_label=$(jq -r '.models | keys_unsorted[0]' "$transfer_root/models.json")
uv run --no-sync python -m scripts.evaluate_transfer --root "$transfer_root" \
  prepare --only "$transfer_label"
uv run --no-sync python -m scripts.evaluate_transfer --root "$transfer_root" \
  run --only "$transfer_label" --inspect "$evaluator/bin/inspect" \
  --out outputs/transfer-smoke --smoke
```

To plan a custom roster, provide one or more `--model LABEL=SOURCE` entries
with local checkpoint paths or Hugging Face identifiers such as
`owner/repo@revision`. `--collection SLUG` selects one or more custom collections.
For other weights-only exports, use `--metadata LABEL=SOURCE` to supply the
compatible model configuration and tokenizer.

## Agentic distillation

The offline qualification starts with one logged Dolci call and one native
ScienceWorld episode. Each fixture also has a failing rollout. The verified
targets can be loaded as `kind: frozen` with the same post-training cache
command used for text datasets. The first local run is under
`outputs/agentic-offline-slice`.

```sh
synth agentic plan --ledger run.sqlite --spec spec.json --manifest tasks.json \
  --held-out held-out.json --references references.json
synth agentic plan --ledger run.sqlite --spec spec.json --manifest tasks.json \
  --held-out held-out.json --references references.json --approved-spec-sha256 "$approval"
synth agentic run --ledger run.sqlite --approved-spec-sha256 "$approval" \
  --offline-replies replies.json
synth agentic status --ledger run.sqlite
synth agentic freeze --ledger run.sqlite --out frozen-agentic --context 8192 \
  --view "apertus-8b=$tokenizer"
posttrain student-recipe.yaml --prepare-sft-cache prepared-cache
```

The first `plan` command previews the spec digest in read-only mode.
Version 1 specs bind the canonical task, exclusion and reference digests. The
teacher receives the conversation prefix and available tool schemas. An offline
run also binds the fixture reply digest. Replies are keyed by teacher, task ID
and turn ordinal as `large/task-id/0`. ScienceWorld requires
`scienceworld==1.2.3`, its pinned JAR, and Java. The fixture used OpenJDK 11.

Knowledge Agent records complete teacher replies as `judge_pending`. Its
Decisions rubric checks whether the candidate is an appropriate next step.
Equivalent tool calls and harmless extras can pass. Only a valid binary
`pass` enters the trainer export, regardless of confidence.

```sh
synth agentic judge-knowledge --ledger run.sqlite --approved-spec-sha256 "$approval" \
  --max-calls 32 --max-usd 1
```

This previews the Decisions policy digest and eligible reply count. Pass that
digest as `--approved-judge-policy-sha256` to run the bounded queue. Rerunning
with the same policy reuses its stored decisions. To reassess a previously
graded cohort, use `--regrade-existing` on a private working ledger copy. The
command leaves the original verdict in the event history and never sends a
teacher request.

In canary mode the exact approval binds the implementation hash, manifest,
source revisions, each task's normalized prompt and schema hashes, provider
endpoint names, rates, duration bounds, cost ceilings, and the absolute
`ledger_path`. Canary creation
checks the current endpoints and starts each admitted native task before paid
dispatch. The initial limit is two cases per teacher–source pair with at most
8,192 completion tokens per call. Scaling requires live qualification for each
pair. The ledger holds an ambiguous request until explicit reconciliation.
`run --reconcile-receipts` takes a JSON object keyed by the local
request ID with a `generation_id` for each entry. The command verifies provider
billing metadata for both ambiguous requests and costless receipts. When only
billing metadata is available, the episode is recorded as receipt unavailable.
Initial runs admit primary rows and leave approved reserves inactive.

Pass one `--view STUDENT=TOKENIZER` for each student. Supported student names are
`apertus-8b`, `gemma-4-12b`, `gemma-4-31b`, `gpt-oss-20b`, and
`gpt-oss-120b`. The frozen report records the row count, label count and
checksums. Each student has independent `-large` and `-inkling` views. Set
`num_samples` from the selected view and use its `recipe_sha256` as
`approved_recipe_sha256`. `--curricula` selects GPT-OSS curriculum views from
the same projected trajectories and reports any remaining shortfall by source.

Dolci and ScienceWorld have passed the full offline cache path. ALFWorld,
single-user-turn ToolSandbox and AppWorld have passed native success and failure
fixtures. Canary admission currently covers Dolci and ScienceWorld. A Dolci
manifest entry includes a `source_record` with the local pinned Parquet shard `path`,
zero-based `shard`, row number `row`, and message `ordinal`. The canonical
upstream ID is `dolci:SHARD:ROW`, and the family is the canonical digest of the
source messages prefixed with `dolci:`. ScienceWorld uses
`scienceworld:TASK:VARIATION` as both its upstream and family ID.
The xLAM, AReaL SFT and Knowledge Agent parsers have contract fixtures.
The shared τ² worker, LeanDojo, repo-repair runners, production image locks,
and combined text and agentic launch qualification remain open.
