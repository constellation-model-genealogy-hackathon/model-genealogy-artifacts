# Apertus model genealogy artifacts

Private organizer repository for synthetic data, full-weight hard distillation and blind Hugging Face text exports. `configs/cohort-v1.yaml` drives both commands. [Review the proposed cohort](COHORT_REVIEW.md).

## Set up and review

```sh
uv sync --locked --python 3.11
uv run synth review
uv run synth manifest --recipe held-balanced --out data/manifests/held-balanced
```

The manifests contain reference answers. Keep them and the SQLite response store on organizer storage. Manifest preparation only reads pinned source Parquet files. The sources are GSM8K under MIT and SciQ under CC BY-NC 3.0. Preserve their attribution and use terms when handling derived data. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [SciQ](https://huggingface.co/datasets/allenai/sciq)

**Generation, dataset freezing, training and export require organizer approval of the recipe SHA-256 shown in the review.** Pass that approved value through `--approved-recipe-sha256`. The proposed budget is 65,536 supervised tokens per fine-tuned model. Independent reference targets cleared that budget in source-only preflight. Joint teacher acceptance and the available token margin are pending. The first cohort reuses two teacher routes across recipes.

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

- Use one response store for all recipes. `collect` can import a JSONL file using `--import-file`, or call the configured endpoint with a bounded `--live-requests` count. Independent targets come from the pinned sources. Collecting without the live flag issues zero teacher requests.
- Import rows specify `request_id`, `status`, `final`, `visible_reasoning`, `actual_model`, `actual_provider` and `generation`. The `generation` object carries `endpoint`, `provider_route` and `parameters`. Include the upstream response ID, finish reason and usage when available. Status is `complete`, `incomplete` or `invalid_format`.
- SQLite claims prevent two collectors from issuing the same request concurrently. After an ambiguous interruption, reconcile the stable request ID with the provider. Use `synth retry` only once the original collector has stopped and any provider response has been reconciled. A completed result can be imported using that same ID.
- For each shared-family group in the recipe, supply the other two manifests with repeated `--match-manifest` flags. Freeze intersects verified families and gives each common family the same supervised-token allocation in all three models. Where a quota shortens supervision, the mask preserves the answer suffix. Frozen rows retain full visible responses and the exact training labels.
- `dataset.json` records candidate mix, verifier dispositions, realized example and supervised-token fractions, and shard SHA-256s. `account` deduplicates selected teacher outputs across datasets by request ID and adds the student exposure independently. The approval budget assumes one pass per cohort recipe.

## Prepare and qualify Apertus

Use an authorized snapshot of `swiss-ai/Apertus-v1.5-8B-base` at the recipe revision, including the two modality shards for source parity. The Hub currently gates the snapshot files. Extraction checks all source hashes and writes the text backbone, exact LM head and pinned tokenizer. [Official checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base) · [Pinned Swiss AI implementation](https://github.com/swiss-ai/transformers/tree/0c5e12f18a5ff5c93cb1ef755aebbd557e26e884)

```sh
uv run distill extract --source-snapshot "$APERTUS_SNAPSHOT" --out data/apertus-text
uv run distill source-parity --source-snapshot "$APERTUS_SNAPSHOT" \
  --text-checkpoint data/apertus-text --report data/source-parity.json
```

For GPU qualification, use the locked environment with `uv sync --locked --extra zero3 --python 3.11`. Install FlashAttention 2.8.3.post2 for that exact Torch/CUDA build. Test the optional CUDA xIELU extension at commit `2a55f6b9efa64954bf173e63297a2b2f99741b69` and record both installed kernel versions. The Swiss AI recipe supplies the BF16 ZeRO-3 reference. This harness uses Accelerate directly for shared batch scheduling and TRL's pinned chunked NLL implementation for the loss. [Swiss AI fine-tuning recipes](https://github.com/swiss-ai/apertus-finetuning-recipes/tree/fe94ada7eb220bb8831728237a65d550901683bd) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [xIELU build instructions](https://github.com/nickjbrowning/XIELU/tree/2a55f6b9efa64954bf173e63297a2b2f99741b69)

```sh
uv run --no-sync distill qualify --recipe held-balanced \
  --data data/frozen/held-balanced --text-checkpoint data/apertus-text \
  --approved-recipe-sha256 "$APPROVED_SHA" --test-fused-xielu \
  --report outputs/numerical.json
```

The numerical check compares unpacked dense, packed dense, packed TRL chunked, and optionally packed TRL chunked with fused xIELU. Both packed paths receive explicit FlashAttention sequence boundaries. The loss uses a single denominator over all supervised tokens on all ranks and across gradient accumulation. The CPU fixture uses the same batches with a block-diagonal causal mask.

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

## Offline tests

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 uv run --locked pytest -q
```
