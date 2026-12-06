# Packed SFT with FlashAttention-4

`--attention flex_fa4` selects compiled FlexAttention for CUDA SFT.
Apertus, Llama and GPT-OSS use `BACKEND="FLASH"`. Gemma selects a backend
for each attention geometry by running packed BF16 forward and Q/K/V backward
on each rank before loading the model. The default sparse tiles are 128 × 128
on Hopper and 256 × 128 on datacenter Blackwell. Each data-parallel rank
runs a complete flattened pack.

The block mask contains separate full and partial tile lists in both
directions. The mask for partial tiles checks that the key is between the
start of the query's example and the query itself. The collator constructs
this metadata once per microbatch from the host-side sequence boundaries
and transfers it in one copy. Layers and their checkpoint recomputations
share that mask. Example positions restart at zero, and the assistant
labels and global supervised-token denominator use the existing SFT path.
Padding on an exhausted rank has one ignored token and uses its single
value directly. This preserves the zero gradients and avoids compiling an
extra singleton shape at the end of the schedule.

## Model coverage

`distill train` uses the Apertus text checkpoint. For other models, CUDA
`posttrain` SFT shares the same flattened collator and FA4 attention.
Each microbatch is bounded by both its example count and the configured
total token context. Updates use the same supervised-position fused loss
as Apertus. Install the `fa4` and `fused-loss` extras for CUDA posttraining.

- **Llama 3.1 70B** uses causal packed attention with GQA. Use a local
  BF16 checkpoint with the single-node ZeRO-3 runner.
- **GPT-OSS 20B and 120B** use the same path with separate full and
  128-token sliding-window masks. Their learned attention sinks use the
  differentiable log-sum-exp from FA4, including during checkpoint
  recomputation. ZeRO-3 requires a local BF16 checkpoint.
  [20B config](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)
  · [120B config](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- **Gemma 4 12B IT and 31B IT** load the released BF16 text tensors directly
  from a local snapshot. On H200, sliding attention uses FA4 with 128 × 64
  sparse tiles and a 1,024-token window. Global attention uses FlexAttention's
  Triton backend with 128 × 128 sparse tiles. The pinned CuTeDSL backend
  rejects 512-wide Q/K/V on SM90. Each backend must match a bounded FP32
  reference, including GQA gradients, before use. If both probes fail, SFT
  stops at preflight. Stage reports record the choice and failed probe for
  each geometry. [12B IT checkpoint](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d)
  · [31B IT checkpoint](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475)

H100 verification uses reduced, randomly initialized models with the
production Llama and GPT-OSS attention head shapes. The tests compare
packed loss and gradients against independent eager examples, including
GPT-OSS sink gradients, and execute a fused-loss optimizer update.
The ZeRO-3 CLI completed the Llama fixture and passed the GPT-OSS
stage, export, and checkpoint-resume integration test.

## Reproduction

### Gemma text distillation

Use the existing single-node `posttrain --backend zero3` entry point with a
bound recipe and the pinned local checkpoint. The 12B snapshot stores 618
trainable tensors and 48 persistent layer buffers in its text backbone. The
31B snapshot stores 772 trainable tensors and 60 persistent buffers. The
loader maps the released `model.language_model.*` names to the causal LM,
ties its input and output weights, and validates every text tensor's shape
and dtype as it streams into the partitions. Portable stage exports use
the Transformers text config and include the tokenizer and generation config.
The original decoder applies RoPE, Q/K normalization, global K=V projection,
and unit attention scaling. Fused cross-entropy applies the configured final
logit soft-cap of 30. Selected GRPO log probabilities use the same capped LM
forward as generation.

#### Four-H200 qualification

The node had four NVLink-connected H200s and used BF16 model weights with
ZeRO-3 CPU AdamW. Torch was 2.14.1+cu130, FlashAttention-4 was 4.0.0b41,
DeepSpeed was 0.20.0, and Liger was 0.8.5. Transformers was the locked
Swiss AI revision `0c5e12f18a5ff5c93cb1ef755aebbd557e26e884`. On both
released head geometries, CUDA profiling captured CuTeDSL SM90 flash forward
and backward on sliding layers and Triton FlexAttention forward and backward
on global layers. CuTeDSL on this SM90 build rejects head dimensions above
256. The sliding window is 1,024 tokens in both releases.

Each update used four packs of two independently rendered examples. The
longer example used three quarters of its pack, including 49,152 positions
at the 65,536-token pack limit. Rates below cover forward, backward, and
the optimizer for the whole node. Peak memory is the maximum on one rank
during that update. Steps 3 and 6 repeat a pack length with warm kernels.
Step 4 is the single 32,768-token measurement. The metrics command
reconstructs each rank's pack from the trainer's recorded sample IDs and
checks both token counts before calculating rates.

##### SFT time and cost estimates

Both SFT and RL estimates use the qualification rental's **$20.7723/hour for
the four-H200 node**, including its attached disk. For SFT, the train rate
covers forward, backward and AdamW. The wall rate also includes batch
preparation and step bookkeeping. Estimated hours equal the supervised-token
target divided by the unrounded wall rate and by 3,600. Estimated cost is those
hours times the node rate. [Measured counts, timings and node rate](gemma-4-qualification.json)

| Student | Pack tokens/GPU | Input tokens/s (train) | Supervised tokens/s (train / wall) | Peak GiB/GPU (allocated / reserved) | Est. hours per 100M supervised tokens | Est. cost per 100M |
|---|---:|---:|---:|---:|---:|---:|
| 12B | 4,096 | 2,769 | 1,348 / 1,343 | 16.0 / 17.0 | 20.7 | $430 |
| 12B | 32,768 | 4,986 | 2,485 / 2,482 | 37.0 / 37.7 | 11.2 | $233 |
| 12B | 65,536 | 4,280 | 2,137 / 2,135 | 64.0 / 65.4 | 13.0 | $270 |
| 31B | 4,096 | 1,216 | 592 / 523 | 28.1 / 29.7 | 53.1 | $1,103 |
| 31B | 32,768 | 2,074 | 1,033 / 962 | 66.0 / 67.4 | 28.9 | $600 |
| 31B | 65,536 | 1,707 | 852 / 777 | 111.3 / 113.5 | 35.8 | $743 |

At the 65,536-token pack limit, the approved SFT targets give the following
per-run estimates. Each 12B parent is trained once and shared by four branches.
The branch row covers the additional 100M tokens from that parent. [12B recipes](../configs/distillation/gemma-4-12b-it.yaml) · [31B recipes](../configs/distillation/gemma-4-31b-it.yaml)

| Student and stage | Runs | Supervised tokens per run | Est. time per run | Est. node cost per run |
|---|---:|---:|---:|---:|
| 12B shared parent | 2 | 1B | 130.1 h | $2,702 |
| 12B branch | 8 | 100M | 13.0 h | $270 |
| 31B, 50M per component | 1 | 200M | 71.5 h | $1,486 |
| 31B, 100M per component | 1 | 400M | 143.1 h | $2,972 |
| 31B, 250M per component | 1 | 1B | 357.7 h | $7,430 |

Across all 4.4B supervised tokens, that gives **936.6 node-hours and $19,455**
before setup, checkpoints, exports, evaluation and transfers. The fixture
supervised about half its input tokens and used one pack per rank per update.
The approved recipe targets 2,097,152 input tokens per update. Its actual
packing, supervised fraction and checkpoint cadence will affect elapsed time.
The checkpoint-inclusive measurements follow. [Shared training settings](../configs/distillation/common.yaml)

Both releases completed six optimizer updates and an independent-process
restart at update one. Before training, all four ranks matched the released
multimodal Transformers reference exactly on eight positions across all 262,144
logits per position. Both midpoint and final portable exports independently reproduced their
live post-update logits exactly. Including timed training steps and native
checkpoint saves, 12B averaged 1,998 input and 995 supervised tokens/s over
352.6 seconds. The corresponding 31B rates were 748 and 373 over 941.3 seconds.
The slowest rank took 117.5 seconds to restore 12B and 340.0 seconds to restore
31B. The fresh-run preflight required 240 GB host RAM and 333 GB scratch for
12B, and 617 GB host RAM and 860 GB scratch for 31B. During checkpointing,
the node-wide cgroup peak, including file cache, reached 1.47 TB; the node
recorded zero cgroup OOM kills.

On the small dual-layer fixtures, the maximum absolute differences between
packed and separate-example logits were 0.00989 for 12B geometry and 0.01221
for 31B geometry. Absolute mean-loss differences were 0.0000544 and 0.0000453.
Maximum absolute differences across all 27 parameter gradients were 0.00122
and 0.00107, respectively.

The 12B branch started a fresh optimizer from the trained 12B parent. The
parent reload matched on every rank. Both 2,048-token branch updates had
nonzero gradient norms (2.96 and 248.73). Its halfway and final exports
changed from the parent and reloaded exactly against their live probe logits.

The 12B EnvScaler smoke executed 15 review tool calls and two successful
native terminal calls across 16 episodes. Both terminal rewards were 1. The
other 14 episodes reached the smoke limit. One of two prompt groups had reward
variance. The trainer made one GRPO update with gradient norm 7.0233, and the
export reloaded with zero maximum probe-logit error. The rollout generated
8,553 tokens in 203.3 seconds, including native worker interactions.

The 31B smoke executed 75 review and meal-management tool calls. Six of 16 episodes
returned native terminal rewards (0.5, 0.5714, or 0.6667). Ten hit the smoke
limit. Both prompt groups had reward variance. Its single GRPO update had
gradient norm 4.8806, and the export matched the live post-update logits after
an independent reload. It generated 19,921 tokens in 313.8 seconds. The
approved EnvScaler interface asks for a JSON action. Some sampled Gemma
responses used Gemma's special tool-call envelope and triggered the existing
invalid-action response. These are optimizer and integration checks. The full
16-update continuation and held-out task performance require separate runs.

##### EnvScaler GRPO time and cost estimates

Each approved continuation uses **16 updates of 32 prompts × 8 samples**, or
4,096 training episodes per final SFT endpoint. It writes native recovery
state and a portable policy at update 8 and the final policy at update 16.
The original and learned policies each receive the full 299-case evaluation.
The campaign has eight Gemma 12B continuations and three Gemma 31B
continuations. [Production recipe](../configs/distillation/rl/envscaler.yaml)

| Student and measured hardware | Full update | Compute through 8 | Compute through 16 | Estimated 16-update compute cost |
|---|---:|---:|---:|---:|
| Gemma 12B, four H200 NVL GPUs on one host | 238.46 s | 31m 48s | 1h 04m | $20.41 at $19.26/h |
| Gemma 31B, eight H200 SXM GPUs on eight hosts | 1,523.02 s | 3h 23m | 6h 46m | $294.20 at $43.46/h |

Each row extrapolates one complete 256-episode update on a released
initializer. The 12B trial exhausted device memory during the second rollout.
Compute cost covers the measured fleet rate. A trained parent, a different
fabric, durable writes and both evaluations can change delivery time and cost.
With a combined allowance of 30 minutes for startup, both evaluations and
artifact handling, the planning totals are **1h 34m** and **7h 16m**. With a
two-hour allowance they are **3h 04m** and **8h 46m**. Full released-model
299-case evaluation times on the destination H100 clusters remain unmeasured.

The local suite passed 307 tests with 38 skips. H200 checks covered both Gemma
geometries and 22 existing packed-kernel tests. Reduced Apertus, Llama and
GPT-OSS models also completed ZeRO-3 integration checks. The [qualification report](gemma-4-qualification.json) records the per-update
throughput and memory, observed CUDA kernels, per-rank loader comparisons,
export and restart checks, and native GRPO metrics. The disposable qualification
weights were deleted after verification.

#### Commands

For a production run, the data owner supplies the reviewed freeze binding.
The binder verifies the frozen source and tokenizer checksums, binds the
approved supervised-token targets, and writes the native trainer recipe.
For example, this binds one of the 12B parents.

```bash
.venv/bin/python scripts/bind_distillation_sft.py configs/distillation/gemma-4-12b-it.yaml \
  gemma-12b-large-muse "$REVIEWED_FREEZE_BINDING" "$BOUND_RECIPE"
```

The normal SFT entry point takes the bound recipe and a stage output directory.

```bash
torchrun --standalone --nproc-per-node=4 -m genealogy_artifacts.posttrain \
  "$BOUND_RECIPE" --backend zero3 --optimizer-placement cpu --device cuda --out "$RUN"
```

These commands exercise the trainer with a separate synthetic qualification
recipe. Each GPU packs two independent examples per update. The asserted
pack lengths include the separately rendered assistant masks.

```bash
uv sync --locked --python 3.11 --extra zero3 --extra fused-loss --extra fa4
export PATH="$PWD/.venv/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
Q=scripts/qualify_gemma_sft.py
python -m pytest -q tests/test_gemma_weights.py tests/test_flex_fa4.py

for size in 12B 31B; do
  case "$size" in
    12B) revision=43c9d014b231474fa7212dbb48a762566c2b255d ;;
    31B) revision=842da3794eaa0b77d5f08bae87a17459d91ff475 ;;
  esac
  source_dir="$PWD/outputs/gemma/$size/source"
  work="$PWD/outputs/gemma/$size"
  hf download "google/gemma-4-$size-it" --revision "$revision" --local-dir "$source_dir" \
    --include '*.json' '*.jinja' '*.safetensors'
  python "$Q" reference "$source_dir" "$work/upstream.pt"
  python "$Q" kernels "$source_dir" "$work/kernel-names.json"
  python "$Q" fixture "$source_dir" "$work/fixture" --ranks 4 \
    --packs 4096 4096 4096 32768 65536 65536 --checkpoint-every 0 --export-at 3
  torchrun --standalone --nproc-per-node=4 "$Q" train "$work/fixture/sft.yaml" \
    "$work/run" --reference "$work/upstream.pt" --stop-at 1
  torchrun --standalone --nproc-per-node=4 "$Q" train "$work/fixture/sft.yaml" \
    "$work/run" --reference "$work/upstream.pt" --resume
  python "$Q" reference "$work/run/trained" "$work/reloaded.pt" \
    --compare "$work/run/trained-logits.pt"
  python "$Q" reference "$work/run/intermediate-checkpoints/trained/step-000003" "$work/half.pt" \
    --compare "$work/run/step-000003-logits.pt"
  python "$Q" metrics "$work/fixture/sft.yaml" "$work/run/report.json" --out "$work/throughput.json"
done
```

The first process exits after the trainer commits update one. The second
restores the native checkpoint, runs the remaining updates, and writes the
halfway and final portable exports. The verification wrapper compares the
live engine to an independent Transformers load before training and captures
post-update logits before each export. Per-update timing, actual pack length,
token counts and rank memory peaks are in `run/report.json`.

For the 12B parent-to-branch check, initialize a fresh optimizer from the
parent's final portable export. Retain a midpoint inside the two-update branch
and compare its final live logits with a separate Transformers reload.

```bash
work="$PWD/outputs/gemma/12B"
parent="$work/run/trained"
python "$Q" fixture "$parent" "$work/branch-fixture" --ranks 4 --packs 2048 2048 --export-at 1
torchrun --standalone --nproc-per-node=4 "$Q" train "$work/branch-fixture/sft.yaml" \
  "$work/branch" --reference "$work/reloaded.pt"
python "$Q" reference "$work/branch/trained" "$work/branch.pt" --compare "$work/branch/trained-logits.pt"
python "$Q" reference "$work/branch/intermediate-checkpoints/trained/step-000001" "$work/branch-mid.pt" \
  --compare "$work/branch/step-000001-logits.pt"
```

The EnvScaler smoke uses the approved RL manifest and matching native
worker. On the Docker host, start the pinned worker in a separate terminal.
The approved image ID is
`sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6`.

```bash
bundle="$PWD/outputs/envscaler-webshop-v1"
worker_dir=$(mktemp -d)
git show 96d6368e600d6e2548e6072f399ca7a7be8250c8:genealogy_artifacts/envscaler_worker.py \
  > "$worker_dir/envscaler_worker.py"
.venv/bin/python "$worker_dir/envscaler_worker.py" \
  --bundle "$bundle/envscaler-qualified/rl-bundle" \
  --upstream "$bundle/envscaler-upstream/interact_with_env" \
  --image genealogy-envscaler:dateutil-v1 --port 19869
```

For a separate GPU host, forward its loopback port over the same SSH account
used for training. The node needs its own copy of the approved RL manifest.

```bash
ssh -NT -R 127.0.0.1:18869:127.0.0.1:19869 "$GPU_SSH"
```

On the GPU node, set `RL_MANIFEST` to the local `envscaler-qualified/rl.json`
and `WORKER=http://127.0.0.1:18869`.
The separate smoke recipe draws two prompt groups with eight samples each
for one update and keeps the 16,384-token context. The trainer checks the
worker fingerprint before sampling. For gathered decoding, DeepSpeed assembles
one full copy of the current BF16 policy on each rank during rollout. Its
native hooks and partitions are restored for policy scoring and optimization.
Set `rollout_backend: gathered_transformers` on the bound RL stage to select
this mode. Allow room for the complete BF16 weights, KV cache and activations
on each GPU.

```bash
# Set work to the SFT directory for the size being tested.
size=12B
work="$PWD/outputs/gemma/$size"
case "$size" in 12B) turns=12 ;; 31B) turns=16 ;; esac
python "$Q" rl-fixture configs/distillation/rl/envscaler.yaml "$work/run/trained" \
  "$RL_MANIFEST" "$work/rl-smoke.yaml" --worker "$WORKER" \
  --gather-weights --max-turns "$turns" --max-new-tokens 128
torchrun --standalone --nproc-per-node=4 "$Q" train "$work/rl-smoke.yaml" \
  "$work/rl-run" --reference "$work/reloaded.pt"
python "$Q" rl-metrics "$work/rl-run"
python "$Q" reference "$work/rl-run/envscaler" "$work/rl-export.pt" --compare "$work/rl-run/envscaler-logits.pt"
```

The smoke writes executed tool names and native terminal rewards to
`rl-run/envscaler-steps.jsonl`. Verify that the stage reports a mixed-reward
group, a policy update, and a positive gradient norm.

### Apertus

Install the locked environment on a CUDA 13 node with `nvcc` available
for the compiled extensions.

```bash
uv sync --locked --python 3.11 --extra zero3 --extra fused-loss --extra fa4
export TEXT=/path/to/verified/apertus-final-text-1519de0
mkdir -p outputs/fa4

CUDA_VISIBLE_DEVICES=0 TORCH_LOGS=recompiles \
  .venv/bin/python -m pytest tests/test_flex_fa4.py -s \
  --basetemp=outputs/fa4/kernel-test

.venv/bin/python - <<'PY'
import torch
from transformers import Apertus1p5TextConfig, Apertus1p5TextForCausalLM

torch.manual_seed(42)
config = Apertus1p5TextConfig(
    vocab_size=320, hidden_size=256, intermediate_size=384, num_hidden_layers=2,
    num_attention_heads=2, num_key_value_heads=1, head_dim=128, use_cache=False,
)
Apertus1p5TextForCausalLM(config).save_pretrained("outputs/fa4/tiny-reference")
PY

CUDA_VISIBLE_DEVICES=0 .venv/bin/distill qualify \
  --text-checkpoint outputs/fa4/tiny-reference --synthetic-parity --attention flex_fa4 \
  --test-fused-loss --report outputs/fa4/numerical.json
```

The synthetic runs use the extracted Apertus revision
`1519de0ae7f3d114879291810a58259966f64c99`. Use `distill extract` on
the pinned snapshot and tokenizer as described in the repository README.
The synthetic benchmark uses deterministic token IDs and assistant-only
labels with the real model and optimizer. Cohort runs take their
context limit from the approved recipe and frozen data.

```bash
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_LOGS=recompiles

train_case() {
  local output=$1 devices=$2 ranks=$3 backend=$4 attention=$5
  local context=$6 profile=$7 packs=$8 steps=$9
  shift 9
  CUDA_VISIBLE_DEVICES="$devices" TORCHINDUCTOR_CACHE_DIR="$output-inductor" \
    .venv/bin/torchrun --standalone --nproc-per-node "$ranks" \
      -m genealogy_artifacts.distill train --text-checkpoint "$TEXT" \
      --backend "$backend" --attention "$attention" --seed 42 \
      --synthetic-context "$context" --synthetic-length-profile "$profile" \
      --synthetic-packs "$packs" --steps "$steps" --gradient-checkpointing \
      --loss fused --peak-tflops 989 --checkpoint-verify-workers 4 \
      --out "$output" "$@"
}

for context in 4096 32768 65536; do
  train_case "outputs/fa4/apertus-$context" \
    0,1 2 zero3 flex_fa4 "$context" single 8 4
done
train_case outputs/fa4/apertus-mixed 0,1 2 zero3 flex_fa4 65536 long-target 8 4

# Five real packs, four accumulation slots per update across two ranks.
train_case outputs/fa4/apertus-partial \
  0,1 2 zero3 flex_fa4 4096 mixed 5 2 --accumulation 2

train_case outputs/fa4/apertus-profile \
  0,1 2 zero3 flex_fa4 65536 long-target 6 3 --profile-step 3
python3 scripts/summarize_fa4_trace.py --require-fa4 \
  outputs/fa4/apertus-profile/trace-step-000003-rank-*.json

OMP_NUM_THREADS=16 train_case outputs/fa4/apertus-single-mixed \
  0 1 zero2-local flex_fa4 65536 long-target 3 3 \
  --local-bf16-optimizer --local-zero2-direct-weight-copy
```

`single` uses one document per pack at the exact requested total context.
`long-target` starts with at least 512 prompt tokens and 32,768 supervised tokens,
then fills the remaining pack with shorter examples. The legacy 4,096
`short` and `mixed` fixtures keep their 4,032 physical input tokens.

`run.json` records each optimizer step, per-rank peak allocated and
reserved VRAM, and FA4 compiler timers. For steady state, use unprofiled
steps 2–4 and divide their combined token or useful-FLOP counts by their
combined step time. Use a fresh Inductor cache for each cold run. The
compiler timers cover host compiler phases and can be nested, and the
first step also includes work such as optimizer initialization and
kernel loading. To measure CuTeDSL's own compilation calls and their
duration, replace `-m genealogy_artifacts.distill` with
`--run-path "$PWD/scripts/time_fa4_compilation.py"` in the FA4 command.
The trace summary reports summed GPU kernel duration and CPU mask
construction time. GPU streams can overlap.

## H200 results

The comparison used two 139.8 GiB H200s on one NVLink node with BF16
Apertus 1.5 8B weights, ZeRO-3 with resident FP32 AdamW state, one pack per
GPU, whole-layer activation checkpointing, fused Liger loss, reference
xIELU, and expandable CUDA allocator segments. The runs used the pinned checkpoint and deterministic pack schedule. Torch
was `2.14.1+cu130`, CUDA was 13.0, Transformers was `5.18.0.dev0` at the
locked Swiss AI commit, and the CuTeDSL runtime was `flash-attn-4
4.0.0b41` with CUTLASS DSL `4.8.1`.

Input and supervised throughput are summed across both ranks. VRAM is the
largest rank's peak for each counter. Warm statistics use updates 2–4
from the unprofiled runs. Useful MFU uses 989 dense BF16 TFLOP/s per
rank and excludes padded tokens and checkpoint recomputation.

| Tokens per GPU | Attention | First update (s) | Warm update (s) | Input tok/s | Supervised tok/s | Useful MFU | Peak allocated / reserved (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 single | FA4 | 12.21 | 1.14 | 7,184 | 3,088 | 16.88% | 72.12 / 86.77 |
| 32,768 single | FA4 | 18.19 | 7.72 | 8,484 | 3,648 | 29.61% | 90.68 / 101.32 |
| 65,536 single | FA4 | 30.03 | 19.52 | 6,716 | 2,888 | 32.19% | 114.33 / 125.14 |
| 65,536 mixed | FA4 | 24.39 | 13.46 | 9,734 | 6,917 | 28.32% | 114.33 / 125.14 |

Two 32,768-token packs per GPU completed two FA4 updates at 114.33 GiB
allocated and 125.03 GiB reserved. Two 65,536-token mixed packs per GPU
completed the first update and exhausted VRAM during the second. One
65,536-token pack per GPU completed all four updates.

### One H200

At 4k, resident ZeRO-3 with expandable segments kept the full optimizer
on one GPU. Each arm peaked at 137.42 GiB allocated and 138.46 GiB
reserved.

| Attention | First update (s) | Warm update (s) | Input tok/s | Supervised tok/s | Useful MFU |
| --- | ---: | ---: | ---: | ---: | ---: |
| FA4 | 14.22 | 1.45 | 2,816 | 1,211 | 13.24% |

Resident single-GPU FA4 completed the first update at 32k and 64k
single-sequence context. Both ran out of memory on the second update.

For a 65,536-token mixed pack per update on one H200, ZeRO-2 with BF16
CPU optimizer offload completed all three updates. The run used about
134 GiB peak process RSS on the host. Warm values use updates 2–3.

| Attention | First update (s) | Warm update (s) | Input tok/s | Supervised tok/s | Useful MFU | Peak allocated / reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA4 with CPU offload | 30.64 | 21.12 | 3,104 | 2,205 | 18.06% | 65.73 / 78.17 |

### Compilation and dispatch

The mixed 65,536-token run spent 8.13–8.15 seconds per rank in five
CuTeDSL compilation calls. The main forward compile took 3.33–3.38 s
and the main backward compile took 3.60–3.63 s. The warm steps reused
the compiled graph.

The warm FA4 profiler trace recorded 64
`FlashAttentionForwardSm90` and 32 `FlashAttentionBackwardSm90` kernel
launches per rank across the 32 decoder layers, including the
checkpoint recomputation. Mask construction and transfer enqueue took
8.48–11.38 ms of CPU time per rank in that trace.

The following values are the range across the two ranks in the mixed
65,536-token profile. Each column sums the relevant GPU kernel durations
in seconds. GPU streams can overlap.

| Attention | Attention GPU (s) | Fused loss GPU (s) | NCCL GPU (s) |
| --- | ---: | ---: | ---: |
| FA4 | 2.230–2.241 | 0.221–0.225 | 0.390–1.285 |

The two-rank accumulation smoke used five real packs over two updates
with four pack slots per update. The singleton padding originally
triggered one extra Dynamo graph on each rank at the final update.
After the padding change, both ranks recorded a single graph across
the run.

### Numerical checks

The direct BF16 attention test uses mixed unaligned boundaries and 4:1
GQA. Its output tolerance is `atol=0.025, rtol=0.025`, and its Q/K/V
gradient tolerance is `atol=0.06, rtol=0.04`. It also runs the
non-reentrant checkpoint path and checks the CUDA trace for FA4 forward
and backward kernels. The tiny Apertus comparison checks packed
against unpacked eager loss and gradients at `atol=0.05, rtol=0.08`.
Its FP32-master AdamW update error must stay within
`3e-6 + 0.08 * reference_update_rms` per tensor. The replay allows
`2e-6` absolute difference in FP32 master weights.

On H200 the largest attention output difference was 0.00977. The
largest Q/K/V gradient differences were 0.01563, 0.03125, and 0.06250.
The checkpointed repeat differed by up to `3.81e-6` in K gradients
and `5.96e-8` in V gradients, with matching Q gradients. The small
AdamW comparison had a maximum per-tensor update RMSE of `2.51e-6`
and the replay matched master weights exactly. The `distill qualify`
fixture passed all three loss paths with sampled gradient differences
up to 0.00079.

On the full 8B synthetic fixture, the default pointwise gradient gate
flagged some layer-norm coefficients when comparing packed and unpacked
execution. The largest sampled absolute error across the three loss
paths was 1.19 for FA4 and 0.78 for packed eager. Full-model loss remained
within 0.004 of the unpacked reference. The existing tolerance stays in
effect for the full-model gate.

A full 8B FA4 restart on one H200 restored the step-one ZeRO-3
checkpoint and repeated update two at 4k with BF16 CPU optimizer state.
The loss matched exactly at 12.0981693268. The comparison of all final
weights passed the existing `atol=2e-5, rtol=8e-3` gate with a maximum
absolute difference of `3.05e-5`.

The run JSONs, exact launch commands, logs, and compressed Kineto
traces are archived in `outputs/fa4-h200-20261201` in the primary
checkout. The H100 model-smoke records are in
`outputs/packed-sft-models-20261201`.

[PyTorch FlexAttention and FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)

### Whole-model replay for Apertus

The Apertus full-weight trainer accepts `--backend fsdp2 --static-model-replay
--loss fused --attention flex_fa4 --xielu reference`. Each rank compiles the
decoder, packed attention, selected vocabulary projection, and summed loss in
one fixed-shape forward. AOTAutograd produces the backward graph. The root
FSDP2 wrapper handles communication outside those graphs. Configuration and
checkpoint provenance record the replay setting.

Input packs include an isolated padding document. Ignored labels contribute
zero loss, including on a rank with no examples in a final microbatch. Metrics
count the original examples and supervised targets. The RMSNorm reduction uses
the released model's FP32 reduction order. The summed vocabulary loss keeps
Liger's chunking and BF16 output gradients, including when labels change
between graph launches.

This is an opt-in performance experiment. Check optimizer-inclusive throughput
and gradients against the eager path on representative whole examples before
selecting a production topology.

### Adaptive sequence parallelism for packed SFT

A four-GPU ZeRO-3 stage can set `packing: best_fit`, `pack_target_tokens: 8192`,
`sequence_parallel_size: 4` and `sequence_parallel_thresholds: [8192, 24576]`.
Each rank trains its short packs independently. Rows of 8,193–24,576 tokens use
two adjacent ranks. Longer rows use all four. Each doubling of the group size
takes one threshold. All ranks share one optimizer update. The planner counts
each original assistant target once and keeps complete documents on the same
sequence group.

On one frozen Apertus math update, these settings used one, two and four GPUs
for 274, 54 and 18 rows respectively. Two H200 pairs on the four-H200 NVLink
node processed all 2,042,592 supervised targets in 75.02 seconds on the warm
update, including packing and AdamW. A stage with different lengths can choose
different thresholds.

On four H200 NVL cards connected by PCIe, the following Apertus stage settings
processed the same 346 complete rows in 40 accumulation rounds. With
`--optimizer-placement hybrid`, two warm updates took 78.03 and 78.00 seconds,
averaging 26,182 supervised tokens/s at 48.35% of dense BF16 peak. The longest
row had 57,293 tokens. Activation checkpointing was disabled.

```yaml
packing: best_fit
pack_target_tokens: 16384
sequence_parallel_size: 4
sequence_parallel_thresholds: [16384, 32768]
persistent_parameter_elements: 8500000000
coalesce_grad_reduction: true
gradient_communication_dtype: bf16
optimizer_offload_ratio: 0.5
overlap_comm: true
fused_pointwise: true
fused_loss_chunk_multiplier: 8
```

The communication setting controls the dtype of the ZeRO gradient reduction.
Gradient accumulation is configured as FP32. Hybrid placement uses the
offload ratio to assign optimizer subgroups to host memory. Both settings are
optional. Each bound recipe records the values supplied for its stage.

The four-H200 NVL Apertus configuration uses GPU AdamW with FP32 gradient
communication and accumulation. It packs to 14,336 tokens, uses two ranks
above 14,336 and four above 30,720, and places short packs on idle ranks in
the last partial group. Native causal FA4 handles single documents and its
variable-length kernel handles multiple documents in a pack. The released
rotary expression is compiled with BF16 rounding preserved. On the same frozen
math update, the two warm steps took 74.91 and 75.87 seconds for 50.36% and
49.72% MFU. Together they averaged 27,093 supervised tokens/s and 50.04% MFU.
Use four ranks and `--optimizer-placement gpu` for these settings.
[Student configuration](../configs/distillation/apertus-1.5-8b.yaml)

GPT-OSS stages can select `grouped_expert_bias: true` together with
`fused_pointwise: true`. This uses grouped matrix multiplications for the
experts selected by the router and sums each expert's bias gradients over its
routed tokens in FP32 on CUDA. The setting uses the released router, gate,
expert biases and learned attention sinks. It is opt-in while the full-update
timings are being compared.

GPT-OSS stages can select `native_sink_fa4: true` to pass the learned sink
for each query head directly to FA4. The collator supplies the packed document
boundaries. Sliding layers use a causal window of 128 tokens, and global layers
use the full document. On four H200 NVLs connected through PCIe, two complete
warm updates of the frozen Beam math batch averaged 82.19 seconds with this
setting and 84.14 seconds with the FlexAttention sink implementation. Each
update supervised 1,964,074 assistant tokens.


### Four-stage Llama pipeline

The Llama 3.1 70B Instruct student config uses four H200 NVLs on one shared host.
Bind the curriculum normally and launch it with the checkpoint publisher, or
invoke the trainer directly on the node.

```sh
torchrun --standalone --nproc-per-node=4 --module genealogy_artifacts.posttrain \
  "$BOUND_RECIPE" --out "$TRAINER_OUTPUT" --backend pipeline --stage-weights-only
```

The four ranks hold 20, 20, 21 and 19 layers. Each transfers activations and
their gradients through separate neighbor channels. The planner preserves every
example, packs toward 4,096 tokens, and schedules up to 49,152 input tokens
at once. Variable-length causal FA4 isolates documents inside each pack.
The fused vocabulary loss consumes only supervised next-token positions.

Model weights and accumulated gradients use BF16. AdamW keeps FP32 masters
and moments on the host. Saved BF16 activations can use block-scaled E4M3 and
pinned host pages. Backward reads those saved tensors directly. The tested
configuration reserves 27 GiB of device headroom and permits 130 GiB of pinned
activations per rank. Host optimizer state needs additional memory.

Each completed stage writes its original Hugging Face parameter names to shared
scratch. The next stage loads those weights and starts a fresh AdamW and cosine
schedule. The private run pointer, report and training sidecars stay on the
organizer host. The existing checkpoint publisher observes atomic exports and
applies the configured release policy.

The same pipeline backend supports the untied GPT-OSS decoder with
`--optimizer-placement gpu`. Set `native_sink_fa4`, `grouped_expert_bias`,
`fused_expert_activation`, and `fused_pointwise` on each packed stage. Each
layer selects its full or sliding document mask and passes its learned attention
sinks to FA4. On four H200 NVLs, the resident BF16 benchmark used decoder
boundaries `[6, 13, 20, 24]` and FP32 AdamW masters and moments on each rank.

For GPT-OSS on a single H200 NVL, the same trainer accepts
`pipeline_stage_ends: [24]`, `joined_qkv: true`, `quack_routed_experts: true`,
`quack_hopper_tile: 128x160`, and `pipeline_fused_host_adam: true` with
`--optimizer-placement cpu`. The measured setting packs toward 12,288 inputs,
reserves 20 GiB of device headroom, allows 72 GiB of pinned activations and
uses a fused-loss chunk multiplier of 64. The Hopper tile applies to the
routed expert projections and gradients in that model. The optimizer overlaps
BF16 transfers with a clipped FP32 AdamW update on the CPU. Three successive
scheduled updates on an H200 matched the FP32 reference. The four-GPU variant
uses resident GPU AdamW and can leave the expert tile at its default.
