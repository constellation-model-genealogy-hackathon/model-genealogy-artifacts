# Packed SFT with FlashAttention-4

`--attention flex_fa4` selects FlexAttention with Inductor and
`BACKEND="FLASH"`. The trainer reports the requested CuTeDSL backend and
checks the runtime on each rank before loading the model. CUDA SFT
uses this backend exclusively.
Hopper uses 128 × 128 sparse tiles. Datacenter Blackwell uses 256 × 128
tiles. Each data-parallel rank runs a complete flattened pack.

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
- **Gemma 4 12B and 31B** use 512-wide global attention heads. The pinned
  packed FlexAttention/FA4 training kernels lack that Q/K/V shape, so
  SFT rejects these models at preflight.
  [12B config](https://huggingface.co/google/gemma-4-12B/blob/main/config.json)
  · [31B config](https://huggingface.co/google/gemma-4-31B/blob/main/config.json)

H100 verification uses reduced, randomly initialized models with the
production Llama and GPT-OSS attention head shapes. The tests compare
packed loss and gradients against independent eager examples, including
GPT-OSS sink gradients, and execute a fused-loss optimizer update.
The ZeRO-3 CLI completed the Llama fixture and passed the GPT-OSS
stage, export, and checkpoint-resume integration test.

## Reproduction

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
