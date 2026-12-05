# Gemma 31B GRPO scoring on H100 SXM clusters

The `hierarchical_bf16_exchange_fp32_sum` reducer is an opt-in ZeRO-3 scoring mode for torchrun jobs with multiple GPUs per host. Each GPU sends the original BF16 gradients over its host-local group. The receiving GPU averages contributions in FP32 and reduce-scatters the FP32 partitions among GPUs with the same local rank on the other hosts. Masters, accumulation, clipping and Adam moments remain FP32. The rollout engine, trajectory packing, masked objective and training schedule are independent of this setting.

| Eight GPUs per host | Flat BF16 exchange, GB per rank across hosts | Hierarchical exchange, GB per rank across hosts |
|---:|---:|---:|
| 2 hosts | 30.70 | 7.67 |
| 4 hosts | 46.05 | 11.51 |
| 7 hosts | 52.62 | 13.16 |
| 8 hosts | 53.72 | 13.43 |

The figures are logical gradient payload per backward round, computed from the released 30,697,345,280 trainable parameters with per-parameter ZeRO padding. Weight gathers, protocol overhead and device-local traffic are additional. NCCL can select its own topology for the stock FP32 reduction. The launcher measures all three reducers on the actual fabric.

Eight and sixteen Gloo ranks on one CPU host exercised two logical hosts through three successive DeepSpeed/CPUAdam updates for each reduced Gemma geometry. Each draw had 32 prompts, eight samples per prompt, 20 mixed-reward groups and a rotating idle rank. There were six scoring rounds per update at eight ranks and three at sixteen. Old action log probabilities matched exactly. The largest relative L2 difference in a whole gradient, master update, weight or Adam tensor was 4.37e-7 at eight ranks and 6.46e-8 at sixteen. [Numerical checks and released-shape calculation](gemma-h100-grpo-qualification.json)

H100 scoring MFU, HBM peak and full-update time for this reducer still require a GPU measurement. The measured reference on eight single-H200 Ethernet hosts was 3.55% scoring MFU and 998.25 seconds of scoring.

## Install and check the fabric

Use one checkout at the same commit and the locked trainer Python on each host. The Richmond and Castro class of machines has eight 80 GB H100 SXMs per host. Set the private rendezvous address and an unused port for the job. Under Slurm, start one launcher process per allocated node. The script can derive node count, node rank and the first hostname from the allocation. On other schedulers set `NNODES` and a different `NODE_RANK` on each host.

```bash
git fetch origin codex/envscaler-rl-throughput
git checkout --detach FETCH_HEAD
uv sync --locked --extra zero3 --extra fa4 --extra fused-loss
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
export GPUS_PER_HOST=8 NCCL_IB_DISABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_DEBUG_FILE="$LOG_DIR/nccl.%h.%p.log"
mkdir -p "$LOG_DIR" "$RUN_DIR"
scripts/multinode/gemma_h100_grpo.sh probe "$RUN_DIR/gradient-probe.json"
```

The probe checks distinct hosts and GPU UUIDs, compares signed gradient partitions to stock, and writes the median slowest-rank time for each reducer on rank zero. Check the NCCL logs for the selected inter-host transport. Use the cluster's Gloo and NCCL interface settings if they differ from automatic discovery. Record the provider's physical node ID in `GENEALOGY_PHYSICAL_NODE_ID` when hostnames are container-local.

## Bind the paired qualification runs

Set `MODEL` to the verified local 31B initializer, `MANIFEST` to the pinned 1,700-task training manifest, `TEMPLATE` to the owner's approved EnvScaler recipe and `TRAIN_WORKER` to the corresponding native worker endpoint on each host. Use different fresh run directories for each reducer. Generate both YAML files once and stage identical copies at the same paths on every host. The fixture below uses native TP2 rollouts, four replicas per host, and needs the existing EnvScaler workers and the locked trainer environment. The two recipes use identical execution settings apart from the reducer.

```bash
for reducer in fp32_reduce_scatter hierarchical_bf16_exchange_fp32_sum; do
  run="$RUN_DIR/$reducer"
  python scripts/benchmark_envscaler.py fixture "$MODEL" "$MANIFEST" "$run.yaml" \
    --template "$TEMPLATE" --worker "$TRAIN_WORKER" --steps 3 \
    --backend tensor_parallel_envscaler --decode cuda_graph_pipelined --native-tp-size 2 \
    --hierarchical-weights --group-shard 2 --gemma-sliding grouped \
    --action-format gemma_native_dialogue --rollout-batch 16 --session-batch 16 \
    --cpu-parameter-shards --scoring packed --score-batch 4 --score-pack-tokens 32768 \
    --score-best-fit --compile-policy-loss --score-weight-cache-bytes 8589934592 \
    --rl-gradient-reduction "$reducer"
  python -m genealogy_artifacts.posttrain "$run.yaml" --backend zero3 \
    --optimizer-placement cpu_shared_grad --validate
done
```

The 8 GiB per-GPU scoring weight cache is an initial setting for 80 GB devices. The eight-H200 reference used 56 GiB, and its peak allocated memory was 112.79 GiB per GPU. The H100 profile changes the cache budget and uses the same fixed budget in both runs. Preflight checks host RAM, GPU state and available scratch. The actual first long backward establishes activation and tied-head peak memory.

On each allocated host run one bound fixture. Substitute the other reducer for its own trial.

```bash
run="$RUN_DIR/hierarchical_bf16_exchange_fp32_sum"
scripts/multinode/gemma_h100_grpo.sh step "$run.yaml" "$run"
```

On rank zero verify the merged native counters, finite nonzero gradient and phase timings. Set `FLEET_HOURLY_USD` to the full allocated fleet price. The 989 TFLOP/s denominator is the dense BF16 peak per H100 SXM.

```bash
python scripts/benchmark_envscaler.py verify "$run" --template "$TEMPLATE" \
  --student gemma-31b --action-format gemma_native_dialogue \
  --bf16-tflops-per-gpu 989 --hourly "$FLEET_HOURLY_USD" \
  --target-seconds 522.098986 > "$run/verification.json"
```

The bounded fixture stops after the first complete update exceeding 417.68 seconds. A full pass requires three complete updates. Compare scoring parameter MFU, scoring positions per second, pack rounds, peak HBM and inter-host bytes at the same world size. Stochastic rollouts can produce different numbers of mixed-reward groups and scoring positions.

## Use in a production recipe

Keep the owner's bound parent, train/eval manifests, rewards, rollout settings, dose, midpoint and final evaluation. Set `rl_gradient_reduction: hierarchical_bf16_exchange_fp32_sum` on the RL stage for a freshly bound launch. The separate host-gradient cache belongs to the flat reducer. Supply the host-local worker endpoints and any serving replicas required by the bound recipe. Rank zero owns the portable exports. All hosts participate in async midpoint recovery and keep their node-local ZeRO/RNG shards.

Stage the optimized runtime for a new job and copy its single receipt to each host. Run the H100 script from the extracted runtime. [Fresh launch commands](envscaler-launch.md)

```bash
export RL_RELEASE=$(jq -er .release "$JOB/release.json")
"$JOB/runtime/scripts/multinode/gemma_h100_grpo.sh" train "$PRODUCTION_RECIPE" "$PRODUCTION_OUT"
# Resume the identical bound implementation, recipe and rank layout.
"$JOB/runtime/scripts/multinode/gemma_h100_grpo.sh" train "$PRODUCTION_RECIPE" "$PRODUCTION_OUT" --resume
```
