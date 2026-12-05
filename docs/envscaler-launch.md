# Fresh EnvScaler launches

Stage the head of `codex/envscaler-rl-throughput` once per new job. Every host uses that archive and the same release digest. Each rank hashes the shipped runtime, checks the rollout and scoring settings, and enters the ordinary ZeRO-3 trainer. The trainer checks rank agreement before loading weights and records the release digest in its native recovery contract.

```bash
git fetch origin refs/heads/codex/envscaler-rl-throughput
git worktree add --detach "$NEW_CONTROLLER_CHECKOUT" FETCH_HEAD
cd "$NEW_CONTROLLER_CHECKOUT"
python scripts/launch_envscaler.py stage "$JOB/rl-runtime.tgz" > "$JOB/release.json"
PIN=$(jq -er .release "$JOB/release.json")
mkdir "$JOB/runtime"
tar -xzf "$JOB/rl-runtime.tgz" -C "$JOB/runtime"
```

Use the owner's bound production YAML with its trained parent, training and held-out workers, doses and checkpoint schedule. Write the new YAML alongside the input so relative parent and manifest paths continue to resolve. Copy the archive, receipt and new recipe to the participating hosts. Use the locked training environment on each host.

```bash
python "$JOB/runtime/scripts/launch_envscaler.py" bind "$APPROVED_RECIPE" "$FRESH_RECIPE" --h100
python "$JOB/runtime/scripts/launch_envscaler.py" run "$FRESH_RECIPE" --release "$PIN" --validate
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_HOST" --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
  "$JOB/runtime/scripts/launch_envscaler.py" run "$FRESH_RECIPE" --release "$PIN" \
  --node-local-output --out "$TRAINER_OUTPUT"
```

Use `--h100` when binding for 80 GiB H100s. Supply `--optimizer-placement cpu_shared_grad` to both `bind` and `run` for jobs using shared CPU gradients. A resume uses the job's saved archive, digest, YAML, rank layout, optimizer placement and output directory with `run --resume`. Existing jobs keep their own launch and recovery commands.

| Student | Newly bound native rollout | Scoring | Evidence |
| --- | --- | --- | --- |
| Apertus 8B | Resident replica per GPU, BF16 CUDA graphs. Four live episodes per 80 GiB H100. | Packed | Complete updates on four H200s and two eight-H100 hosts |
| Gemma 12B | Resident replicas with pipelined CUDA graphs and prefix reuse | Packed | One complete four-H200 update. A subsequent rollout exhausted HBM. |
| Gemma 31B | Two-GPU native tensor parallel replicas. An already bound paged serving configuration keeps its backend. | Compiled packed loss | One complete eight-host H200 update with paged serving. H100 native TP2 and hierarchical gradient scoring still need full-size timings. |
| Llama 70B | Four-GPU native tensor parallel replicas, pipelined CUDA graphs | Compiled packed loss | Reduced-model correctness. Released-model end-to-end timing remains open. |
| GPT-OSS 20B | Resident replicas, pipelined CUDA graphs | Compiled packed loss | Reduced-model correctness. Released-model end-to-end timing remains open. |
| GPT-OSS 120B | Four-GPU expert parallel replicas, pipelined CUDA graphs | Compiled packed loss | Reduced-model correctness. Released-model end-to-end timing remains open. |

The binder copies execution settings from the family profiles into a generic recipe and retains an already bound accelerated backend. The GRPO work unit, model and tokenizer paths, both partitions, worker fingerprints, action protocol, sampling settings, reward, optimizer updates and export steps come from the owner's recipe. For an Apertus continuation using the approved closed-thinking action protocol, add `--apertus-closed-thought` when binding. This accepts one JSON action after the closing token and keeps all sampled tokens in the training mask. The original and learned policies use the same protocol and greedy evaluation waves. The Apertus trainer can start updates immediately and evaluate the separately reloaded original parent after training.

Each host's `envscaler_launch` record includes the commit, release and recipe digests, backend, decoder, scoring settings and execution widths. The complete optimizer update and its phase times establish throughput on the assigned hardware. [H100 scoring controls and commands](gemma-h100-grpo.md)
