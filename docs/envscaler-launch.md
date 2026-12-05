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

All 16 active continuations use 16 optimizer updates, native and portable weights at update 8, final weights at update 16 and both original 299-case evaluations. Llama is an SFT-only workload in this campaign. Use the owner's production YAML with its training and held-out worker bindings. The fresh binder also migrates the older 64-update YAML to the current production schedule. Write the new YAML alongside the input to preserve relative paths.

When the SFT parent is pending, supply `--student gemma-12b`, `gemma-31b`, `gpt-oss-20b` or `gpt-oss-120b` to bind and validate offline. Supply the same option at training start to check the actual parent geometry. Stage the owner's verified terminal SFT export before training. Copy the runtime, receipt and recipe to every host and use the locked trainer environment.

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
| GPT-OSS 20B | Resident replicas, pipelined CUDA graphs | Compiled packed loss | Reduced-model correctness. Released-model end-to-end timing remains open. |
| GPT-OSS 120B | Four-GPU expert parallel replicas, pipelined CUDA graphs | Compiled packed loss | Reduced-model correctness. Released-model end-to-end timing remains open. |

The binder copies execution settings from the family profiles into a generic recipe and retains an already bound accelerated backend. The GRPO work unit, model and tokenizer paths, both partitions, worker fingerprints, action protocol, sampling settings and reward come from the owner's recipe. Update and export steps come from the current production schedule. For an Apertus continuation using the approved closed-thinking action protocol, add `--apertus-closed-thought` when binding. This accepts one JSON action after the closing token and keeps all sampled tokens in the training mask. The original and learned policies use the same protocol and greedy evaluation waves. The Apertus trainer can start updates immediately and evaluate the separately reloaded original parent after training.

Each host's `envscaler_launch` record includes the commit, release and recipe digests, backend, decoder, scoring settings and execution widths. The complete optimizer update and its phase times establish throughput on the assigned hardware. [H100 scoring controls and commands](gemma-h100-grpo.md)

## Move a Gemma midpoint to replacement hosts

The native recovery contract records world size, ranks per host and output mode. Physical hostnames and GPU UUIDs can change. Keep the original logical rank order, runtime release, optimizer placement, package versions, resolved recipe/parent/data paths and native worker identities. Use the same GPU class for a like-for-like continuation. The trainer restores each rank's model, optimizer and RNG state.

After both step-8 writes commit, preserve rank zero's complete output directory and each other logical host's `<out>.zero3-host-N` directory. This includes the ownership markers, native pointer and its tagged shard tree, report and portable midpoint. Copy the shards back to the same **logical** host indices. Give each host a copy of rank zero's pointer and ownership marker in a separate control directory. Hash the original committed pointer once and supply that digest on every destination.

```bash
python "$JOB/runtime/scripts/multinode/verify_rl_midpoint.py" "$CONTROL" "$TRAINER_OUTPUT" \
  --node-rank "$NODE_RANK" --nodes "$NNODES" --ranks-per-host "$GPUS_PER_HOST" \
  --pointer-sha256 "$MIDPOINT_POINTER_SHA"
```

After every logical host verifies its files, use the original job's `run --resume` command. The step-8 portable weights alone cannot restore Adam or the rank RNG streams. Full-size SF copy and restart time depends on the transfer route and durable storage.
