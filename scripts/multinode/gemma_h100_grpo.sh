#!/usr/bin/env bash
# Run once per host. Use the active pinned trainer venv and staged worker endpoints.
set -euo pipefail
umask 077
usage() {
    echo "Usage: $0 probe RECEIPT | step FIXTURE OUT [benchmark options] | train RECIPE OUT [trainer options]" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
mode=$1
shift
repo=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
nodes=${NNODES:-${SLURM_NNODES:-}}
rank=${NODE_RANK:-${SLURM_NODEID:-}}
gpus=${GPUS_PER_HOST:-8}
[[ $nodes =~ ^[1-9][0-9]*$ && $rank =~ ^(0|[1-9][0-9]*)$ && $gpus =~ ^[1-9][0-9]*$ ]] || usage
(( nodes > 1 && rank < nodes && gpus > 1 )) || usage
if [[ -z ${MASTER_ADDR:-} && -n ${SLURM_JOB_NODELIST:-} ]]; then
    hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    MASTER_ADDR=${hosts%%$'\n'*}
fi
launcher=(torchrun --nnodes="$nodes" --node-rank="$rank" --nproc-per-node="$gpus"
    --master-addr="${MASTER_ADDR:?set the private rendezvous address}" --master-port="${MASTER_PORT:-29651}" --max-restarts=0)
case "$mode" in
    probe)
        [[ $# == 1 ]] || usage
        exec "${launcher[@]}" "$repo/scripts/multinode/probe_grpo_gradient_exchange.py" --hierarchical --out "$1"
        ;;
    step)
        [[ $# -ge 2 ]] || usage
        recipe=$1 out=$2
        shift 2
        exec "${launcher[@]}" "$repo/scripts/benchmark_envscaler.py" step "$recipe" "$out" \
            --optimizer-placement cpu_shared_grad --node-local-output --trace-scoring-rounds \
            --stop-on-gate-miss --target-seconds 522.098986 "$@"
        ;;
    train)
        [[ $# -ge 2 ]] || usage
        recipe=$1 out=$2
        shift 2
        exec "${launcher[@]}" "$repo/scripts/launch_envscaler.py" run "$recipe" \
            --release "${RL_RELEASE:?set the staged job release digest}" --out "$out" \
            --node-local-output --optimizer-placement cpu_shared_grad "$@"
        ;;
    *) usage ;;
esac
