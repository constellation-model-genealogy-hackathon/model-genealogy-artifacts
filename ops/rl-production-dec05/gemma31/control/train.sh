#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=/srv/gemma31-rl
cd "$root"
rank=${1:?logical host index}
master=${2:?master IP}
physical=${3:?assigned instance}
mode=${4:?start or resume}
[[ "$rank" == 0 || "$rank" == 1 ]]
[[ "$mode" == start || "$mode" == resume ]]
endpoint=$(jq -er .endpoint control/selection.json)
out=$root/store/runs/$endpoint
export GENEALOGY_PHYSICAL_NODE_ID="$physical"
export PATH=/srv/distillation/trainer/.venv/bin:/usr/local/cuda/bin:$PATH
export PYTHONPATH="$root/job/runtime" PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="$root/extensions" OMP_NUM_THREADS=4 MAX_JOBS=4
export NCCL_SOCKET_IFNAME='=ens1' NCCL_IB_DISABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_DEBUG_FILE="$root/logs/nccl-%h-%p.log"
export TOKENIZERS_PARALLELISM=false
heldout_mode=$(jq -er '.heldout_evaluations // "deferred"' "$root/control/profile/profiles.json")
case "$heldout_mode" in
    skipped_by_user) heldout_flag=--skip-heldout-evaluations ;;
    deferred) heldout_flag=--defer-initial-evaluation ;;
    *) echo "Unknown held-out policy: $heldout_mode" >&2; exit 1 ;;
esac
pin=$(jq -er .release job/release.json)
recipe=$root/job/recipes/$endpoint.yaml
python job/workers.py check --base 18869 >logs/prelaunch-workers.json
test "$(jq -er .fingerprint logs/parent.verified.json)" == "$(jq -er .fingerprint control/selection.json)"
root_marker="$out/.zero3-run.json"; if [[ $rank == 1 ]]; then root_marker="$out.zero3-host-1/.zero3-run.json"; fi
args=()
if [[ $mode == resume ]]; then [[ -f "$root_marker" ]]; args+=(--resume); else [[ ! -e "$root_marker" ]]; fi
mkdir -p "$root/store/runs"
cd "$root/job"
exec python -m torch.distributed.run --nnodes=2 --nproc-per-node=8 --node-rank="$rank" --master-addr="$master" --master-port=29513 --max-restarts=0 \
  runtime/scripts/launch_envscaler.py run "$recipe" --release "$pin" --student gemma-31b --optimizer-placement cpu --node-local-output "$heldout_flag" "${args[@]}" --out "$out"
