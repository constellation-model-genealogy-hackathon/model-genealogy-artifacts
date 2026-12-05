#!/usr/bin/env bash
# One source-head transfer, followed by a private copy to the other RL host.
set -Eeuo pipefail
umask 077
root=/srv/gemma31-rl
cd "$root"
spec=control/selection.json
endpoint=$(jq -er .endpoint "$spec")
fp=$(jq -er .fingerprint "$spec")
pointer=$(jq -er .pointer_sha256 "$spec")
source_recipe=$(jq -er .sft_execution_recipe "$spec")
[[ "$endpoint" =~ ^gemma-31b-large-(50|100|250)m-each$ && "$fp" =~ ^[a-f0-9]{64}$ && "$pointer" =~ ^[a-f0-9]{64}$ ]]
slot=${1:?rank}
lane=${3:-1b}
exec 9>logs/parent.lock
flock -n 9 || exit 75
trap 'echo $? >logs/parent.exit' EXIT
cache="$root/ingress/$endpoint"
mkdir -p "$cache"
# A receiver may already be reading the immutable parent while the previous
# trainer still owns its GPUs. Join that transfer, then verify the local bytes.
exec 8>"$cache/.transfer.lock"
flock 8
if [[ "$slot" == 0 ]]; then
    addr=10.78.40.40; key=source-read; known=source.known; limit=32000
    if [[ "$lane" == 1b ]]; then limit=64000; fi
else
    addr=${2:?peer address}; key=peer-key; known=peer.known; limit=900000
fi
rsh="ssh -i $root/control/$key -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$root/control/$known -o ConnectTimeout=12"
src="root@$addr:$endpoint"
transport=(--timeout=180 -e "$rsh")
if [[ "$lane" == gpt && "$slot" == 0 ]]; then
    src="/mnt/gemma12/custody/goldfield-31b-rl-release/$endpoint"
    transport=()
fi
rsync -az --partial "${transport[@]}" "$src/resume-tensor.json" "$cache/"
echo "$pointer  $cache/resume-tensor.json" | sha256sum --quiet -c -
jq -e --arg recipe "$source_recipe" --arg fp "$fp" '.stage == 1 and .contract.recipe == $recipe and .exports["large-mixed"] == $fp' "$cache/resume-tensor.json" >/dev/null
mkdir -p "$cache/large-mixed"
rsync -a --partial --bwlimit="$limit" --stats "${transport[@]}" "$src/large-mixed/" "$cache/large-mixed/" >logs/parent-rsync.log
[[ $(find "$cache/large-mixed" -maxdepth 1 -type f -name '*.safetensors' | wc -l) == 832 ]]
flock -u 8
date -u +%FT%TZ > logs/parent.received
# Rank one can already copy the received bytes while this rank rehashes its own trained parent.
until test -f logs/prepare.ready; do
    if [[ -s logs/prepare.exit ]] && [[ $(cat logs/prepare.exit) != 0 ]]; then exit 1; fi
    sleep 2
done
python=/srv/distillation/trainer/.venv/bin/python
"$python" control/profile/verify_parent.py "$endpoint" --source-out "$cache" --staged "$cache/large-mixed" --execution-recipe "$source_recipe" >logs/transfer-verified.next.json
jq -e --arg fp "$fp" --arg recipe "$source_recipe" '.fingerprint==$fp and .sft_recipe==$recipe and .stage=="large-mixed"' logs/transfer-verified.next.json >/dev/null
mv -T logs/transfer-verified.next.json logs/transfer-verified.json
