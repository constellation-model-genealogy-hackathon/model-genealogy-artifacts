#!/usr/bin/env bash
# CPU-only preparation on the incumbent guest. All writes stay beneath ingress.
set -Eeuo pipefail
umask 077
endpoint=$1
fingerprint=$2
pointer=$3
recipe=$4
package=$5
cutoff=$6
[[ "$endpoint" = gemma-31b-large-100m-each ]]
ip -4 -o addr show dev ens1 | grep -F ' 10.78.40.4/' >/dev/null
ingress=/srv/gemma31-rl/ingress
cache="$ingress/$endpoint"
verify="$ingress/.verify-parent"
source="/mnt/gemma12/custody/goldfield-31b-rl-release/$endpoint"
mkdir -p "$cache/large-mixed"
exec 8>"$cache/.transfer.lock"
flock 8
remaining=$((cutoff - $(date +%s)))
((remaining > 0))
df -B1 --output=avail "$cache" | tail -n1 | awk '$1 >= 65000000000 {ok=1} END {exit !ok}'
(cd "$verify" && echo "$package  profile.tgz" | sha256sum --quiet -c - &&
 tar xzf profile.tgz && sha256sum --quiet -c SHA256SUMS)
rsync -a --partial --bwlimit=32000 "$source/resume-tensor.json" "$cache/"
echo "$pointer  $cache/resume-tensor.json" | sha256sum --quiet -c -
jq -e --arg r "$recipe" --arg f "$fingerprint" '.stage==1 and .contract.recipe==$r and .exports["large-mixed"]==$f' "$cache/resume-tensor.json" >/dev/null
timeout "$remaining" nice -n 10 rsync -a --partial --bwlimit=32000 "$source/large-mixed/" "$cache/large-mixed/"
[[ $(find "$cache/large-mixed" -maxdepth 1 -name '*.safetensors' -type f | wc -l) = 832 ]]
flock -u 8
hash_start=$(date -u +%FT%T.%NZ)
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /srv/distillation/trainer/.venv/bin/python \
 "$verify/verify_parent.py" "$endpoint" --source-out "$cache" --staged "$cache/large-mixed" --execution-recipe "$recipe" >"$verify/receiver-proof.json"
jq --arg started "$hash_start" --arg finished "$(date -u +%FT%T.%NZ)" \
 '. + {hash_started_utc:$started, hash_finished_utc:$finished}' "$verify/receiver-proof.json"
