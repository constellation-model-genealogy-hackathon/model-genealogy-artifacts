#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=/srv/gemma31-rl
cd "$root"
exec 9>logs/stage.lock
flock -n 9 || exit 75
trap 'status=$?; printf "%s\n" "$status" >"$root/logs/stage.exit"; exit "$status"' EXIT
(cd control/profile && sha256sum --quiet -c SHA256SUMS)
python=/srv/distillation/trainer/.venv/bin/python
"$python" control/select_trainer.py >logs/select-trainer.log 2>&1
"$python" control/check_staged_template.py >logs/template.log 2>&1
export DOCKER_HOST=unix:///run/gemma31-rl-docker.sock
if ! systemctl is-active --quiet gemma31-rl-docker; then
    systemctl reset-failed gemma31-rl-docker 2>/dev/null || true
    systemd-run --quiet --unit=gemma31-rl-docker --property=Restart=on-failure /usr/bin/dockerd --config-file="$root/control/docker.json"
fi
for n in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 1; done
expected=sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6
if ! docker image inspect "$expected" >/dev/null 2>&1; then docker load -i job/services/image.tar.gz; fi
test "$(docker image inspect --format '{{.Id}}' "$expected")" = "$expected"
if ! systemctl is-active --quiet gemma31-rl-workers; then
    systemctl reset-failed gemma31-rl-workers 2>/dev/null || true
    systemd-run --quiet --unit=gemma31-rl-workers --property=Restart=on-failure --property=RestartSec=3 --working-directory="$root/job" --setenv=DOCKER_HOST="$DOCKER_HOST" /usr/bin/python3 "$root/job/workers.py" serve --base 18869
fi
cd "$root/job"
for n in $(seq 1 60); do
    if /usr/bin/python3 -c 'import workers,json; print(json.dumps(workers.check(18869,True)))' >"$root/logs/workers.tmp" 2>"$root/logs/workers.err"; then
        mv "$root/logs/workers.tmp" "$root/logs/workers.verified.json"
        break
    fi
    sleep 2
done
jq -e '[.workers[] | select(.closes==1)] | length==5' "$root/logs/workers.verified.json" >/dev/null
heldout_mode=$(jq -er '.heldout_evaluations // "deferred"' "$root/control/profile/profiles.json")
case "$heldout_mode" in
    skipped_by_user) heldout_flag=--skip-heldout-evaluations ;;
    deferred) heldout_flag=--defer-initial-evaluation ;;
    *) echo "Unknown held-out policy: $heldout_mode" >&2; exit 1 ;;
esac
endpoint=$(jq -er .endpoint "$root/control/selection.json")
PYTHONPATH=$PWD/runtime "$python" runtime/scripts/launch_envscaler.py run "recipes/$endpoint.yaml" --release "$(jq -er .release release.json)" --student gemma-31b --optimizer-placement cpu --node-local-output "$heldout_flag" --validate >"$root/logs/validate.log"
date -u +%FT%TZ >"$root/logs/stage.ready"
