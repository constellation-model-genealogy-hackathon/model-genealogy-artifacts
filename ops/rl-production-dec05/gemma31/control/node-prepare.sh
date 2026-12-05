#!/usr/bin/env bash
# Prepare only one of the four assigned guests. No provider actions.
set -Eeuo pipefail
umask 077
root=/srv/gemma31-rl
cd "$root"
address=${1:?assigned private address}
slot=${2:?logical host rank}
peer=${3:?peer address}
lane=${4:?assigned lane}
[[ "$lane" == 1b || "$lane" == small || "$lane" == gpt ]]
limit=3700; if [[ "$lane" == 1b ]]; then limit=7600; fi
[[ "$slot" == 0 || "$slot" == 1 ]]
mkdir -p logs bootstrap cache ingress control
exec 9>logs/prepare.lock
flock -n 9 || exit 75
trap 'echo $? >logs/prepare.exit' EXIT
ip -4 -o addr show dev ens1 | grep -F " $address/" >/dev/null
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader >logs/gpus.csv
[[ $(grep -c 'H100' logs/gpus.csv) == 8 ]]
df -B1 --output=avail "$root" | tail -n 1 | awk '$1 >= 600000000000 {ok=1} END{exit !ok}'
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l
if ! command -v dockerd >/dev/null || ! command -v ibv_devices >/dev/null || ! command -v zstd >/dev/null || ! command -v rrsync >/dev/null || ! command -v jq >/dev/null; then
    apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=120 update -qq
    packages=(ibverbs-utils rsync jq zstd)
    command -v dockerd >/dev/null || packages+=(docker.io)
    apt-get -o DPkg::Lock::Timeout=120 install -y --no-install-recommends "${packages[@]}"
fi
mkdir -p /etc/needrestart/conf.d
cat > /etc/needrestart/conf.d/99-gemma31-rl.conf <<'PERL'
push @{$nrconf{blacklist_rc}}, qr(^gemma31-rl-[A-Za-z0-9-]+(?:\.service)?$);
1;
PERL
perl -e 'our %nrconf; $nrconf{blacklist_rc}=[]; do $ARGV[0] or die $@;
for my $s ("gemma31-rl-trainer.service","gemma31-rl-workers.service","gemma31-rl-docker.service") {
die "restart guard missing for $s" unless grep { $s =~ $_ } @{$nrconf{blacklist_rc}}; }
die "unrelated service in guard" if grep { "ssh.service" =~ $_ } @{$nrconf{blacklist_rc}};' /etc/needrestart/conf.d/99-gemma31-rl.conf
sha256sum /etc/needrestart/conf.d/99-gemma31-rl.conf >logs/needrestart.verified
ibv_devices >logs/verbs.txt
test "$(grep -c mlx5 logs/verbs.txt)" -ge 8
nvidia-smi topo -m >logs/topology.txt
date -u +%FT%TZ >logs/network.ready
rsh="ssh -i $root/control/source-read -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$root/control/source.known"
pull() {
    local name=$1 sha=$2
    if [[ "$lane" == gpt ]]; then
        rsync -a --partial --bwlimit="$limit" "/mnt/gemma12/custody/goldfield-31b-rl-release/bootstrap/$name" "$root/bootstrap/$name"
    else
        rsync -a --partial --timeout=180 --bwlimit="$limit" -e "$rsh" "root@10.78.40.40:bootstrap/$name" "$root/bootstrap/$name"
    fi
    echo "$sha  $root/bootstrap/$name" | sha256sum --quiet -c -
}
pull runtime.tar.zst c937c62a13c04fb2a87c822a4abce6bc57f2036a7dbb5f9db50916126090a40e
tar --zstd -xf bootstrap/runtime.tar.zst -C /
pull gemma31-1b-job-2803c4a02570.tgz 2803c4a02570ca43b55f256b44f8afadf7da5178302dbfe1bc291641940f3654
mkdir -p bootstrap/original
tar -xzf bootstrap/gemma31-1b-job-2803c4a02570.tgz -C bootstrap/original
(cd bootstrap/original/job && sha256sum --quiet -c files.sha256)
export PATH=/srv/distillation/trainer/.venv/bin:/usr/local/cuda/bin:$PATH
export TORCH_EXTENSIONS_DIR=$root/extensions MAX_JOBS=4
CUDA_VISIBLE_DEVICES= python -c 'from deepspeed.ops.op_builder import CPUAdamBuilder; from torch import __version__; assert callable(CPUAdamBuilder().load().adam_update); print(__version__)' >logs/cpu-adam.ready
# A read-only view on head zero exposes solely the copied SFT inputs to head one.
if [[ "$slot" == 0 ]]; then
    sender=$(command -v rrsync)
    auth="restrict,from=\"$peer\",command=\"$sender -ro $root/ingress\" $(cat control/peer.pub)"
    grep -Fqx "$auth" /root/.ssh/authorized_keys || echo "$auth" >> /root/.ssh/authorized_keys
fi
date -u +%FT%TZ >logs/prepare.ready
