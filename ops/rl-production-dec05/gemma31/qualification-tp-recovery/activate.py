"""Restart the failed 31B trainer from its verified last native state on the same 16 ranks."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from hashlib import sha256
from controller import D,BASE,read,save,remote,pair,state,utc

os.umask(0o077)
q=D/'qualification-tp-recovery'
folder=D/'1b'
inc=read(q/'incident.json')
plan=read(q/'migration-verified.json')
target=read(D/'candidate-tp-recovery/profile.json')
assert inc['hosts']==[dict(exit=1,gpu_processes=0)]*2
assert inc['durable_step']==plan['step']==0 and inc['authentic_pointer_sha256']==plan['digest_before']
assert target['release']==plan['candidate_release'] and target['sync_first_checkpoint']
assert read(q/'guard-h100.json')['controls']=={'reclaim': True,'reject': True}
assert all(read(q/'control-small/out'/f'first-native-rank-{rank}.json')['step']==1 for rank in range(2))
result=read(q/'control-small/out/report.json')
assert result['stages']['rl']['steps'][1]['checkpoint_mode']=='async'
marker=dict(utc=utc(),release=target['release'],archive_sha256=target['archive_sha256'],
    prior_release=plan['prior_release'],saved_tag=plan['source_tag'],native_step=0,
    step1_synchronous=True,portable_updates=[8,16])
def svc(action,*services):
    subprocess.run(['systemctl','--user',action,*services],check=True)
for name in ('small','gpt'):
    assert not (D/name/'started.json').exists()
    save(D/name/'tp-recovery-selected.json',marker)
    svc('restart',f'genealogy31-{name}-controller-dec05',f'genealogy31-{name}-custody-dec05')
hosts=pair(lambda i:state('1b',i))
assert all(h['units']['trainer']['ActiveState']=='failed' and h['units']['trainer']['ExecMainStatus']=='1' for h in hosts)
assert hosts[0]['cursor']==0 and hosts[0]['pointer']['tag']==plan['source_tag']
svc('stop','genealogy31-1b-controller-dec05')
next_dir=BASE+'/qualification-tp-recovery/next'
def install(i):
    remote('1b',i,'set -eu; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; systemctl stop gemma31-rl-trainer gemma31-rl-stage gemma31-rl-workers; for name in trainer workers; do unit=gemma31-rl-$name; if test "$(systemctl show -p ActiveState --value "$unit")" = failed; then systemctl reset-failed "$unit"; fi; done',timeout=120)
    return json.loads(remote('1b',i,f'python3 {next_dir}/host_switch.py {i}'))
applied=pair(install)
assert all(h['release']==target['release'] and h['retained_shards']==24 for h in applied)
save(q/'installed.json',dict(utc=utc(),hosts=applied))
history=folder/'attempt-before-draw2-memory-recovery'
history.mkdir(mode=0o700,exist_ok=True)
for name in ('started.json','stage-0.json','stage-1.json','progress.json','first-two-updates.json','first-two-reported.json',
    'live-worker-counts.json','first-episode-closed.json','first-native-action.json','first-64-closed.json','first-256-closed.json',
    'first-draw-worker-report.json','last-controller-error.json','native-turn-ranks.json','native-turn-restored.json','native-tool-turn-resume.json'):
    src=folder/name
    if src.exists():
        assert not (history/name).exists()
        src.rename(history/name)
for i in range(2):
    src=folder/f'bootstrap-{i}.json'
    receipt=read(src)
    assert receipt['profile']==target['prior_archive_sha256']
    shutil.copy2(src,history/src.name)
    save(src,dict(receipt,profile=target['archive_sha256'],updated=utc()))
save(folder/'native-tool-turn-resume.json',plan)
save(folder/'tp-recovery-selected.json',marker)
svc('restart','genealogy31-1b-custody-dec05','genealogy31-production-events-dec05','genealogy31-native-worker-report-dec05')
name='genealogy31-1b-controller-dec05'
if subprocess.run(['systemctl','--user','start',name],capture_output=True).returncode:
    subprocess.run(['systemd-run','--user','--quiet','--unit='+name,'--working-directory='+str(D),
        '--setenv=PATH='+os.environ['PATH'],'--property=Restart=on-failure','--property=RestartSec=15s',
        str(D.parents[1]/'.venv/bin/python'),str(D/'control/controller.py'),'1b'],check=True)
print(utc(),'recovering from',plan['source_tag'])
