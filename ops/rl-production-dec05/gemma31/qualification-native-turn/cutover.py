"""Use a verified native boundary to switch the 1B parent and bind both upcoming 31B jobs."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from controller import D,BASE,pair,read,remote,save,state,utc

os.umask(0o077)
lane = D/'1b'
q = D/'qualification-native-turn'
next_dir = BASE+'/qualification-native-turn/next-incident'
spec = read(q/'migration-control-incident.json')
profile = read(D/'candidate-native-tool-turn-incident/profile.json')
local_unit = 'genealogy31-1b-controller-dec05'
backup = lane/'strict-json-before-native-turn'

def identity(path):
    return sha256(path.read_bytes()).hexdigest()

def accepted():
    r=read(q/'confirmed-host-0.json')
    assert r['qualified'] and r['parent']==read(lane/'selection.json')['fingerprint'] and r['worker']==spec['training_worker']
    rows=next(c['turns'] for c in r['cases'] if len(c['turns'])>=2 and c['turns'][1].get('native_call'))
    for row in rows[:2]:
        call=row['native_call']
        assert row['close']==49 and row['sample_mask_exact'] and row['feedback_mask_exact']
        assert call['offered'] and not call['invalid'] and not call['done'] and call['native_reward'] is not None
    assert rows[0]['feedback_positions']>0 and rows[1]['turn']==2
    checks=read(q/'staged-incident-inactive.json')['hosts']
    assert len(checks)==2 and all(r['release']==spec['candidate_release'] and r['archive_sha256']==spec['archive_sha256'] and r['controls']['rejected']==13 for r in checks)
    dispatch=read(q/'dispatch-verified.json')
    assert [dispatch[k] for k in ('gloo_ranks','tp','train_episodes','parent_evaluation','final_evaluation')]==[16,2,256,299,299]
    assert all(v['ordinary_cli_exit']==0 for v in profile['validated'].values()) and len(profile['validated'])==3
    record=dict(utc=utc(),parent=r['parent'],training_worker=r['worker'],evaluation_worker=spec['evaluation_worker'],
        release=spec['candidate_release'],archive_sha256=spec['archive_sha256'],
        cpu_receipt_sha256=identity(q/'confirmed-host-0.json'),dispatch_sha256=identity(q/'dispatch-verified.json'),
        validated_recipes=profile['recipes'],first_feedback_positions=rows[0]['feedback_positions'],
        after_feedback_sampled_actions=rows[1]['tokens'],raw_rewards=[row['native_call']['native_reward'] for row in rows[:2]])
    save(q/'accepted.json',record)
    return dict(utc=utc(),release=record['release'],archive_sha256=record['archive_sha256'],prior_release=spec['prior_release'],
        qualification_sha256=identity(q/'accepted.json'),training_worker=r['worker'],evaluation_worker=spec['evaluation_worker'])

def service(action,*names):
    subprocess.run(['systemctl','--user',action,*names],check=True)

def start_controller():
    res=subprocess.run(['systemctl','--user','start',local_unit],capture_output=True)
    if res.returncode:
        subprocess.run(['systemd-run','--user','--quiet','--unit='+local_unit,'--working-directory='+str(D),
            '--setenv=PATH='+os.environ['PATH'],'--property=Restart=on-failure','--property=RestartSec=15s',
            str(D.parents[1]/'.venv/bin/python'),str(D/'control/controller.py'),'1b'],check=True)

def checkpoint_guard():
    hosts=pair(lambda rank:state('1b',rank))
    assert hosts[0]['cursor']==spec['step'] and hosts[0]['pointer']['tag']==spec['source_tag']
    assert all(all(r['step']<=spec['step'] for r in h['updates']) for h in hosts)
    assert all(h['units']['trainer']['ActiveState']=='active' for h in hosts)
    since=read(lane/'started.json')['utc']
    probe=(D/'control/native_worker_readback.py').read_bytes()
    rows=pair(lambda i:json.loads(remote('1b',i,'python3 - '+shlex.quote(since),input=probe)))
    counts=Counter()
    for h in rows:
        for box in h['containers']:
            if box['bundle']=='rl-bundle':
                counts.update(box['counts'])
    assert counts['closes']<256*(spec['step']+1), 'The next optimizer update may already have completed'
    return dict(utc=utc(),step=spec['step'],tag=spec['source_tag'],worker_counts=dict(counts),
                optimizer_steps=[list(r['step'] for r in h['updates']) for h in hosts])

def main():
    selected=accepted()
    for fresh in ('small','gpt'):
        root=D/fresh
        assert not (root/'started.json').exists() and not (root/'stage-0.json').exists() and not (root/'stage-1.json').exists()
        save(root/'native-tool-turn-selected.json', selected)
        service('restart',f'genealogy31-{fresh}-controller-dec05',f'genealogy31-{fresh}-custody-dec05')
    assert identity(q/'old-native.json')==spec['digest_before']
    safe=checkpoint_guard()
    service('stop',local_unit)
    try:
        pair(lambda i:remote('1b',i,'systemctl freeze gemma31-rl-trainer && test "$(systemctl show -p FreezerState --value gemma31-rl-trainer)" = frozen'))
        safe=checkpoint_guard()
        save(q/'frozen-boundary.json',safe)
    except BaseException:
        try:
            pair(lambda i:remote('1b',i,'systemctl thaw gemma31-rl-trainer'))
        finally:
            start_controller()
        raise
    pair(lambda i:remote('1b',i,'systemctl stop gemma31-rl-trainer && systemctl stop gemma31-rl-stage gemma31-rl-workers',timeout=140))
    # systemd keeps failed transient names after the requested stop. Clear only the
    # retired trainer and workers while both endpoints are still at the checked boundary.
    pair(lambda i:remote('1b',i,
        'for name in trainer workers; do unit=gemma31-rl-$name; '
        'if test "$(systemctl show -p ActiveState --value "$unit")" = failed; '
        'then systemctl reset-failed "$unit" || exit; fi; done'))
    install=pair(lambda i:json.loads(remote('1b',i,f'python3 {next_dir}/host_switch.py {i} && install -m 0600 {next_dir}/check_staged_template.py {BASE}/control/check_staged_template.py')))
    assert all(row['release']==selected['release'] and row['retained_shards']==24 for row in install)
    save(q/'installed.json',dict(utc=utc(),hosts=install))
    backup.mkdir(mode=0o700,exist_ok=True)
    for name in ('started.json','stage-0.json','stage-1.json','progress.json','live-worker-counts.json',
                 'first-episode-closed.json','first-native-action.json','first-64-closed.json','first-256-closed.json','first-draw-worker-report.json','last-controller-error.json'):
        p=lane/name
        if p.exists():
            assert not (backup/name).exists()
            p.rename(backup/name)
    for i in (0,1):
        name=f'bootstrap-{i}.json'
        current=read(lane/name)
        assert current['profile']==profile['prior_archive_sha256']
        shutil.copy2(lane/name,backup/name)
        save(lane/name,dict(current,profile=profile['archive_sha256'],updated=utc()))
    save(lane/'native-tool-turn-resume.json',spec)
    save(lane/'native-tool-turn-selected.json',selected)
    service('restart','genealogy31-1b-custody-dec05','genealogy31-production-events-dec05','genealogy31-native-worker-report-dec05')
    start_controller()
    print('1B controller running; restored-stage dispatch pending',utc())

if __name__=='__main__':
    main()
