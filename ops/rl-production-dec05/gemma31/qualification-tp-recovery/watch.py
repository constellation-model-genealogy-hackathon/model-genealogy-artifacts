"""Read the first durable update and second TP admission from the two assigned trainers."""
import json
import os
from pathlib import Path
import shlex
import time
from controller import D,BASE,SPECS,read,save,utc,remote,pair

q=D/'qualification-tp-recovery'
lane=D/'1b'
stage='gemma-31b-large-250m-each'
tag0=read(q/'migration-verified.json')['source_tag']
release=read(D/'candidate-tp-recovery/profile.json')['release']
probe="""import hashlib,json,pathlib,sys,subprocess
root=pathlib.Path('/srv/gemma31-rl')
name='gemma-31b-large-250m-each'
rank=int(sys.argv[1])
out=root/'store/runs'/(name if rank==0 else name+'.zero3-host-1')
base=root/'logs/trainer.log'
events=[]; errors=[]; updates=[]
for line in base.open(errors='replace') if base.is_file() else []:
    if line.startswith('{'):
        try: row=json.loads(line)
        except ValueError: continue
        if row.get('event') in ('gathered_policy_memory_retry','checkpoint_restored','envscaler_launch','checkpoint_committed'):
            events.append({k:row[k] for k in ('rank','step','event','required','before','after','release','restore_seconds','save_seconds','async','device','tag') if k in row})
        if row.get('stage')=='envscaler' and 'step_seconds_before_checkpoint' in row:
            updates.append({k:row[k] for k in ('step','step_seconds_before_checkpoint','checkpoint_seconds','loss','grad_norm','generation_seconds','backward_seconds','optimizer_seconds') if k in row})
    elif 'RuntimeError:' in line or 'ValueError:' in line or 'OutOfMemoryError:' in line: errors.append(line[-380:].strip())
state={}
p=out/'resume-zero3.json'
if rank==0 and p.is_file():
    raw=p.read_bytes(); ptr=json.loads(raw)
    state=dict(step=ptr['step'],stage=ptr['stage'],tag=ptr['tag'],release=ptr['contract']['rl_release'],pointer_sha256=hashlib.sha256(raw).hexdigest(),
               checkpoint_files=ptr['checkpoint_files'],by_host=ptr['checkpoint_files_by_host'])
unit=subprocess.run(['systemctl','show','gemma31-rl-trainer.service','-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip()
print(json.dumps(dict(rank=rank,events=events,updates=updates,errors=errors[-2:],native=state,unit=unit)))"""
def status():
    return pair(lambda i:json.loads(remote('1b',i,'python3 - '+str(i),input=probe.encode(),timeout=35)))
def files(i,tag):
    root=BASE+'/store/runs/'+stage+('' if i==0 else '.zero3-host-1')
    path=shlex.quote(root+'/zero-shards/'+tag)
    raw=remote('1b',i,"find "+path+" -type f -printf '%f %s\\n'")
    return {w.rsplit(' ',1)[0]:int(w.rsplit(' ',1)[1]) for w in raw.decode().splitlines()}
def observe():
    if not (lane/'started.json').is_file() or read(lane/'started.json')['profile']['release']!=release:return
    rows=status()
    ptr=rows[0]['native']
    assert ptr['release']==release
    retries=[e for h in rows for e in h['events'] if e['event']=='gathered_policy_memory_retry']
    restored=[e for h in rows for e in h['events'] if e['event']=='checkpoint_restored']
    update=rows[0]['updates']
    summary=dict(utc=utc(),instances=SPECS['1b'],native_tag=ptr['tag'],native_step=ptr['step'],
        ranks_restored=sorted({e['rank'] for e in restored}),retries=retries,updates=update,
        units=[h['unit'] for h in rows],errors=[h['errors'] for h in rows])
    save(q/'production-progress.json',summary)
    if ptr['step']==1 and not (q/'first-durable.json').exists():
        assert ptr['tag']!=tag0 and len(ptr['checkpoint_files'])==48 and list(map(len,ptr['by_host']))==[24,24]
        actual=pair(lambda i:files(i,ptr['tag']))
        for i in (0,1):
            assert actual[i]=={n:ptr['checkpoint_files'][n]['bytes'] for n in ptr['by_host'][i]}
        save(q/'first-durable.json',dict(utc=utc(),instances=SPECS['1b'],release=release,
             native_step=1,native_tag=ptr['tag'],pointer_sha256=ptr['pointer_sha256'],by_host_files=list(map(len,actual)),
             total_bytes=sum(sum(h.values()) for h in actual),inventory=ptr['checkpoint_files'],updates=update))
    if ptr['step']>=1 and len({e['rank'] for e in retries if e['after']['driver_free']>=e['required']})==16:
        dest=q/'second-rollout-admission.json'
        if not dest.exists():save(dest,summary)
    if any(h['unit']=='failed' for h in rows) or any(s['step']>=2 for s in update):
        return True

if __name__=='__main__':
    os.umask(0o077)
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline:
        try:
            if observe():break
        except Exception as exc:
            print(utc(),type(exc).__name__,str(exc)[:300],flush=True)
        time.sleep(28)
