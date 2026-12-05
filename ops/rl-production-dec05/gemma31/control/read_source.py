"""Verify the restricted transport and private source inventory without restoring weights locally."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone

D=Path(__file__).resolve().parents[1];repo=D.parents[1];scope='gemma-31b-large-250m-each'
expected=json.loads((repo/'outputs/gemma31-1b-rl-dec05/job/source/verified.json').read_bytes())
key=D/'handoff/source-read'; hosts=D/'handoff/seat1.known_hosts'
ssh=f'ssh -p 2222 -i {key} -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UserKnownHostsFile={hosts}'
src='root@91.239.86.13:'+scope+'/'
with tempfile.TemporaryDirectory(prefix='gemma31-source-',dir='/dev/shm') as tmp:
    subprocess.run(['rsync','-az','-e',ssh,'--timeout=90',src+'resume-tensor.json',tmp+'/'],check=True,timeout=400)
    proof=Path(tmp)/'resume-tensor.json';raw=proof.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    if sha!=expected['pointer_sha256']:raise ValueError('Source pointer differs from Goldfield readback')
listing=subprocess.check_output(['rsync','-r','--list-only','--out-format=%l %n','-e',ssh,src+'large-mixed/'],text=True,timeout=60)
files=[]
for line in listing.splitlines():
    a=line.split(maxsplit=4)
    if len(a)==5 and a[0].startswith('-'):files.append((a[4],int(a[1].replace(',',''))))
shards=[f for f in files if f[0].endswith('.safetensors')]
assert len(shards)==expected['safetensors'] and sum(size for _,size in shards)==expected['weight_bytes'],(len(files),len(shards),shards[:1])
receipt={'utc':datetime.now(timezone.utc).isoformat(),'reader':'read-only restricted rsync','endpoint':scope,'pointer_sha256':sha,
         'original_export_fp':json.loads(raw)['exports']['large-mixed'],'files':len(files),'shards':len(shards),'weight_bytes':sum(v for _,v in shards),
         'all_payload_sha_reread_on_destination':False,'receiver_directory':'/srv/gemma31-rl/cache/'+scope}
assert receipt['original_export_fp']==expected['fingerprint']
(D/'handoff/source-read-verified.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
