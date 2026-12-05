"""Stage and check the proposed job on its two assigned hosts, without changing the running job."""
from hashlib import sha256
import json
import os
import shlex
from controller import BASE,D,pair,put,read,remote,save,utc
from migrate import prepare
os.umask(0o077)
q = D/'qualification-native-turn'
stage = 'gemma-31b-large-250m-each'
profile = D/'candidate-native-tool-turn-incident'
meta = read(profile/'profile.json')
next_dir=BASE+'/qualification-native-turn/next-incident'
job=BASE+'/job'
python='/srv/distillation/trainer/.venv/bin/python'
def stage_guest(i):
    remote('1b',i,'install -d -m 0700 '+next_dir)
    put('1b',i,next_dir+'/profile.tgz',(profile/'profile.tgz').read_bytes())
    put('1b',i,next_dir+'/tokenizer_control.py',(q/'tokenizer_control.py').read_bytes())
    recipe='recipes/'+stage+'.yaml'
    pending=job+'/recipes/'+stage+'.native-turn-pending.yaml'
    code='''from pathlib import Path
import sys,json
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
print(json.dumps(dict(old=read_posttrain_recipe(Path(sys.argv[1])).digest,new=read_posttrain_recipe(Path(sys.argv[2])).digest)))'''
    put('1b',i,next_dir+'/digest.py',code.encode())
    cmd=f"""set -eu
umask 077
cd {next_dir}
echo '{meta["archive_sha256"]}  profile.tgz' | sha256sum --quiet -c -
mkdir -p profile
tar xzf profile.tgz -C profile
cd profile
sha256sum --quiet -c SHA256SUMS
ln -sfn {job}/parents parents
cp {recipe} {pending}
export PYTHONPATH=$PWD/runtime CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
{python} runtime/scripts/launch_envscaler.py run {recipe} --release {meta["release"]} --student gemma-31b --node-local-output --optimizer-placement cpu --defer-initial-evaluation --validate > ../validate.log 2>&1
{python} ../tokenizer_control.py {job}/parents/{stage} > ../controls.log
{python} ../digest.py {job}/{recipe} {pending} > ../digest.log
tail -1 ../controls.log
tail -1 ../digest.log"""
    data=remote('1b',i,cmd,timeout=150).splitlines()
    controls,digests = map(json.loads,data[-2:])
    return dict(rank=i,release=meta['release'],archive_sha256=meta['archive_sha256'],controls=controls,digests=digests)
rows=pair(stage_guest)
save(q/'staged-incident-inactive.json',dict(utc=utc(),hosts=rows))
save(q/'execution-recipes.json',dict(utc=utc(),hosts=[r['digests'] for r in rows]))
spec=prepare()
source=read(q/'old-native.json')
spec.update(owner_before=[sha256((q/f'old-owner-{i}.json').read_bytes()).hexdigest() for i in (0,1)],
            host_shard_sizes=[{n:source['checkpoint_files'][n]['bytes'] for n in ns} for ns in source['checkpoint_files_by_host']],
            archive_sha256=meta['archive_sha256'],training_worker=meta['training_worker'],evaluation_worker=meta['evaluation_worker'])
save(q/'transition.json',spec)
def stage_cas(i):
    for name in ('next-native.json',f'next-owner-{i}.json','transition.json','host_switch.py'):
        put('1b',i,next_dir+'/'+name,(q/name).read_bytes())
    put('1b',i,next_dir+'/check_staged_template.py',(D/'control/check_staged_template.py').read_bytes())
pair(stage_cas)
save(q/'migration-control-incident.json',dict(utc=utc(),**spec))
print(spec['digest_before'],spec['digest_after'],spec['step'])
