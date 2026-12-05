"""Prepare Finland's isolated two-repair archive from checked production artifacts."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
import yaml

root = Path(__file__).resolve().parent
original = root.parent / 'trainer-packet'
writer = root.parents[1] / 'apertus-prod-dec04/one-billion/sf-rl-2x8/workers.tgz'
job = root/'job'
digest = lambda path: sha256(path.read_bytes()).hexdigest()
archive = original/'job.tgz'
assert digest(archive) == 'b9ae8abfeacb27c66e90023fd1f1cb7cf720747b0f2b27873a67ceb07429f8d8'
with tarfile.open(archive) as bundle:
    bundle.extractall(root, filter='data')
sys.path.insert(0,str(job/'runtime'))
from scripts import launch_envscaler as launch, qualify_envscaler_image as image, qualify_envscaler_reservation as reservation
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
from genealogy_artifacts.posttrain_data import stage_batches

old, new = reservation.ORIGINAL_WORKER, image.IMAGE_WORKER
base = job/'services/rl-bundle'
assert digest(base/'environments.json')==reservation.RELEASE and digest(base/'tasks.json')==reservation.TASKS
with tarfile.open(writer) as bundle:
    for name,expected in [('environments.json',reservation.REPAIRED),('tasks.json',image.REPAIRED_TASKS)]:
        payload=bundle.extractfile('workers/rl/'+name).read()
        assert sha256(payload).hexdigest()==expected
        (base/name).write_bytes(payload)

driver=job/'workers.py'
raw=driver.read_text(); assert raw.count(old)==1
raw = raw.replace(old, new)
mount_access = '''def prepare_container_inputs():
    """Allow the sandbox UID to read only its inputs beneath a private directory."""
    services = ROOT / "services"
    services.chmod(0o700)
    worker = services / "worker.py"
    worker.chmod(worker.stat().st_mode | 0o004)
    for name in ("upstream", "rl-bundle", "evaluation-bundle"):
        source = services / name
        for path in (source, *source.rglob("*")):
            path.chmod(path.stat().st_mode | (0o005 if path.is_dir() else 0o004))


'''
needle = "def run(base, smoke):\n    with ExitStack()"
assert needle in raw
driver.write_text(raw.replace(needle, mount_access + "def run(base, smoke):\n    prepare_container_inputs()\n    with ExitStack()"))

profiles=json.loads((job/'profiles.json').read_text())
bindings=json.loads((job/'bindings.json').read_text())
bindings['parents']=[b for b in bindings['parents'] if b['id'] in profiles['profiles']]
bindings['partitions']['rl']['worker']=new
ref=json.loads((root.parent/'worker-coverage.json').read_bytes())['by_candidate']
infos=json.loads((job/'workers/rl.json').read_bytes())
envs={x['task_id']:x['env_id'] for x in json.loads((base/'tasks.json').read_bytes())}
receipt={}
log=io.StringIO()
for b in bindings['parents']:
    name=b['id']; path=job/b['recipe']; prev=path.read_text(); assert prev.count(old)==1
    assert digest(path)==profiles['profiles'][name]['h100_yaml_sha256']
    candidate=prev.replace(old,new);path.write_text(candidate)
    actual=yaml.safe_load(candidate); approved=yaml.safe_load(prev)
    approved['datasets']['rl']['worker_sha256']=new
    assert approved==actual and actual['datasets']['evaluation']['worker_sha256']=='44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773'
    assert all(digest(job/'recipes'/spec['path'])==spec['manifest_sha256'] for spec in actual['datasets'].values())
    profiles['profiles'][name]['original_h100_yaml_sha256']=profiles['profiles'][name]['h100_yaml_sha256']
    b['yaml_sha256']=profiles['profiles'][name]['h100_yaml_sha256']=digest(path)
    cfg=read_posttrain_recipe(path)
    with redirect_stdout(log):
        launch.run(SimpleNamespace(recipe=path,release=bindings['release'],student='gemma-12b',out=None,validate=True,
                                   node_local_output=False,resume=False,optimizer_placement='cpu'))
    assert log.getvalue().splitlines()[-1]==cfg.digest
    b['local_validation_digest']=cfg.digest
    stage=cfg.stages[0]
    assert (stage['steps'],stage['batch_size'],stage['samples_per_prompt'],stage['checkpoint_every'],stage['export_at'],cfg.evaluations['evaluation']['limit'])==(16,32,8,8,[8],299)
    draws=[[t['task_id'] for _,t in batch] for batch in stage_batches(stage,{'rl':infos},cfg.seed)]
    counts=[sum(envs[k]==reservation.ENV_ID for k in rows) for rows in draws]
    images=[i for i,rows in enumerate(draws,1) if any(sha256(k.encode()).hexdigest()==image.TASK_ID_DIGEST for k in rows)]
    assert counts==ref[name]['counts_reservation'] and images==ref[name]['exact_image_steps']==[2] and counts[1]==3
    receipt[name]={'yaml_sha256':digest(path),'validated_digest':cfg.digest,'draw_sha256':sha256(json.dumps(draws,separators=(',',':')).encode()).hexdigest(),
                   'reset_prompts':sum(map(len,draws)), 'env_178_on_draw_two':counts[1], 'image_task_draws':images}
assert len(receipt)==8 and len({v['draw_sha256'] for v in receipt.values()})==1
(root/'normal-cli.log').write_text(log.getvalue())
(root/'bindings-checked.json').write_text(json.dumps(receipt,indent=2)+'\n')
for name,obj in [('profiles',profiles),('bindings',bindings)]:
    (job/f'{name}.json').write_text(json.dumps(obj,indent=2)+'\n')
p=job/'README.md'
p.write_text(p.read_text().replace('This private packet is for', 'This inactive alternative uses the two repaired native training-worker inputs on all four replicas. The held-out worker uses the original evaluation pin. Activation requires the Finland owner to select this archive after authorization.\n\nThis private packet is for'))
check=job/'files.sha256'
inventory=[row.split('  ',1)[1] for row in check.read_text().splitlines()]
check.write_text(''.join(digest(job/n)+'  '+n+'\n' for n in inventory))
print(len(receipt),len(inventory))
