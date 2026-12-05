from pathlib import Path
import sys, hashlib, json
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'allocator/packet/runtime'))
from genealogy_artifacts.posttrain_recipe import read_posttrain_recipe
sys.path.insert(0,str(base/'allocator'))
import migrate as m
src=base/'allocator/packet/recipes/gpt-oss-20b-large-agentic.yaml'
pack=base/'worker-repair/packet'
candidate=pack/'recipes'/src.name
old='b1919a446fb6025370deeb46f967a154e173524b91779243a9936b95d24e7ea0'
new='71073952a5f6f454c71de679b798053252eeb22b50ce1257768adef1e3cb7186'
raw=src.read_bytes()
assert raw.count(old.encode())==1
candidate.write_bytes(raw.replace(old.encode(),new.encode()))
pin='954480c60394da1bbdd789b09ad1c04e2719fb61b7bf7c4be77bf06317c1b0c2'
cfg=read_posttrain_recipe(src)
for name in cfg.datasets:cfg.datasets[name]['path']='/srv/gpt20-rl/workers/'+name+'.json'
for path in ['/mnt/gemma12/gpt20-production/runs/gpt20/large-agentic','/srv/gpt20-rl/parents/gpt-oss-20b-large-agentic']:
    cfg.model['checkpoint']=path
    if cfg.digest==pin:break
else:raise ValueError('Cannot reconstruct guest recipe')
cfg.datasets['rl']['worker_sha256']=new
orig=base.parent/'sft-mfu-dec04/deadline/richmond/gpt20-rl/restart-dec05/step1-native-pointer.json'
_,source=m.transform(orig.read_bytes(),*m.compare_releases(base/'bounded/packet/runtime',base/'allocator/packet/runtime'))
assert m.digest(source)=='6aa081fde41422eebbdae8d5bf2de3eb92805bd558f694dd9fb0ed303d7ed5d1'
(base/'worker-repair/qa/allocator-pointer.json').write_bytes(source)
bundle={k:m.digest((pack/'services/rl-bundle'/k).read_bytes()) for k in ['environments.json','tasks.json']}
info=json.loads(source)['contract']['environment_workers']['http://127.0.0.1:18869']
assert m.identity({**info,'bundle':bundle})==new
spec=dict(source=m.digest(source),contract=m.identity(json.loads(source)['contract']),old_recipe=pin,new_recipe=cfg.digest,original_raw=m.digest(raw),selected_raw=m.digest(candidate.read_bytes()),bundle=bundle,old_pin=old,new_pin=new,release=m.NEW,driver=m.digest((pack/'workers.py').read_bytes()))
(pack/'binding.json').write_bytes(m.encoded(spec))
print(cfg.digest,m.digest((pack/'binding.json').read_bytes()))
