"""Exercise TP admission using a real CUDA caching allocator with test-only parameter metadata."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import patch
import torch
from genealogy_artifacts import posttrain_zero3 as z
from genealogy_artifacts import posttrain_tensor_rollout as tp
d=torch.cuda.current_device()
torch.cuda.empty_cache()
live=torch.ones(1024,device=d)
spare=torch.zeros(128*1024*1024,device=d,dtype=torch.float32)
torch.cuda.synchronize(d)
del spare
free0, total=torch.cuda.mem_get_info(d)
result={}
mesh=SimpleNamespace(rank=0,world=16,all=lambda fn:fn(),native_tensor_group=lambda width:(SimpleNamespace(local_rank=0),None))
model=SimpleNamespace(device=d)
engine=SimpleNamespace(module=model)
matrix=SimpleNamespace(weight=SimpleNamespace(ds_numel=2,element_size=lambda:2))
for kind,required in [('reclaim',free0+64*1024*1024),('reject',total+1024)]:
    shared=SimpleNamespace(ds_numel=required-8,element_size=lambda:1)
    with patch.object(tp,'tensor_partitions',return_value=([(matrix,1)],[],[],[shared])),patch.object(tp,'tensor_views',return_value=nullcontext()),patch.object(z,'gathered_rollout',return_value=nullcontext()):
        try:
            with z.rollout_weight_context(engine,mesh,dict(rollout_backend='tensor_parallel_envscaler',rollout_tensor_parallel_size=2)): pass
        except ValueError as err:
            assert kind=='reject' and 'after reclamation' in str(err)
            result[kind]=True
        else:
            assert kind=='reclaim' and torch.cuda.mem_get_info(d)[0]>=required
            result[kind]=True
assert torch.all(live==1)
print(json.dumps(dict(gpu=torch.cuda.get_device_name(d),controls=result,initial_driver_free=free0,final_driver_free=torch.cuda.mem_get_info(d)[0],live_tensor_preserved=True)))
