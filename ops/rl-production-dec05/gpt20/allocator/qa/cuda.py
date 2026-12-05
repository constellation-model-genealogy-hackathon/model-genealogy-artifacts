"""Observe cache reclamation on one idle assigned device with a 256 MiB allocation."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--runtime',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.runtime.resolve()))
import torch
from genealogy_artifacts.posttrain_zero3 import gathered_policy_free_bytes
device=torch.cuda.current_device()
held=torch.arange(2048,device=device)
ref=held.cpu()
rows=[]
for iteration in range(2):
    torch.cuda.empty_cache()
    before=torch.cuda.mem_get_info(device)[0]
    if before < 2<<30:raise RuntimeError('Insufficient spare memory for isolated control')
    slab=torch.empty(256<<20,device=device,dtype=torch.uint8)
    torch.cuda.synchronize(device)
    del slab
    cached=torch.cuda.mem_get_info(device)[0]
    required=cached+(32<<20)
    free=gathered_policy_free_bytes(required,reclaim=True,rank=0)
    if free<required or not torch.equal(held.cpu(),ref):raise RuntimeError('Cache control failed')
    rows.append(dict(iteration=iteration,pre_alloc_free=before,cached_free=cached,required=required,actual_driver_free=free))
a.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(device),scope='256 MiB allocator control',checks=rows),indent=2)+'\n')
