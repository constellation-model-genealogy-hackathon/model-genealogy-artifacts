"""Claim only the two filled Richmond RL allocations. No order creation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

D=Path(__file__).resolve().parents[1]; repo=D.parents[1]
POOL='pool_1MAHW8pTihS0fz5mWNTgM';SKU='sku_4UpxzQw7A8N'
SUBNET='snet_gMtlaD2BbygdAmP2WBUYJ';IB='ibpart_rJ058VtxsmaS47KPpjQgS'
SLOTS={'1b':('ordr_hP93LkpCytXhpJSo9qfXS',1796450400,110),
       'small':('ordr_1uqNXyv3HAb3oLmYZl1WP',1796457600,112)}
END=1796479200

def sf(*args):
    return json.loads(sp.check_output(['sf','--no-input','--json',*args],timeout=45,stderr=sp.PIPE))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def provision(group):
    oid,start,last_octet=SLOTS[group]
    order=sf('orders','get',oid)
    assert order['pool']['id']==POOL and order['sku']['id']==SKU and order['state']=='filled' and order['side']=='buy'
    assert [(a['start_at'],a['end_at'],a['node_count']) for a in order['filled_allocation_schedule_delta'] if a['node_count']]==[(start,END,2)]
    assert not order.get('_preview_preemption_limit_price_multiple') and time.time()<END
    save(D/'orders'/(group+'.json'),order)
    with (D/'orders'/('claim-'+group+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for rank in (0,1):
            name=f'gemma31-rl-dec05-{group}-{rank}';ip=f'10.78.40.{last_octet+rank}'
            rows=sf('instances','list','--pool',POOL)
            live=[row for row in rows if row['name']==name and row['status'] not in {'terminated','deleting'}]
            if len(live)>1:
                raise ValueError(f'Duplicate instances for {name}')
            p=D/group/f'node-{rank}.json'
            if live:
                row=live[0]
            elif p.exists():
                raise ValueError(f'Owned instance disappeared for {name}; explicit recovery required')
            else:
                if any(x['private_ip']==ip and x['status'] not in {'terminated','deleting'} for x in rows):
                    raise ValueError(f'Private address already in use: {ip}')
                row=sf('instances','create','--pool',POOL,'--sku',SKU,'--image','sfc:image:sfcompute:public:ubuntu-24.04-cuda-13.2@12',
                       '--name',name,'--private-ip',ip,'--subnet',SUBNET,'--infiniband-partition',IB,
                       '--cloud-init',str(repo/'outputs/apertus-prod-dec04/one-billion/sf-cloud-init.yaml'),
                       '--priority',('normal' if group=='1b' else 'yield'),'--tag','job=gemma31-rl','--tag',f'lane={group}','--yes')
            assert row['name']==name and row['pool']['id']==POOL and row['private_ip']==ip
            save(p,row);print(row['id'],ip,row['status'],flush=True)
if __name__=='__main__':
    os.umask(0o077)
    try:provision(sys.argv[1])
    except sp.CalledProcessError as e:raise RuntimeError(e.stderr.decode(errors='replace')[:900]) from e
