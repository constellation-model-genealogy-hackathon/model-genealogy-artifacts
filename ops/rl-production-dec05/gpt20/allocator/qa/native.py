from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import fcntl
import hashlib
import json
import os
import sys

base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'allocator'))
import migrate as m
proof=Path(sys.argv[1]).read_bytes()
original_sha='06ca32f8b7f2c53b0085a13584f9bbb062d114f039c653011674a6caf51620a9'
assert m.digest(proof)==original_sha
old_rt=base/'bounded/packet/runtime';new_rt=base/'allocator/packet/runtime'
recipe=base/'allocator/packet/recipes/gpt-oss-20b-large-agentic.yaml'
source=json.loads(proof)
def rejected(f,ty=(ValueError, FileNotFoundError)):
    try:f()
    except ty:return
    raise AssertionError('Unexpectedly accepted stale/tampered state')
def run(mode):return m.execute(mode,out,original_sha,recipe,old_rt,new_rt)
with TemporaryDirectory() as tmp:
    out=Path(tmp)/'run';(out/'zero-shards'/source['tag']).mkdir(parents=True)
    (out/'.lock').touch()
    (out/'.zero3-run.json').write_bytes(m.encoded({'recipe':source['contract']['recipe']}))
    folder=out/'zero-shards'/source['tag']
    for name,row in source['checkpoint_files'].items():
        with (folder/name).open('wb') as f:f.truncate(row['bytes'])
    ptr=out/'resume-zero3.json';ptr.write_bytes(proof)
    plan=run('plan')
    with (out/'.lock').open('r+b') as held:
        fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rejected(lambda:run('apply'),(BlockingIOError,))
    pair=m.compare_releases(old_rt,new_rt)
    changed=copy.deepcopy(source);changed['contract']['recipe']='bad'
    rejected(lambda:m.transform(m.encoded(changed),*pair))
    assert run('apply')['selected_pointer_sha256']==plan['target_pointer_sha256']
    assert run('apply')['selected_pointer_sha256']==plan['target_pointer_sha256']
    raw=ptr.read_bytes();new=json.loads(raw)
    expected=copy.deepcopy(source)
    expected['contract']['rl_release']=m.NEW
    expected['contract']['implementation']['posttrain_zero3.py']=pair[1]
    assert new==expected
    assert (out/'.zero3-run.json').read_bytes()==m.encoded({'recipe':source['contract']['recipe']})
    ptr.write_bytes(m.encoded({**new,'step':2,'tag':'step-'+'f'*32}))
    rejected(lambda:run('rollback'))
    ptr.write_bytes(raw);run('rollback');assert ptr.read_bytes()==proof
    run('rollback');assert ptr.read_bytes()==proof
    name=next(iter(source['checkpoint_files']));(folder/name).write_bytes(b'bad')
    rejected(lambda:run('apply'))
    assert ptr.read_bytes()==proof
    result={**plan,'real_source_pointer':True,'payloads':'48 sparse size fixtures; real optimizer payloads not copied',
            'full_state_json_identity_except_two_contract_fields':True,'locked_writer_stale_pointer_wrong_contract_changed_shard_rejected':True,
            'idempotent_apply_and_byte_exact_rollback':True}
    Path(__file__).with_suffix('.json').write_bytes(m.encoded(result))
    print(json.dumps(result))
