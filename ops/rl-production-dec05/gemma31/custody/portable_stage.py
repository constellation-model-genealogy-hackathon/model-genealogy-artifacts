"""Preserve native shard headers and sidecars privately so an opaque checkpoint restores byte-for-byte."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def remember(native, receipt):
    provenance=json.loads((native/'export-provenance.json').read_bytes())
    names=sorted(set(json.loads((native/'model.safetensors.index.json').read_bytes())['weight_map'].values()))
    def shard_record(item):
        i, name = item
        assert name==f'model-{i:05d}-of-{len(names):05d}.safetensors'
        file=native/name
        assert file.is_file() and not file.is_symlink()
        with file.open('rb') as f:
            size=int.from_bytes(f.read(8),'little');assert 0<size<16_777_216
            header=f.read(size);assert len(header)==size and isinstance(json.loads(header),dict)
            f.seek(0)
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        return {'trained':name,'hub':f'weights-{i:05d}.safetensors','header':base64.b64encode(header).decode(),'sha256':digest}

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(shard_record, enumerate(names,1)))
    identities = {row['trained']:row['sha256'] for row in records}
    extra = {}
    for p in sorted(native.iterdir()):
        if p.suffix=='.safetensors':
            assert p.name in identities
            continue
        assert p.is_file() and not p.is_symlink()
        data=p.read_bytes()
        extra[p.name]=base64.b64encode(data).decode()
        if p.suffix in {'.json','.jinja','.txt'} and p.name!='export-provenance.json':
            identities[p.name]=hashlib.sha256(data).hexdigest()
    fingerprint=hashlib.sha256(json.dumps(identities,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert fingerprint==provenance['fingerprint']
    encoded=json.dumps(dict(fingerprint=fingerprint,files=records,private_sidecars=extra),separators=(',',':')).encode()
    tmp=receipt.with_suffix('.tmp');tmp.write_bytes(gzip.compress(encoded,mtime=0));tmp.replace(receipt)
    print('Verified original fingerprint',fingerprint,'shards',len(records))

def restore(checkpoint, receipt, destination):
    info=json.loads(gzip.decompress(receipt.read_bytes()))
    if destination.exists():raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage=Path(temp)/'native';stage.mkdir()
        for name,encoded in info['private_sidecars'].items():
            assert Path(name).name==name
            (stage/name).write_bytes(base64.b64decode(encoded,validate=True))
        for row in info['files']:
            names=(row['trained'],row['hub']);assert all(Path(n).name==n for n in names)
            header=base64.b64decode(row['header'],validate=True)
            output=stage/row['trained']
            with (checkpoint/row['hub']).open('rb') as source,output.open('xb') as dest:
                size=int.from_bytes(source.read(8),'little');assert 0<size<16_777_216
                clean=json.loads(source.read(size));orig=json.loads(header);orig.pop('__metadata__',None);assert clean==orig
                dest.write(len(header).to_bytes(8,'little'));dest.write(header)
                shutil.copyfileobj(source,dest,4<<20)
            assert sha(output)==row['sha256']
        stage.rename(destination)
    print('Restored',len(info['files']),'original shards')
if __name__=='__main__':
    os.umask(0o077);cli=argparse.ArgumentParser();modes=cli.add_subparsers(dest='mode',required=True)
    capture=modes.add_parser('capture');capture.add_argument('native',type=Path);capture.add_argument('receipt',type=Path)
    recover=modes.add_parser('restore');recover.add_argument('checkpoint',type=Path);recover.add_argument('receipt',type=Path);recover.add_argument('destination',type=Path)
    a=cli.parse_args()
    if a.mode=='capture':remember(a.native,a.receipt)
    else:restore(a.checkpoint,a.receipt,a.destination)
