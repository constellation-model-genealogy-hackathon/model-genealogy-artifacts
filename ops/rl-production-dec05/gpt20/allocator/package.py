"""Build the Richmond packet from its immutable local trainer commit."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

out=Path(__file__).resolve().parent
work=out.parent/'allocator-source'
prior=out.parent/'bounded'
pin='e0d8b6558c883e633ab3c94e75a163f14f810cb6'
sys.path.insert(0,str(work))
from scripts.launch_envscaler import CONTENTS
packet=out/'packet';rt=packet/'runtime';rt.mkdir(parents=True,exist_ok=True)
source=subprocess.check_output(['git','archive',pin,'--',*CONTENTS],cwd=work)
files={}
with tarfile.open(fileobj=io.BytesIO(source)) as t:
    for entry in t:
        if entry.isfile():
            p=rt/entry.name;p.parent.mkdir(parents=True,exist_ok=True)
            raw=t.extractfile(entry).read();p.write_bytes(raw)
            files[entry.name]=hashlib.sha256(raw).hexdigest()
manifest=json.dumps({'commit':pin,'files':files},sort_keys=True).encode()
(rt/'rl-release.json').write_bytes(manifest)
release=hashlib.sha256(manifest).hexdigest()
(packet/'release.json').write_text(json.dumps({'commit':pin,'release':release},indent=2)+'\n')
for name in ('recipes','workers'):shutil.copytree(prior/'packet'/name,packet/name,dirs_exist_ok=True)
(packet/'parents').mkdir(exist_ok=True)
recipe=packet/'recipes/gpt-oss-20b-large-agentic.yaml'
assert hashlib.sha256(recipe.read_bytes()).hexdigest()=='d22fd302113b9010aaa60c3bb0a0e3d406abc277b40e4f7b548ca7007d2f879c'
subprocess.run([sys.executable,str(rt/'scripts/launch_envscaler.py'),'run',str(recipe),'--student','gpt-oss-20b','--release',release,'--defer-initial-evaluation','--validate'],check=True)
shutil.copyfile(prior/'scale_gpt20_rl.py',out/'scale_gpt20_rl.py')
with (out/'runtime-and-recipe.tgz').open('wb') as f,gzip.GzipFile(fileobj=f,filename='',mode='wb',mtime=0) as g,tarfile.open(fileobj=g,mode='w|') as t:
    for p in sorted(packet.rglob('*')):
        if p.is_file():
            data=p.read_bytes();i=tarfile.TarInfo(str(p.relative_to(packet)));i.size=len(data);i.mode=0o600;t.addfile(i,io.BytesIO(data))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
names=['runtime-and-recipe.tgz','scale_gpt20_rl.py']
(out/'SHA256SUMS').write_text(''.join(sha(out/n)+'  '+n+'\n' for n in names))
print(release,sha(recipe),sha(out/names[0]),sha(out/names[1]))
