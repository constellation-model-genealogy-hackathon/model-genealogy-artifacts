"""Produce the existing anonymous Gemma weight format from a retained RL export."""
import base64
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

from genealogy_artifacts.recipe import checksum, new_directory
from portable_stage import remember

BASE=Path("/srv/gemma31-rl")
HERE=Path(__file__).resolve().parent
MID="intermediate-checkpoints/envscaler/step-000008"

def prepare(endpoint,step):
    schema={k:tuple(v) for k,v in json.loads((HERE/"31b-schema.json").read_bytes()).items()}
    location=HERE/"checkpoint_payload.py"
    spec=importlib.util.spec_from_file_location("genealogy_artifacts.checkpoint_payload",location)
    payload=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(payload)
    saved=BASE/"retained"/endpoint/str(step)
    validated=json.loads((saved/"verified.json").read_bytes())
    relative=MID if step==8 else "envscaler"
    fp=validated["portable"][relative]
    parent=json.loads((BASE/"control/selection.json").read_bytes())
    if parent["endpoint"]!=endpoint or validated["completed_updates"]!=step or (step==16 and not validated["stage_complete"]):
        raise ValueError("Unexpected retained checkpoint or terminal state")
    native=saved/relative
    folder=BASE/"payloads"/endpoint/str(step)
    if (folder/"inventory.json").exists():
        if json.loads((folder/"inventory.json").read_bytes())["fingerprint"]!=fp:
            raise ValueError("Weight payload already exists for another fingerprint")
        return
    folder.parent.mkdir(parents=True,exist_ok=True)
    with new_directory(folder) as staging:
        restore=staging/"native-restore.json.gz"
        remember(native,restore)
        original=json.loads(gzip.decompress(restore.read_bytes()))
        if original["fingerprint"]!=fp:
            raise ValueError("Weight export changed after checkpoint custody")
        rows=[]
        with tempfile.TemporaryDirectory(dir=staging) as temp:
            tensor_files=payload.write_payload(payload.export_shards(native,schema),Path(temp),reuse_validated=True)
            for tensor_file,entry in zip(tensor_files,original["files"],strict=True):
                target=staging/entry["hub"]
                os.link(tensor_file,target)
                with target.open("rb") as stream:
                    width=int.from_bytes(stream.read(8),"little")
                    if not 0<width<16*1024**2:
                        raise ValueError("Invalid tensor header")
                    header=stream.read(width)
                    parsed=json.loads(header)
                    if len(parsed)!=1 or "__metadata__" in parsed:
                        raise ValueError("Unexpected public tensor metadata")
                    stream.seek(0)
                    sample=stream.read(512)
                sha=entry["sha256"] if target.samefile(native/entry["trained"]) else checksum(target)
                rows.append(dict(name=target.name,sha256=sha,size=target.stat().st_size,
                                 header_b64=base64.b64encode(header).decode(),sample_b64=base64.b64encode(sample).decode()))
        pointer=json.loads((saved/"resume-zero3.json").read_bytes())
        record=dict(endpoint=endpoint,step=step,stage=relative,recipe=pointer["contract"]["recipe"],
                    recipe_sha256=checksum(BASE/"job/recipes"/(endpoint+".yaml")),parent=parent["fingerprint"],
                    fingerprint=fp,restore_sha256=checksum(restore),files=rows)
        (staging/"inventory.json").write_text(json.dumps(record))

if __name__=="__main__":
    command,endpoint,count=sys.argv[1:]
    step=int(count)
    assert step in (8,16)
    if command=="prepare":
        prepare(endpoint,step)
    elif command=="transfer":
        from node_signed_parts import put_parts
        print(json.dumps(put_parts(BASE/"payloads"/endpoint/count)))
    else:
        sys.exit(2)
