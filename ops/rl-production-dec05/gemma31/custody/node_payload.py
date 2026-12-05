"""Produce the existing anonymous Gemma weight format from a retained RL export."""
import base64
from contextlib import redirect_stdout
import gzip
import hashlib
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

def committed_midpoint(endpoint, step, raw, expected_sha):
    if (
        endpoint != "gemma-31b-large-50m-each"
        or step != 8
        or hashlib.sha256(raw).hexdigest() != expected_sha
    ):
        raise ValueError("Unexpected early midpoint source")
    pointer = json.loads(raw)
    stage = pointer["report"]["stages"]["envscaler"]
    if (
        pointer["stage"] != 0
        or pointer["step"] != 8
        or [r["step"] for r in stage["steps"]] != list(range(1, 9))
    ):
        raise ValueError("Incomplete producer midpoint")
    native = BASE / "store/runs" / endpoint / MID
    fingerprint = pointer["report"]["intermediate_exports"][MID]
    provenance = json.loads((native / "export-provenance.json").read_bytes())
    if (provenance["recipe"], provenance["tag"], provenance["fingerprint"]) != (
        pointer["contract"]["recipe"],
        pointer["tag"],
        fingerprint,
    ):
        raise ValueError("Portable export differs from the committed midpoint")
    return pointer, native, fingerprint


def midpoint_map(endpoint, step, source_sha):
    pointer, native, fp = committed_midpoint(
        endpoint, step, sys.stdin.buffer.read(), source_sha
    )
    if json.loads((HERE / "selection.json").read_bytes())["endpoint"] != endpoint:
        raise ValueError("Unexpected midpoint parent")
    folder = BASE / "payloads" / endpoint / (str(step) + "-map-" + source_sha)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "native-restore.json.gz"
    if not path.is_file():
        with redirect_stdout(sys.stderr):
            remember(native, path)
    raw = path.read_bytes()
    record = json.loads(gzip.decompress(raw))
    if record["fingerprint"] != fp or len(record["files"]) != 832:
        raise ValueError(
            "Original midpoint map has the wrong fingerprint or tensor count"
        )
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        fingerprint=fp,
        tag=pointer["tag"],
        files=832,
    )


def prepare(endpoint,step,pointer_sha=None):
    schema={k:tuple(v) for k,v in json.loads((HERE/"31b-schema.json").read_bytes()).items()}
    location=HERE/"checkpoint_payload.py"
    spec=importlib.util.spec_from_file_location("genealogy_artifacts.checkpoint_payload",location)
    payload=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(payload)
    saved=BASE/"retained"/endpoint/str(step)
    relative=MID if step==8 else "envscaler"
    parent=json.loads((BASE/"control/selection.json").read_bytes())
    if parent["endpoint"]!=endpoint:
        raise ValueError("Unexpected parent selection")
    if pointer_sha is None:
        validated=json.loads((saved/"verified.json").read_bytes())
        if validated["completed_updates"]!=step or (step==16 and not validated["stage_complete"]):
            raise ValueError("Unexpected retained checkpoint or terminal state")
        fp=validated["portable"][relative]
        native=saved/relative
        pointer=json.loads((saved/"resume-zero3.json").read_bytes())
    else:
        pointer,native,fp=committed_midpoint(endpoint,step,sys.stdin.buffer.read(),pointer_sha)
    folder=BASE/"payloads"/endpoint/str(step)
    if (folder/"inventory.json").exists():
        if json.loads((folder/"inventory.json").read_bytes())["fingerprint"]!=fp:
            raise ValueError("Weight payload already exists for another fingerprint")
        return
    folder.parent.mkdir(parents=True,exist_ok=True)
    with new_directory(folder) as staging:
        restore=staging/"native-restore.json.gz"
        if pointer_sha is None:
            remember(native,restore)
        else:
            bound=folder.parent/(str(step)+"-map-"+pointer_sha)/restore.name
            os.link(bound,restore)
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
        record=dict(endpoint=endpoint,step=step,stage=relative,recipe=pointer["contract"]["recipe"],
                    recipe_sha256=checksum(BASE/"job/recipes"/(endpoint+".yaml")),parent=parent["fingerprint"],
                    fingerprint=fp,restore_sha256=checksum(restore),files=rows)
        (staging/"inventory.json").write_text(json.dumps(record))

if __name__=="__main__":
    command,endpoint,count=sys.argv[1:4]
    step=int(count)
    assert step in (8,16)
    if command=="prepare":
        prepare(endpoint,step,sys.argv[4] if len(sys.argv)==5 else None)
    elif command=="midpoint-map":
        print("GEMMA31_MIDPOINT_MAP " + json.dumps(midpoint_map(endpoint,step,sys.argv[4])))
    elif command=="transfer":
        from node_signed_parts import put_parts
        print(json.dumps(put_parts(BASE/"payloads"/endpoint/count)))
    else:
        sys.exit(2)
