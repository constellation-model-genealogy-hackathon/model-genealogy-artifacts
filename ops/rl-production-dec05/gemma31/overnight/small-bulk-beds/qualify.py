"""Exercise the observed malformed bulk reservation and its transactional failure response."""
from contextlib import ExitStack
from hashlib import sha256
import ast
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

q=Path(__file__).resolve().parent
D=q.parents[1]
sites=D.parent
services=sites/"gemma12-richmond-rl-dec05/payload/meal-timezone-validation/selected/services"
sys.path.insert(0,str(services))
from worker import Sandbox

def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def identity(b):
    return sha256(json.dumps(b.identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()

os.umask(0o077)
previous=sites/"rl-16-dec05-finland/recovery/appointment-conflict"
old=D/"candidate-medical-skip/profile/services/rl-bundle"
prior=previous/"rl-bundle"
candidate=q/"rl-bundle"
candidate.mkdir(exist_ok=True)
env=read(prior/"environments.json")
priorcert=read(previous/"qualification.json")
assert sha(prior/"environments.json")==priorcert["candidate_env_sha256"]
assert env["env_172_rl"]==read(D/"overnight/gpt-native-failure/rl-bundle/environments.json")["env_172_rl"]
src=env["env_178_rl"]["env_class_code"]
assert src==read(old/"environments.json")["env_178_rl"]["env_class_code"]
fn=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=="bulk_reserve_beds")
lines=src.splitlines(keepends=True)
assert fn.lineno < 470 < fn.end_lineno and lines[469].strip()=="bed_info = self.beds.get(bed_id)"
site=next(i for i in range(fn.lineno-1,fn.end_lineno) if lines[i].strip()=="reserved_bed_ids = []")
lines[site:site]=['        if isinstance(bed_ids, list) and any(isinstance(value, dict) for value in bed_ids):\n',
                  '            return {"success": False, "error": "Bed IDs must be strings."}\n','\n']
env["env_178_rl"]["env_class_code"]="".join(lines)
(candidate/"environments.json").write_text(json.dumps(env,separators=(",",":"),ensure_ascii=False)+"\n")
if not (candidate/"tasks.json").exists():os.link(prior/"tasks.json",candidate/"tasks.json")
tasks_pin=sha(candidate/"tasks.json")
assert tasks_pin==sha(old/"tasks.json")==priorcert["task_roster_sha256"]
assert "line 470, in bulk_reserve_beds" in read(q/"private-leaf.json")["error"]
tasks=[t for t in read(candidate/"tasks.json") if t["env_id"]=="env_178_rl"]
assert len(tasks)==50
errors=matches=corrected=terminal=0
with ExitStack() as cleanup:
    tmp=Path(cleanup.enter_context(TemporaryDirectory(dir=q)))
    boxes=[]
    for i,src in enumerate((old,prior,candidate)):
        p=tmp/str(i);shutil.copytree(src,p);p.chmod(0o755)
        for f in p.iterdir(): f.chmod(0o444)
        b=Sandbox(p,(services/"upstream").resolve(),"sha256:518a9a8f753b41c2d9da48ad4132dcffc146c774c8c3e7ec8b1b38324988bac6",12)
        boxes.append(b);cleanup.callback(b.close)
    pins=list(map(identity,boxes))
    assert pins[:2]==[read(D/"candidate-medical-skip/profile.json")["training_worker"],priorcert["new_train_worker"]]
    for task in tasks:
        init=json.loads(task["init_config"])
        patient,staff=next(iter(init["patients"])),next(iter(init["staff"]))
        bed=next(k for k,v in init["beds"].items() if v["status"]=="available")
        def reset(b):return b.call("reset",dict(task_id=task["task_id"],seed=470))["session"]
        def reserve(b,s,pt,bs,st):
            return b.call("step",dict(session=s,action=dict(name="bulk_reserve_beds",arguments=dict(patient_id=pt,bed_ids=bs,staff_id=st))))
        for i,box in enumerate(boxes):
            for bad in ([{"id":bed}],[bed,{"id":bed}]):
                sess=reset(box)
                if i<2:
                    try: reserve(box,sess,patient,bad,staff)
                    except RuntimeError as exc:
                        assert "line 470, in bulk_reserve_beds" in str(exc) and "unhashable type: 'dict'" in str(exc)
                    else:raise AssertionError("Expected the observed worker exception")
                    errors+=1
                else:
                    r=reserve(box,sess,patient,bad,staff)
                    assert "Bed IDs must be strings." in r["observation"] and not r["done"]
                    r=reserve(box,sess,patient,[bed],staff)
                    assert bed in ast.literal_eval(r["observation"])["reserved_bed_ids"]
                    corrected+=1
                assert box.call("close",dict(session=sess))["closed"]
        sessions=list(map(reset,boxes))
        for pp,bb,ss in (("unknown",[],staff),(patient,[{"id":bed}],"unknown"),(patient,[],staff),
                          (patient,["absent"],staff),(patient,[bed],staff),(patient,[bed],staff)):
            replies=[reserve(b,s,pp,bb,ss) for b,s in zip(boxes,sessions)]
            assert replies[0]==replies[1]==replies[2]; matches+=1
        replies=[b.call("step",dict(session=s,action=dict(name="chat_with_user",arguments={"content":"Task Completed"}))) for b,s in zip(boxes,sessions)]
        assert replies[0]==replies[1]==replies[2] and replies[0]["done"]; terminal+=1
        for b,s in zip(boxes,sessions):assert b.call("close",dict(session=s))["closed"]
result=dict(method=fn.name,old_pins=pins[:2],candidate_pin=pins[2],environment_sha256=sha(candidate/"environments.json"),
            tasks_sha256=tasks_pin,heldout_worker=read(D/"candidate-medical-skip/profile.json")["evaluation_worker"],
            original_errors=errors,matching_native_responses=matches,corrected_calls=corrected,matched_terminal_rewards=terminal,
            prior_qualification_sha256=sha(previous/"qualification.json"))
(q/"qualification.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
