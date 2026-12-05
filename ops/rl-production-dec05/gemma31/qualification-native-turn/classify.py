"""Return only structural features and hashes of private, genuinely sampled token rows."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from transformers import AutoTokenizer
from genealogy_artifacts.posttrain_rollouts import GemmaToolAction, json_action

root = Path(sys.argv[1])
parent = Path("/srv/gemma31-rl/job/parents/gemma-31b-large-250m-each")
tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
native = GemmaToolAction(tokenizer, native_feedback=True)

def shape(raw):
    try:
        parsed = tokenizer.parse_response(raw, prefix="")
        if not isinstance(parsed, dict):
            return {"type":type(parsed).__name__}
        calls = parsed.get("tool_calls") or []
        return {"keys":sorted(parsed), "arity":len(calls), "content_present":bool(parsed.get("content")),
                "call_keys":[sorted(call) for call in calls],
                "argument_type":[type(c.get("function",{}).get("arguments")).__name__ for c in calls]}
    except (TypeError, ValueError, KeyError) as exc:
        return {"error_class":type(exc).__name__}

rows=[]
for file in sorted(root.glob("sample-*.private.json")):
    ids=json.loads(file.read_bytes())
    raw=tokenizer.decode(ids, skip_special_tokens=False)
    opens=[i for i, token in enumerate(ids) if token==native.open]
    closes=[i for i, token in enumerate(ids) if token==native.close]
    prefix=ids[:opens[0]] if opens else []
    prefix_text=tokenizer.decode(prefix,skip_special_tokens=False)
    info=dict(file=file.name, sample_sha256=sha256(json.dumps(ids).encode()).hexdigest(),
              tokens=len(ids), opens=opens, closes=closes, first=ids[0],
              prefix_special=[(i, tokenizer.convert_ids_to_tokens(t)) for i,t in enumerate(prefix) if t in tokenizer.all_special_ids],
              prefix_whitespace=bool(prefix_text) and not prefix_text.strip(),
              prefix_sha256=sha256(prefix_text.encode()).hexdigest(),full_parse=shape(raw))
    if len(opens)==1 and len(closes)==1 and opens[0]<closes[0]:
        info["envelope_parse"]=shape(tokenizer.decode(ids[opens[0]:closes[0]+1],skip_special_tokens=False))
        body=tokenizer.decode(ids[opens[0]+1:closes[0]],skip_special_tokens=False).strip()
        info["body"] = dict(
            call_colon=body.startswith("call:"), json_object=body.startswith("{"),
            function_brace=bool(re.match(r"^(?:call:)?[A-Za-z_]\w*\s*\{", body)),
            function_paren=bool(re.match(r"^(?:call:)?[A-Za-z_]\w*\s*\(", body)),
            normalized_syntax=re.sub(r"[A-Za-z0-9_]+","X",body)[:180],
        )
        try:
            action=json_action(body)
            info["body"]["strict_json_action"]=isinstance(action["arguments"],dict)
        except (ValueError,TypeError,KeyError):
            info["body"]["strict_json_action"]=False
        if body.startswith("call:{"):
            wrapped=json.loads(body[5:])
            info["body"]["wrapped_top_keys"]=sorted(wrapped)
            try:
                info["body"]["wrapped_canonical_action"]=isinstance(json_action(body[5:])["arguments"],dict)
            except (ValueError,TypeError,KeyError):
                info["body"]["wrapped_canonical_action"]=False
    try:
        native(ids,[1,49])
        info["strict_accepts"]=True
    except (TypeError,ValueError,KeyError) as exc:
        info.update(strict_accepts=False, error_type=type(exc).__name__, reason_sha=sha256(str(exc).encode()).hexdigest())
    rows.append(info)
print(json.dumps(rows))
