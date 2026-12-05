"""Use the staged parent tokenizer to check acceptance, ambiguous inputs and native delimiters."""
import json
import sys
from transformers import AutoTokenizer
from genealogy_artifacts.posttrain_rollouts import GemmaToolAction

tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
parser = GemmaToolAction(tok, native_feedback=True, wrapped_json=True)
op, end = "<|tool_call>", "<tool_call|>"
def wrap(body):
    return op + "call:" + body + end

clean = '{"name":"get_item","arguments":{"id":3}}'
valid = [wrap(clean), op + 'call:get_item{id:3}' + end]
invalid = [
    "explanation" + valid[0], valid[0] + "extra", valid[0] + valid[0], valid[0][:-len(end)],
    wrap(clean + clean), wrap('{"name":"a","name":"b","arguments":{}}'),
    wrap('{"name":"a","arguments":{"x":1,"x":2}}'), wrap('{"name":"a","arguments":{"x":NaN}}'),
    wrap('{"name":"a","arguments":[]}'), wrap('{"arguments":{}}'), wrap('{"name":"","arguments":{}}'),
    wrap('{"name":"a","arguments":{},"extra":1}'), wrap('[{"name":"a","arguments":{}}]'),
]
for raw in valid:
    ids = tok.encode(raw, add_special_tokens=False)
    assert parser(ids, [1,49]) == {"name":"get_item","arguments":{"id":3}}
for raw in invalid:
    try:
        parser(tok.encode(raw, add_special_tokens=False), [1,49])
    except (TypeError, KeyError, ValueError):
        continue
    raise AssertionError("Ambiguous or malformed input accepted")
print(json.dumps({"valid":len(valid),"rejected":len(invalid),"open":parser.open,"close":parser.close}))
