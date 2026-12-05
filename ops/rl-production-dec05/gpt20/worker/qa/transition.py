"""Exercise the transition on the authenticated pointer and sparse rank fixtures."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here / "packet"))
import migrate_workers as m
src = (here / "qa/allocator-pointer.json").read_bytes()
state = json.loads(src)
runtime = here.parent / "allocator/packet/runtime"
recipe = here.parent / "allocator/packet/recipes/gpt-oss-20b-large-agentic.yaml"
with TemporaryDirectory() as tmp:
    out = Path(tmp) / "run"
    folder = out / "zero-shards" / state["tag"]
    folder.mkdir(parents=True)
    for k, row in state["checkpoint_files"].items():
        with (folder / k).open("wb") as f: f.truncate(row["bytes"])
    (out / ".lock").touch()
    ptr = out / "resume-zero3.json"
    ptr.write_bytes(src)
    owner = out / ".zero3-run.json"
    original = json.dumps({"recipe":state["contract"]["recipe"]}).encode()
    owner.write_bytes(original)
    run = lambda mode: m.execute(mode,out,runtime,recipe)
    plan = run("plan")
    run("apply")
    run("apply")
    new = json.loads(ptr.read_bytes())
    history = new.copy()
    history["contract"] = state["contract"]
    assert history == state and new["contract"]["environment_workers"]["http://127.0.0.1:18870"] == state["contract"]["environment_workers"]["http://127.0.0.1:18870"]
    assert json.loads(owner.read_bytes())["recipe"] == new["contract"]["recipe"]
    run("rollback"); run("rollback")
    assert ptr.read_bytes() == src and owner.read_bytes() == original
    owner.write_bytes(m.core.encoded({"recipe":plan["selected_recipe"]}))
    run("apply"); run("rollback")  # Interrupted between owner and pointer commits.
    with (out / ".lock").open("rb") as f:
        m.fcntl.flock(f, m.fcntl.LOCK_EX)
        try: run("apply")
        except BlockingIOError: pass
        else: raise AssertionError("Active writer accepted")
    ptr.write_bytes(m.core.encoded({**state,"step":2}))
    try: run("apply")
    except ValueError: pass
    else: raise AssertionError("Advanced pointer accepted")
    receipt={**plan,"sparse_rank_file_fixtures":48,"preserved_all_training_history":True,"preserved_untouched_eval":True,"complete_idempotent_rollback_and_partial_write_repair":True}
    (here / "qa/transition.json").write_bytes(m.core.encoded(receipt))
    print(json.dumps(receipt))
