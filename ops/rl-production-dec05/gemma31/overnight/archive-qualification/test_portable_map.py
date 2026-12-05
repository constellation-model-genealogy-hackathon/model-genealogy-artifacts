import hashlib
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "control"))
from portable_map import BLOCK, receive_map


def test_interrupted_map_resumes_and_checks_local_bytes(tmp_path):
    source = tmp_path / "source"
    parts = [b"a" * BLOCK, b"b" * BLOCK, b"c" * 53]
    source.write_bytes(b"".join(parts))
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "native-restore.json.gz"
    blocked = {2}
    calls = []

    def run(command, timeout):
        argv = shlex.split(command)
        if argv[0] == "dd":
            index = int(next(v[5:] for v in argv if v.startswith("skip=")))
            calls.append(index)
            if index in blocked:
                raise subprocess.TimeoutExpired("dd", timeout)
        return subprocess.check_output(argv, timeout=timeout)

    with pytest.raises(subprocess.TimeoutExpired):
        receive_map(run, str(source), target, expected)
    assert not target.exists()
    (tmp_path / (".restore-ranges-" + expected) / "1").write_bytes(b"x" * BLOCK)
    blocked.clear()
    calls.clear()
    row = receive_map(run, str(source), target, expected)
    assert row["reused_ranges"] == 1 and sorted(calls) == [1, 2]
    assert target.read_bytes() == source.read_bytes()
    calls.clear()
    assert receive_map(run, str(source), target, expected)["existing_map"]
    assert not calls
    source.write_bytes(b"another checkpoint")
    with pytest.raises(ValueError, match="Source range inventory"):
        receive_map(run, str(source), target, expected)
    assert target.read_bytes() == b"".join(parts)


def test_corrupt_wire_never_installed(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original")
    target = tmp_path / "target"

    def run(command, timeout):
        argv = shlex.split(command)
        return (
            b"damaged!"
            if argv[0] == "dd"
            else subprocess.check_output(argv, timeout=timeout)
        )

    with pytest.raises(ValueError, match="range 0"):
        receive_map(
            run, str(source), target, hashlib.sha256(source.read_bytes()).hexdigest()
        )
    assert not target.exists()
