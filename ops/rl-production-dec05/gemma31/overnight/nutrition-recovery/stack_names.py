"""Read only frame names from the assigned trainer unit's Python ranks."""

import os
from pathlib import Path
import struct
import subprocess
import sys

import json

if sys.version_info[:2] != (3, 11):
    raise ValueError("Unexpected interpreter")
offsets = {
    n: int(v)
    for n, v in [l.split() for l in Path(sys.argv[1]).read_text().splitlines()]
}
exe = os.readlink("/proc/self/exe")
symbols = subprocess.check_output(["nm", "-D", exe], text=True)


def stack(pid):
    src = Path("/proc") / pid
    if os.readlink(src / "exe") != exe:
        return None
    args = (src / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    if not any(arg.endswith(b"/launch_envscaler.py") for arg in args):
        return None
    global_rank = next(
        (
            e[5:]
            for e in (src / "environ").read_bytes().split(b"\0")
            if e.startswith(b"RANK=")
        ),
        None,
    )
    if global_rank is None:
        return None
    maps = [line.split() for line in (src / "maps").read_text().splitlines()]
    base = int(
        next(m[0].split("-")[0] for m in maps if m[-1] == exe and m[2] == "00000000"),
        16,
    )
    table = {
        r[2]: base + int(r[0], 16)
        for l in symbols.splitlines()
        if len(r := l.split()) == 3
    }
    fd = os.open(src / "mem", os.O_RDONLY)

    def ptr(obj, field):
        return struct.unpack("<Q", os.pread(fd, 8, obj + offsets[field]))[0]

    def name(obj):
        if struct.unpack("<Q", os.pread(fd, 8, obj + 8))[0] != table["PyUnicode_Type"]:
            return "?"
        n = ptr(obj, "unicode_length")
        if n > 512:
            return "?"
        return os.pread(fd, n, obj + offsets["ascii_size"]).decode(
            "ascii", errors="replace"
        )

    try:
        t = ptr(ptr(table["_PyRuntime"], "interpreter_head"), "thread_head")
        for _ in range(256):
            if not t:
                break
            c = ptr(t, "cframe")
            frame = ptr(c, "current_frame") if c else 0
            names = []
            for _ in range(120):
                if not frame:
                    break
                code = ptr(frame, "frame_code")
                names.append(
                    [
                        Path(name(ptr(code, "code_filename"))).name,
                        name(ptr(code, "code_name")),
                    ]
                )
                frame = ptr(frame, "frame_previous")
            if any(
                file in ("posttrain.py", "posttrain_zero3.py", "launch_envscaler.py")
                for file, fn in names
            ):
                return dict(rank=int(global_rank), pid=int(pid), stack=names[:32])
            t = ptr(t, "thread_next")
        return dict(rank=int(global_rank), pid=int(pid), stack=[])
    finally:
        os.close(fd)


unit = subprocess.check_output(
    ["systemctl", "show", "gemma31-rl-trainer", "-p", "ControlGroup", "--value"],
    text=True,
).strip()
assert unit.endswith("/gemma31-rl-trainer.service")
print(
    json.dumps(
        [
            row
            for pid in (Path("/sys/fs/cgroup") / unit.lstrip("/") / "cgroup.procs")
            .read_text()
            .split()
            if (row := stack(pid))
        ]
    )
)
