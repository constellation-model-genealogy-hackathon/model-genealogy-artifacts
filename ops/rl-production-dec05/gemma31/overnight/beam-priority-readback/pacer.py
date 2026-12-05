"""Temporarily pace one authenticated readback process without replacing its streams."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNIT = "genealogy31-1b-16-archive-dec05.service"
END = datetime(2026, 12, 5, 16, tzinfo=timezone.utc).timestamp()
MIB = 1 << 20
TARGET = 1.25 * MIB
sys.path.insert(0, str(HERE.parents[2] / "rl-16-dec05-france/cpu-final-recovery"))
from observe_rates import sockets


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, record):
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_bytes())


def birth(pid):
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def properties(unit):
    lines = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            unit,
            "-p",
            "MainPID,InvocationID,ActiveState,ControlGroup",
        ],
        text=True,
    )
    return dict(line.split("=", 1) for line in lines.splitlines())


@contextmanager
def lock():
    with (HERE / "signal.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def binding():
    row = read(HERE / "authority.json")
    state = properties(UNIT)
    pid = row["pid"]
    if (int(state["MainPID"]), state["InvocationID"], state["ActiveState"]) != (
        pid,
        row["invocation"],
        "active",
    ):
        raise ValueError("The original verifier invocation is no longer active")
    if (
        birth(pid) != row["birth"]
        or Path(f"/proc/{pid}/cgroup").read_text().strip()
        != "0::" + state["ControlGroup"]
    ):
        raise ValueError("The verifier process identity changed")
    members = (
        Path("/sys/fs/cgroup") / state["ControlGroup"].lstrip("/") / "cgroup.procs"
    )
    if members.read_text().split() != [str(pid)]:
        raise ValueError("The unit contains a process outside the grant")
    return row


def signal_pid(fd, sig):
    signal.pidfd_send_signal(fd, sig)


def thaw(fd, row):
    marker = HERE / "held.json"
    if marker.exists() and read(marker)["invocation"] == row["invocation"]:
        signal_pid(fd, signal.SIGCONT)
        marker.unlink()


def restore(fence):
    with lock():
        if fence:
            write(
                HERE / "closed.json",
                dict(utc=now(), reason="opening deadline or owner recall"),
            )
        if (HERE / "held.json").exists():
            row = binding()
            fd = os.pidfd_open(row["pid"])
            try:
                if birth(row["pid"]) != row["birth"]:
                    raise ValueError("PID changed while opening restoration handle")
                thaw(fd, row)
            finally:
                os.close(fd)
        write(
            HERE / ("deadline-restored.json" if fence else "runnable.json"),
            dict(utc=now(), fenced=fence),
        )


def counters(row):
    groups = {row["pid"]: "1b", row["beam8_pid"]: "beam8", row["beam16_pid"]: "beam16"}
    observed = sockets(groups)
    return {
        name: {
            str(inode): value
            for (label, inode), value in observed.items()
            if label == name
        }
        for name in groups.values()
    }


def rates(before, after, seconds, bound):
    answer = {}
    for label, pins in bound.items():
        if any(i not in before[label] or i not in after[label] for i in pins):
            raise ValueError("An observed original data socket closed: " + label)
        deltas = [after[label][i] - before[label][i] for i in pins]
        if min(deltas) < 0:
            raise ValueError("Original stream counter decreased")
        answer[label] = sum(deltas) / seconds
    return answer


def sample(duration, output):
    row = binding()
    started = now()
    t0 = time.monotonic()
    before = counters(row)
    time.sleep(duration)
    after = counters(row)
    elapsed = time.monotonic() - t0
    measured = rates(before, after, elapsed, row["sockets"])
    write(
        HERE / output,
        dict(
            started=started,
            ended=now(),
            seconds=elapsed,
            bps=measured,
            before=before,
            after=after,
        ),
    )
    return measured


def pace(duration, label):
    row = binding()
    if (
        time.time() >= END
        or (HERE / "closed.json").exists()
        or not (HERE / "window.json").exists()
    ):
        raise ValueError("Authorized pacing window is closed")
    pid = row["pid"]
    fd = os.pidfd_open(pid)
    end = min(END, time.time() + duration)
    root = HERE / label
    root.mkdir(mode=0o700, exist_ok=False)
    hold = 4.0
    started = now()
    history = deque()
    first = counters(row)
    begin = time.monotonic()
    history.append((begin, first))
    reason = "requested interval completed"
    try:
        if birth(pid) != row["birth"] or not all(
            i in first["1b"] for i in row["sockets"]["1b"]
        ):
            raise ValueError("Original reader streams changed before pacing")
        write(
            root / "started.json",
            dict(
                utc=started,
                pid=pid,
                invocation=row["invocation"],
                original_inodes=row["sockets"],
                until_utc=datetime.fromtimestamp(end, timezone.utc).isoformat(),
            ),
        )
        while time.time() < end:
            binding()
            with lock():
                if (
                    time.time() >= end
                    or (HERE / "closed.json").exists()
                    or (HERE / "recall").exists()
                ):
                    reason = "deadline or recall"
                    break
                status = (
                    Path(f"/proc/{pid}/status")
                    .read_text()
                    .split("State:", 1)[1]
                    .splitlines()[0]
                    .strip()
                )
                if status.startswith(("T", "t")):
                    raise ValueError("Reader already stopped by another owner")
                write(
                    HERE / "held.json",
                    dict(utc=now(), invocation=row["invocation"], pid=pid),
                )
                signal_pid(fd, signal.SIGSTOP)
            time.sleep(min(hold, max(0, end - time.time())))
            with lock():
                thaw(fd, row)
            time.sleep(min(0.6, max(0, end - time.time())))
            tick = time.monotonic()
            last = counters(row)
            previous_time, previous = history[-1]
            interval = rates(previous, last, tick - previous_time, row["sockets"])
            history.append((tick, last))
            while len(history) > 1 and tick - history[1][0] >= 30:
                history.popleft()
            old_time, old = history[0]
            rolling = rates(old, last, tick - old_time, row["sockets"])
            if tick - old_time >= 25 and any(
                last["1b"][i] == old["1b"][i] for i in row["sockets"]["1b"]
            ):
                raise ValueError("One original verification stream stopped progressing")
            write(
                root / "latest.json",
                dict(
                    utc=now(),
                    seconds=tick - begin,
                    rolling_seconds=tick - old_time,
                    rolling_bps=rolling,
                    interval_bps=interval,
                    hold_seconds=hold,
                    initial=first,
                    current=last,
                ),
            )
            with (root / "samples.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        dict(
                            utc=now(),
                            elapsed=tick - begin,
                            hold_seconds=hold,
                            bps=interval,
                        )
                    )
                    + "\n"
                )
            if tick - begin > 15:
                factor = min(1.35, max(0.72, (rolling["1b"] / TARGET) ** 0.55))
                hold = min(12.0, max(0.10, (hold + 0.6) * factor - 0.6))
    except BaseException as exc:
        reason = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        with lock():
            thaw(fd, row)
        os.close(fd)
        last = counters(row)
        elapsed = time.monotonic() - begin
        same = all(i in last["1b"] for i in row["sockets"]["1b"])
        summary = dict(
            started=started,
            ended=now(),
            seconds=elapsed,
            reason=reason,
            pid=pid,
            invocation=row["invocation"],
            original_1b_streams_alive=same,
            initial=first,
            final=last,
        )
        try:
            summary["bps"] = rates(first, last, elapsed, row["sockets"])
        finally:
            write(root / "restored.json", summary)


if __name__ == "__main__":
    os.umask(0o077)
    command = sys.argv[1]
    if command == "pace":
        pace(float(sys.argv[2]), sys.argv[3])
    elif command == "sample":
        sample(float(sys.argv[2]), sys.argv[3])
    elif command in {"restore", "deadline"}:
        restore(command == "deadline")
    else:
        raise SystemExit("Unknown operation")
