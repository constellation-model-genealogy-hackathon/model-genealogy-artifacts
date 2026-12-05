"""Read TCP counters for named processes from the local socket table."""

import re
import subprocess


def sockets(pids):
    rows = subprocess.check_output(["ss", "-tinpeH"], text=True).splitlines()
    found = {}
    for head, info in zip(rows, rows[1:]):
        pid = re.search(r"\bpid=(\d+),", head)
        inode = re.search(r"\bino:(\d+)", head)
        received = re.search(r"\bbytes_received:(\d+)", info)
        if pid and inode and received and int(pid[1]) in pids and info.startswith(("\t", " ")):
            found[(pids[int(pid[1])], inode[1])] = int(received[1])
    return found
