"""Summarize step-level Kineto traces from distill train --profile-step."""

import argparse
import gzip
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

MASK = "distill.fa4_block_mask"
LOSS = "distill.fused_linear_cross_entropy"


def summarize(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    kernels = Counter()
    stage_us = Counter()
    stage_calls = Counter()
    detected_fa4 = defaultdict(Counter)
    loss_intervals = defaultdict(list)
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "user_annotation":
            continue
        name = event["name"]
        if name == MASK:
            stage_us["mask_cpu"] += event["dur"]
            stage_calls["mask_cpu"] += 1
        if name == LOSS:
            loss_intervals[event["pid"], event["tid"]].append(
                (event["ts"], event["ts"] + event["dur"])
            )
    for intervals in loss_intervals.values():
        intervals.sort()
    loss_launches = set()
    for event in events:
        if event.get("cat") not in {"cuda_runtime", "cuda_driver"}:
            continue
        correlation = event.get("args", {}).get("correlation")
        intervals = loss_intervals[event["pid"], event["tid"]]
        if correlation is not None and intervals:
            ts = event["ts"]
            index = bisect_right(intervals, (ts, float("inf"))) - 1
            if index >= 0 and ts <= intervals[index][1]:
                loss_launches.add(correlation)

    for event in events:
        if event.get("cat") != "kernel":
            continue
        name, duration = event["name"], event["dur"]
        lower = name.lower()
        if "nccl" in lower:
            stage = "communication_gpu"
        elif any(s in lower for s in ("flash_fwd", "flash_bwd", "fmha")):
            stage = "attention_gpu"
        elif event.get("args", {}).get("correlation") in loss_launches:
            stage = "fused_loss_gpu"
        else:
            stage = "other_gpu"
        stage_us[stage] += duration
        stage_calls[stage] += 1
        kernels[name] += duration
        if "flash_attncute" in lower:
            if "flashattentionforward" in lower:
                detected_fa4["forward"][name] += 1
            if "flashattentionbackwardsm" in lower:
                detected_fa4["backward"][name] += 1
    return {
        "trace": path.name,
        "summed_ms": {name: us / 1000 for name, us in sorted(stage_us.items())},
        "calls": dict(sorted(stage_calls.items())),
        "fa4_kernels": {name: dict(counts) for name, counts in detected_fa4.items()},
        "top_gpu_kernels_ms": {name: us / 1000 for name, us in kernels.most_common(8)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--require-fa4", action="store_true")
    args = parser.parse_args()
    reports = [summarize(path) for path in args.traces]
    if args.require_fa4:
        for report in reports:
            if set(report["fa4_kernels"]) != {"forward", "backward"}:
                parser.error(f"{report['trace']} is missing an FA4 forward or backward")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
