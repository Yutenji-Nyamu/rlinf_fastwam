"""Measure overlap of physical NCCL and other GPU work in one rank's Kineto trace."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def overlap(events):
    boundaries = defaultdict(Counter)
    for event in events:
        if event.get("ph") != "X" or event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        name = event["name"].lower()
        # Kineto may additionally project PyTorch/NCCL annotations onto the GPU lanes.
        if name.startswith(("nccl:", "fullyshardeddataparallel.")) or "stream" not in event.get("args", {}):
            continue
        if "nccl" in name:
            kind = "gather" if "allgather" in name or "all_gather" in name else "other_collective"
        else:
            kind = "other_device_work"
        start = event["ts"]
        boundaries[start][kind] += 1
        boundaries[start+event["dur"]][kind] -= 1
    active, totals = Counter(), Counter()
    previous = None
    for t, changes in sorted(boundaries.items()):
        if previous is not None:
            dt = t - previous
            if active["gather"]:
                totals["gather_union"] += dt
                where = "gather_with_other_work" if active["other_device_work"] else "gather_without_other_work"
                totals[where] += dt
            if active["gather"] or active["other_collective"] or active["other_device_work"]:
                totals["device_busy_union"] += dt
        active.update(changes)
        previous = t
    return {key+"_ms": round(value/1000, 3) for key, value in totals.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", nargs="+", type=Path)
    args = cli.parse_args()
    for path in args.traces:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            result = overlap(json.load(stream)["traceEvents"])
        print(json.dumps({"trace": path.name, **result}))


if __name__ == "__main__":
    main()
