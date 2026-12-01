"""Collect CPU-side timings already written by the four simulator children on each GPU."""
import bisect
import json
from pathlib import Path


def completed(path):
    return [row for line in path.read_bytes().splitlines() if line.endswith(b"}")
            for row in [json.loads(line)] if row.get("event") == "wave_complete" and row.get("mode") == "train"]


def collect(root):
    output = {}
    for gpu in (5, 6):
        prefix = f"native-g{gpu}"
        parents = completed(root / prefix / "timing.jsonl")[-160:]
        children = [completed(root / f"{prefix}-p{i}" / "timing.jsonl") for i in range(4)]
        times = [[row["time"] for row in child] for child in children]
        waves = []
        for parent in parents:
            end = parent["time"]
            start = end - parent["seconds_with_startup"]
            if len(parent["lanes_per_process"]) != 4:
                continue
            shards = []
            for records, stamps in zip(children, times):
                first, last = bisect.bisect_left(stamps, start), bisect.bisect_right(stamps, end)
                if last - first != 1:
                    break
                child = records[first]
                shards.append([round(child[name], 4) for name in
                               ("action_seconds", "observation_seconds", "reset_seconds")])
            if len(shards) == 4:
                waves.append(dict(end=round(end, 2), width=sum(parent["lanes_per_process"]), shards=shards))
        output[str(gpu)] = waves
    return output


if __name__ == "__main__":
    print(json.dumps(collect(Path.home() / "deployment-20261130/bottle-stage256-56"), separators=(",", ":")))
