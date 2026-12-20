"""Read audited two-wave GAR metrics from the original evaluation directory (Linux)."""
import argparse
import json
from pathlib import Path
import statistics as st
import subprocess
import time


def read(path):
    return json.loads(path.read_bytes())


def birth(path):
    # Files copied across mounts no longer have their original creation time.
    stamp = subprocess.check_output(["stat", "-c", "%w", str(path)], text=True).strip()
    if stamp == "-":
        raise ValueError("Need original policy logs on a filesystem with birth time")
    return time.mktime(time.strptime(stamp[:19], "%Y-%m-%d %H:%M:%S")) + float(stamp[19:].split()[0])


def measure(root, spec):
    report = root / (spec["label"] + ".json")
    folder = root / "rollouts" / spec["label"] / "formal/A"
    rows = {r["seed"]: r for r in map(read, folder.glob("seed-*/result.json"))}
    if len(rows) != 192 or sum(r["native_success"] for r in rows.values()) != read(report)["success"]:
        raise ValueError("Require the complete audited cohort")
    expected = {(s, i + 1) for s, r in rows.items() for i in range(r["calls"])}
    calls, waves = [], [[], []]
    start = min(birth(p) for p in folder.glob("policy-g?.log"))
    gaps, first_times = [], []
    for log in sorted(folder.glob("batches-g?.jsonl")):
        card = log.stem.split("-")[-1]
        batches = list(map(json.loads, log.read_bytes().splitlines()))
        records = sorted(folder.glob(f"wave-*-{card}.json"))
        if len(records) != 2:
            raise ValueError("Use a separate breakdown for retries or additional waves")
        for pair, f in zip(waves, records):
            r = read(f)
            seeds = r["completed"]
            if r["code"] or r["invalid"] or r["stalled"] or len(seeds) != 48:
                raise ValueError("Incomplete wave")
            t0 = int(f.stem.split("-")[1]) / 1e9
            t1 = t0 + r["seconds"]
            bs = [b for b in batches if t0 <= b["time"] <= t1]
            pair.append((t0, bs[0]["time"] - bs[0]["seconds"], bs[-1]["time"], t1))
            for b in bs:
                for req in b["requests"]:
                    if req["numerical_width"] != 16 or req["seed"] not in seeds:
                        raise ValueError("Batch width or wave membership mismatch")
                    calls.append((req["seed"], req["call"]))
            for i in range(r["lanes"]):
                marks = [(folder / f"seed-{s}" / "initial.json").stat().st_mtime
                         for s in seeds[i::r["lanes"]]]
                if len(marks) != 12 or marks != sorted(marks) or marks[0] < t0:
                    raise ValueError("Need original times and 12 serial scene starts per worker")
                first_times.append(marks[0] - t0)
                gaps.extend(b-a for a, b in zip(marks, marks[1:]))
    if len(calls) != len(expected) or set(calls) != expected:
        raise ValueError("Missing or repeated policy requests")
    parts = []
    end = start
    for pair in waves:
        if len(pair) != 2:
            raise ValueError("Expected two devices")
        begin = min(w[0] for w in pair)
        # Attribute elapsed time to the device that finished last, never add parallel workers.
        _, first, last, done = max(pair, key=lambda w: w[-1])
        if not end <= begin <= first <= last <= done:
            raise ValueError("Check log timestamps")
        parts.append(dict(before=round(first-begin, 3), run=round(last-first, 3),
                          drain=round(done-last, 3)))
        end = done
    wall = report.stat().st_mtime - start
    load = min(w[0] for w in waves[0]) - start
    other = wall - load - sum(sum(p.values()) for p in parts)
    if other < -0.02:
        raise ValueError("Report predates measured completion")
    return dict(step=spec["step"], budget=spec.get("budget"), success=read(report)["success"],
                failed=sorted(s for s, r in rows.items() if not r["native_success"]),
                calls=len(calls), actions=sum(r["steps"] for r in rows.values()),
                wall=round(wall, 3), load=round(load, 3), waves=parts, other=round(other, 3),
                worker_first_median=round(st.median(first_times), 3),
                next_scene_median=round(st.median(gaps), 3))


def collect(root):
    return [measure(root, spec) for spec in read(root/"candidates.json")
            if (root/(spec["label"] + ".json")).is_file()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="original raw-selection or guided-selection directory")
    print(json.dumps(collect(parser.parse_args().selection), indent=2))
