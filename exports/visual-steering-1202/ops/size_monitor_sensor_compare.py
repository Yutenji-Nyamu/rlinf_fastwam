"""Compare independent size-stage observers on synchronised simulator frames."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_stage_monitor import NAMES, SizeStageMonitor


def read_rows(path):
    return {r["step"]: r for r in (json.loads(line) for line in path.read_text().splitlines())}


def compare(directory, vision_name):
    truth = read_rows(directory / "poses.jsonl")
    visual = read_rows(directory / vision_name)
    if set(truth) != set(visual):
        raise ValueError(f"Vision did not process every stored step of {directory.name}")
    oracle, monitor = SizeStageMonitor(), SizeStageMonitor()
    events = {"oracle": [], "vision": []}
    coverage = Counter()
    xy_mm = []
    native_errors = []
    visible_stage_agree = 0
    edge_confusion = Counter()
    for index, row in truth.items():
        ob = {k: {"world_xyz": v} for k, v in row["blocks"].items()}
        vb = visual[index]["blocks"]
        o = oracle.observe(index, ob, row["grippers"], row["tcp"], terminal=index==max(truth))
        v = monitor.observe(index, vb, row["grippers"], row["tcp"], terminal=index==max(truth))
        for tag, res in (("oracle", o), ("vision", v)):
            if res["trigger"]:
                events[tag].append([index, res["reason"], res["arm"]])
        if o["complete"] != row["native"]:
            native_errors.append(index)
        for k in NAMES:
            if k in v["visible"]:
                error = np.linalg.norm(np.array(ob[k]["world_xyz"])[:2] - np.array(vb[k]["world_xyz"])[:2])
                xy_mm.append(1000 * error)
        coverage[len(v["visible"])] += 1
        visible_stage_agree += int(v["stage"] == o["stage"])
        for pred, actual in zip(v["pairs"], o["pairs"]):
            edge_confusion["unknown" if pred is None else "agree" if pred == actual else "disagree"] += 1
    return dict(seed=int(directory.name), success=truth[max(truth)]["native"], observations=len(truth),
                events=events, visible_block_counts=dict(coverage), row_edges=dict(edge_confusion),
                observed_xy_mm_median=round(float(np.median(xy_mm)),1) if xy_mm else None,
                observed_xy_mm_p90=round(float(np.percentile(xy_mm,90)),1) if xy_mm else None,
                stage_agreement=visible_stage_agree, native_equivalence_errors=native_errors)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--vision-name", default="vision.jsonl")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args=parser.parse_args()
    report=dict(interval=25, sensor_read_file=args.vision_name,
                rows=[compare(args.directory / str(s), args.vision_name) for s in args.seeds])
    args.out.write_text(json.dumps(report,indent=2) + "\n")
    print(json.dumps(report))
