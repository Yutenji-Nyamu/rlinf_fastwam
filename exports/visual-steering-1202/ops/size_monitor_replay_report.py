"""Score causal triggers on all saved size-sort attempts and independent physics replays."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_stage_monitor import SizeStageMonitor


def jsonfile(path):
    return json.loads(path.read_text())


def run(observer, views, original_success):
    stages, events, scored, mismatches = Counter(), [], 0, []
    for row in views:
        result = observer.observe(row["step"], row["blocks"], row["grippers"], row["tcp"],
                                  terminal=row["terminal"])
        stages.update([result["stage"]])
        if result["trigger"]:
            events.append({"step": row["step"], "reason": result["reason"], "arm":result["arm"]})
        if "native" in row:
            scored += 1
            if result["complete"] != row["native"]:
                mismatches.append(row["step"])
    return dict(initial_success=original_success, observations=len(views), stages=dict(stages),
                events=events, official_checks=scored, official_mismatches=mismatches)


def archive_rows(case, interval):
    status = jsonfile(case / "done.json")["status"]
    if status not in ("natural_success", "natural_failure", "recovered"):
        return None
    source = case / "policy"
    native = source / "native_steps/policy"
    actions = np.load(source / "executed-policy-actions.npy", mmap_mode="r")
    steps = [*range(0, len(actions), interval), len(actions)]
    rows = []
    for t in steps:
        index = min(t, len(actions) - 1)
        prefix = "" if index == t else "after_"
        with np.load(native / f"step-{index:06d}.npz", allow_pickle=False) as values:
            rows.append(dict(step=t, blocks={},
                             tcp={a: values[prefix+a+"_tcp_pose"][:3].tolist() for a in ("left", "right")},
                             grippers={a: float(values[prefix+a+"_gripper"]) for a in ("left", "right")},
                             terminal=t == len(actions)))
    return (status == "natural_success"), rows


def aggregate(rows):
    agg = {}
    for label, cases in (("success", [r for r in rows if r["initial_success"]]),
                         ("failure", [r for r in rows if not r["initial_success"]])):
        agg[label] = dict(episodes=len(cases), recalled=sum(bool(r["events"]) for r in cases),
                          first_actions=[r["events"][0]["step"] for r in cases if r["events"]])
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("physics", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--final-stall", type=int, default=100)
    parser.add_argument("--interval", type=int, default=25)
    args = parser.parse_args()
    cases = {}
    for case in sorted(args.rollouts.glob("seed-*")):
        res = archive_rows(case, args.interval)
        if res:
            cases[int(case.name.split("-")[-1])] = res
    def score(keys, threshold):
        return {s: run(SizeStageMonitor(threshold), cases[s][1], cases[s][0]) for s in keys}

    # Disjoint fixed seed parities. Development is the only split used to pick thresholds.
    development = {s for s in cases if s % 2 == 0}
    validation = set(cases) - development
    swept = {t: aggregate(score(sorted(development), t).values()) for t in (75, 100, 150, 200)}
    valid = score(sorted(validation), args.final_stall)
    physical = {}
    for path in sorted(args.physics.glob("*/done.json")):
        seed = int(path.parent.name)
        receipt = jsonfile(path)
        view = [json.loads(s) for s in (path.parent / "poses.jsonl").read_text().splitlines()]
        view = [r for i, r in enumerate(view) if r["step"] % args.interval == 0 or i == len(view)-1]
        for i, row in enumerate(view):
            row["blocks"] = {k: {"world_xyz": v} for k, v in row["blocks"].items()}
            row["terminal"] = i == len(view) - 1
        physical[seed] = {"replay":receipt, **run(SizeStageMonitor(args.final_stall), view, receipt["replay_success"])}
    report = dict(task="blocks_ranking_size", interval_actions=args.interval,
                  archive_input="measured TCP and grippers; no per-block XYZ in original logs",
                  development_even=swept, locked_stall_steps=args.final_stall,
                  held_out_odd=aggregate(valid.values()), held_out_rows=valid, physical_oracle=physical)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("held_out_rows", "physical_oracle")}))
    for seed, row in physical.items():
        print(seed, row["replay"], row["events"], row["official_checks"], row["official_mismatches"])


if __name__ == "__main__":
    main()
