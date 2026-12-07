"""Check a candidate repeated-grasp alarm on recorded physics; leaves formal A/B unchanged."""
import json
from pathlib import Path
from collections import Counter

import numpy as np

from size_dev_recovery import ARMS, NAMES, read, save
from size_runtime import EVALUATION, OUT
from size_stage_monitor import pairs_in_order


def first_alarm_samples(initial_xyz, observations):
    # Empty-space closes have no object identity. Ask whether any manipulation
    # progress occurred across three completed close/open cycles by the same arm.
    active = {}
    previous = {arm: False for arm in ARMS}
    attempts = {arm: 0 for arm in ARMS}
    previous_pairs = pairs_in_order({name:np.asarray(point) if point is not None else None
                                     for name,point in zip(NAMES, initial_xyz)})
    for step, xyz, grippers in observations:
        if xyz is None:
            # An occluded block might have been lifted. An unobserved close/open
            # cycle is never evidence for an empty grasp.
            active.clear()
            attempts = {arm: 0 for arm in ARMS}
            previous = dict(zip(ARMS, grippers <= .5))
            previous_pairs = [None, None]
            continue
        pairs = pairs_in_order(dict(zip(NAMES, xyz)))
        if any(new and not old for old, new in zip(previous_pairs, pairs)):
            attempts = {arm: 0 for arm in ARMS}
            active.clear()
        previous_pairs = pairs
        for i, arm in enumerate(ARMS):
            closed = grippers[i] <= .5
            if closed and not previous[arm]:
                active[arm] = xyz[:, 2].copy()
            if arm in active:
                if any(xyz[:, 2] - active[arm] > .025):
                    del active[arm]
                    attempts[arm] = 0
                elif not closed:
                    del active[arm]
                    attempts[arm] += 1
                    if attempts[arm] == 3:
                        return dict(step=int(step), arm=arm)
            previous[arm] = closed
    return None


def first_alarm(initial, trace):
    return first_alarm_samples(initial["xyz"], ((r[0], r[1:10].reshape(3,3), r[16:18]) for r in trace[24::25]))


def visual_replay(root):
    counts, events = Counter(), []
    for path in sorted(root.glob("seed-*/result.json")):
        monitor = path.parent / "monitor.jsonl"
        if not monitor.exists():
            continue
        record = read(path)
        with np.load(path.parent/"scorer.npz", allow_pickle=False) as z:
            trace = z["step_xyz_tcp_grip_qpos"]
        physical = first_alarm(read(path.parent/"initial.json"), trace)
        initial = [None] * len(NAMES)
        initial_masks, later_masks = set(), set()
        observations = []
        for line in monitor.read_text().splitlines():
            event = json.loads(line)
            step = event["step"]
            if step % 25:
                continue
            blocks = event["blocks"]
            masks = {n for n in NAMES if (blocks.get(n) or {}).get("visible", False)}
            points = [(blocks.get(n) or {}).get("world_xyz") if (blocks.get(n) or {}).get("visible", True)
                      else None for n in NAMES]
            if not step:
                initial = [np.asarray(p) if p is not None else None for p in points]
                initial_masks = masks
                continue
            later_masks.update(masks)
            visible = all(p is not None for p in points)
            counts["observations"] += 1
            counts["all_visible"] += visible
            counts["all_masks"] += len(masks) == len(NAMES)
            observations.append((step, np.asarray(points) if visible else None, trace[step-1,16:18]))
        visual = first_alarm_samples(initial, observations)
        counts["episodes"] += 1
        counts[f"initial_masks_{len(initial_masks)}"] += 1
        if 0 < len(initial_masks) < len(NAMES):
            counts["partial_reset_still_missing_identity_at_end"] += len(initial_masks | later_masks) < len(NAMES)
        counts["physics_alert"] += bool(physical)
        counts["vision_alert"] += bool(visual)
        same = bool(visual and physical and visual["arm"] == physical["arm"] and abs(visual["step"]-physical["step"]) <= 75)
        counts["same_arm_within_75"] += same
        if visual or physical:
            events.append(dict(seed=record["seed"], native_success=record["native_success"],
                               physics=physical, vision=visual, same_arm_within_75=same))
    return dict(counts=dict(counts), events=events)


def cohort(root):
    counts, flags = Counter(), []
    for path in sorted(root.glob("seed-*/result.json")):
        r = read(path)
        label = "success" if r["native_success"] else "failure"
        counts[label] += 1
        with np.load(path.parent/"scorer.npz", allow_pickle=False) as z:
            alarm = first_alarm(read(path.parent/"initial.json"), z["step_xyz_tcp_grip_qpos"])
        if alarm:
            counts[label+"_flagged"] += 1
            flags.append(dict(seed=r["seed"], outcome=label, **alarm))
    return dict(counts=dict(counts), flagged=flags)


if __name__ == "__main__":
    result = dict(mode="offline_privileged_candidate", official_results_unchanged=True,
                  archived=cohort(OUT/"evaluation/base/formal/A"),
                  fresh=cohort(EVALUATION/"base/formal/A"))
    save(EVALUATION/"repeat-grasp-audit.json", result)
    visual = visual_replay(EVALUATION/"base/formal/B")
    save(EVALUATION/"repeat-grasp-visual.json", dict(mode="recorded_sam_depth_and_grippers", **visual))
    print(json.dumps({k:result[k]["counts"] for k in ("archived", "fresh")}))
    print(json.dumps(visual["counts"]))
