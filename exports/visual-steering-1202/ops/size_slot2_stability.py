"""Audit privileged switches against the next physical observations of fixed policy runs."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "inference"))
from size_privileged_slots import INDEX, PrivilegedSlots
from size_slot_routes import official_slot

def audit(root):
    counts = Counter()
    exceptions = []
    for file in sorted(root.glob("seed-*/scorer.npz")):
        initial = json.loads((file.parent / "initial.json").read_bytes())
        won = json.loads((file.parent / "result.json").read_bytes())["native_success"]
        origin = np.asarray(initial["xyz"])
        with np.load(file) as data:
            trace = data["step_xyz_tcp_grip_qpos"]
        router = PrivilegedSlots(origin)
        before = dict(left_gripper=initial["initial_qpos"][6], right_gripper=initial["initial_qpos"][13])
        events = []
        for j, row in enumerate(trace):
            step = int(row[0])
            after = dict(left_tcp_pose=row[10:13], right_tcp_pose=row[13:16], left_gripper=row[16], right_gripper=row[17])
            name = router.active
            if router.update(step, row[1:10].reshape(3, 3), before, after):
                events.append((name, step))
                if name in ("small", "middle"):
                    counts["switches"] += 1
                    idx = INDEX[name]
                    future = trace[j+1:j+11, 1:10].reshape(-1, 3, 3)[:, idx]
                    if len(future) == 10:
                        counts["full_followup"] += 1
                        if all(official_slot(name, pos) and abs(pos[2]-origin[idx, 2]) <= .015 for pos in future):
                            counts["remains_placed_next_10"] += 1
                        else:
                            exceptions.append(dict(seed=initial["seed"], object=name, step=step, kind="left_region_within_10"))
                    remaining = trace[j+1:, 1:10].reshape(-1, 3, 3)[:, idx]
                    if len(remaining) and np.max(np.linalg.norm(remaining - row[1:10].reshape(3, 3)[idx], axis=1)) > .045:
                        counts["later_displacement_over_45mm"] += 1
                        last = remaining[-1]
                        if not (official_slot(name, last) and abs(last[2] - origin[idx, 2]) <= .015):
                            counts["later_displaced_and_outside_at_end"] += 1
                            counts["native_success_despite_final_exit" if won else "native_failure_with_final_exit"] += 1
            before = after
        if won and len(events) < 2:
            exceptions.append(dict(seed=initial["seed"], kind="terminal_before_two_switches", events=events,
                                   final_xyz=trace[-1, 1:10].reshape(3, 3).tolist(), initial_xyz=initial["xyz"]))
        counts["episodes"] += 1
    return dict(counts=counts, exceptions=exceptions)

if __name__ == "__main__":
    from size_runtime import OUT
    from size_official_cohort import save
    root = OUT / "evaluation96/prompt-task-256-cspd-adamw-step-50000-train-origin192-v1/formal/A"
    report = audit(root)
    print(report["counts"])
    save(B / "public/size-slot2-stability.json", report)
