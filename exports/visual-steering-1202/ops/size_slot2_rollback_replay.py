"""Compare forward-only and reversible sorting on identical recorded actions."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "inference"))
from size_privileged_slots import INDEX, PrivilegedSlots, ReversiblePlacementSlots
from size_slot_routes import official_slot
from size_runtime import OUT
from size_official_cohort import save

def inspect(root):
    counts = Counter()
    cases = []
    for file in sorted(root.glob("seed-*/scorer.npz")):
        ep = file.parent
        initial = json.loads((ep / "initial.json").read_bytes())
        win = json.loads((ep / "result.json").read_bytes())["native_success"]
        origin = np.array(initial["xyz"])
        before = dict(left_gripper=initial["initial_qpos"][6], right_gripper=initial["initial_qpos"][13])
        old, new = PrivilegedSlots(origin), ReversiblePlacementSlots(origin)
        with np.load(file) as data:
            trace = data["step_xyz_tcp_grip_qpos"]
        coords = trace[:,1:10].reshape(-1, 3, 3)
        counts["episodes"] += 1
        counts["native_successes"] += int(win)
        targets = []
        for j,row in enumerate(trace):
            step = int(row[0])
            assert step == j+1
            after = dict(left_tcp_pose=row[10:13], right_tcp_pose=row[13:16], left_gripper=row[16], right_gripper=row[17])
            name = old.active
            if old.update(step, coords[j], before, after) and name in ("small", "middle"):
                idx = INDEX[name]
                tail = coords[j:,idx]
                if (np.linalg.norm(tail-tail[0],axis=1).max() > .045 and
                        not (official_slot(name, tail[-1]) and abs(tail[-1,2]-origin[idx,2]) <= .015)):
                    targets.append((name,step))
            new.update(step, coords[j], before, after)
            before = after
        revoked = [e for e in new.events if e["kind"]=="revoked"]
        counts["revocations"] += len(revoked)
        counts["historical_persistent_losses"] += len(targets)
        missed, unswitched = [], []
        for name,step in targets:
            times = [e["step"] for e in revoked if e["object"]==name and e["step"]>step]
            if not times:
                missed.append(name)
            if not times or not any(e["kind"]=="route" and e["active"]==name and e["step"]>=times[0] for e in new.events):
                unswitched.append(name)
        counts["persistent_losses_revoked"] += len(targets)-len(missed)
        counts["persistent_losses_routed"] += len(targets)-len(unswitched)
        revoked_set = set()
        rollbacks = []
        for e in new.events:
            if e["kind"] == "revoked":
                revoked_set.add(e["object"])
            elif e["kind"] in ("placed","restored"):
                revoked_set.discard(e["object"])
            elif e["kind"] == "route" and e["active"] in revoked_set:
                rollbacks.append(e)
        counts["episodes_with_rollback"] += int(bool(rollbacks))
        counts["successful_episodes_with_rollback"] += int(win and bool(rollbacks))
        if revoked or targets:
            cases.append(dict(seed=initial["seed"],native_success=win,reference_losses=targets,
                missed=missed,unswitched=unswitched,events=new.events,remaining_revoked=sorted(new.revoked)))
    return dict(counts=counts, cases=cases)

if __name__ == "__main__":
    reports = {}
    for label in ("prompt-task-256-cspd-adamw-step-50000","action-expert-raw-step-46000"):
        root = OUT / "evaluation96" / (label+"-train-origin192-v1") / "formal/A"
        report = inspect(root)
        assert report["counts"]["episodes"] == 192
        print(label, dict(report["counts"]),flush=True)
        print("missed/deferred",[(r["seed"],r["missed"],r["unswitched"]) for r in report["cases"] if r["unswitched"]],flush=True)
        reports[label] = report
    save(B/"public/size-slot2-rollback-replay.json",reports)
