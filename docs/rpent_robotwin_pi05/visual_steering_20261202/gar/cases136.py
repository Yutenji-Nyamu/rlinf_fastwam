"""Read only the completed 3 x 5 matrix. Rates come from the official scorer."""
from pathlib import Path
from collections import Counter
import json
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def evidence(case):
    start = np.array(read(case / "initial.json")["xyz"])
    with np.load(case / "scorer.npz", allow_pickle=False) as data:
        m = data["step_xyz_tcp_grip_qpos"]
    lift = m[:, 3] - start[0, 2]
    travel = start[1, 1] - m[:, 5]
    xy = m[:, 1:3] - m[:, 4:6]
    chunks = [json.loads(x) for x in (case / "chunks.jsonl").read_bytes().splitlines()]
    roles = [goal["role"] for c in chunks for goal in c["gar"]["goals"]]
    return dict(max_pull_mm=round(float(travel.max()) * 1000, 1),
                peak_lift_mm=round(float(lift.max()) * 1000, 1),
                early_shift_mm=round(float(np.linalg.norm(m[99, 1:3] - start[0, :2])) * 1000, 1),
                last_xy_mm=np.round(xy[-1] * 1000, 1).tolist(),
                last_height_mm=round(float(lift[-1]) * 1000, 1),
                phase_201=chunks[4]["gar"]["phase"] if len(chunks) > 4 else None,
                roles=roles)


def matrix(root):
    parent = read(root / "raw-selection/selected.json")
    offline = read(root / "conditioned.json")
    s = root / "guided-selection"
    specs = read(s / "candidates.json")
    rows, cases = [], {}
    assert len(specs) == 15
    for i, spec in enumerate(specs):
        x = read(s / (spec["label"] + ".json"))
        k, step = x["budget"], x["step"]
        assert x["n"] == 192 and x["numerical_width"] == 16 and k == i % 5
        assert sum(x["actual_counts"]) == x["calls"] and x["max_error"] <= 1e-5
        f = s / "rollouts" / spec["label"] / "formal/A"
        active = {int(d.name[5:]) for d in f.glob("seed-*") if (d / "result.json").exists()}
        failed = {j for j in active if not read(f / f"seed-{j}/result.json")["native_success"]}
        assert len(active) == 192 and sorted(failed) == sorted(x["failed"])
        assert x["success"] == len(active) - len(failed)
        if i == 0:
            seeds = active
        assert seeds == active
        if k == 0:
            ref, ref_step = failed, step
        assert ref_step == step
        tests = {j: evidence(f / f"seed-{j}") for j in sorted(failed)}
        cases[f"{step}-{k}"] = tests
        miss = [tests[j] for j in sorted(failed - ref)]
        fail_stage = Counter(t["phase_201"] for t in miss)
        rows.append(dict(step=step, budget=k, success=x["success"], failed=sorted(failed),
                         gained=sorted(ref - failed), lost=sorted(failed - ref),
                         lost_phase_201=dict(fail_stage),
                         lost_short_pull=sum(t["max_pull_mm"] < 125 for t in miss),
                         lost_low_lift=sum(t["peak_lift_mm"] < 25 for t in miss),
                         lost_shift_30mm=sum(t["early_shift_mm"] > 30 for t in miss),
                         counts=x["actual_counts"], calls=x["calls"], error=x["max_error"]))
    select = read(s / "selected.json")
    assert select["step"] == offline["step"]
    return dict(episodes=192 * len(rows), parent=parent["success"], selected=select["step"],
                offline={k: offline[k] for k in ("episodes", "step", "known_max_abs", "known_violations", "means")},
                rows=rows, cases=cases)


if __name__ == "__main__":
    import sys
    print(json.dumps(matrix(Path(sys.argv[1]))))
