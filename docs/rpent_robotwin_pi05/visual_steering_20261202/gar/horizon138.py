"""CPU-only audit of native GAR episode limits, stop steps and failed suffixes."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def traces(case, init, end):
    with np.load(case / "scorer.npz", allow_pickle=False) as log:
        m = log["step_xyz_tcp_grip_qpos"]
    assert m.shape == (end, 29) and np.array_equal(m[:, 0], np.arange(1, end + 1))
    assert init["xyz"][0][0] < 0  # object on the left
    obj = 1000 * m[:, 1:4]
    xy = obj[:, :2] - 1000 * m[:, 4:6]
    dz = obj[:, 2] - 1000 * init["xyz"][0][2]
    return m, obj, xy, dz


def inspect_failure(case, init, chunks):
    m, obj, xy, dz = traces(case, init, 700)
    # Horizontal and vertical criteria only. Native success also requires opening the gripper.
    horiz = np.max(np.abs(xy), axis=1)
    inside = (horiz < 50) & (dz > 7) & (dz < 120)
    gap = np.maximum.reduce((horiz - 50, 7 - dz, dz - 120, np.zeros_like(dz)))

    def moved(points, since=600):
        return float(np.linalg.norm(points[since:] - points[since - 1], axis=1).max())

    return dict(seed=init["seed"], phase=chunks[-1]["gar"]["phase"],
                points_last=len(chunks[-1]["gar"]["goals"]),
                points_after300=sum(len(c["gar"]["goals"]) for c in chunks if c["start"] >= 300),
                ever_xyz_after300=bool(inside[300:].any()),
                object_after300=moved(obj, 300), object=moved(obj),
                left=moved(m[:, 7:10] * 1000), right=moved(m[:, 10:13] * 1000),
                final_xy_ok=bool(horiz[-1] < 50), final_z_ok=bool(7 < dz[-1] < 120),
                xy_mm=xy[-1].round(2).tolist(), dz_mm=round(float(dz[-1]), 2),
                best_gap=float(gap[600:].min()), end_gap=float(gap[-1]),
                improvement=float(gap[599] - gap[-1]))


def summarize_failure(records):
    def quantiles(key):
        return np.percentile([r[key] for r in records], [50, 95, 100]).round(3).tolist()

    def counts(key, *cuts):
        return {str(c): sum(r[key] <= c for r in records) for c in cuts}

    return dict(n=len(records), unique_seeds=len({r["seed"] for r in records}),
                last_phase=dict(Counter(r["phase"] for r in records)),
                with_points_last=sum(r["points_last"] > 0 for r in records),
                with_points_after300=sum(r["points_after300"] > 0 for r in records),
                xyz_after300=sum(r["ever_xyz_after300"] for r in records),
                final_xy_ok=sum(r["final_xy_ok"] for r in records),
                final_z_ok=sum(r["final_z_ok"] for r in records),
                final_xyz_ok=sum(r["final_z_ok"] and r["final_xy_ok"] for r in records),
                object_after300_mm_le=counts("object_after300", 1, 5, 10),
                object_after600_mm_le=counts("object", 1, 5, 10),
                best_gap_after600_mm_le=counts("best_gap", 1, 5, 10, 20),
                end_gap_mm_le=counts("end_gap", 1, 5, 10, 20),
                p50_p95_max_mm={k: quantiles(k) for k in
                                ("object", "left", "right", "best_gap", "end_gap", "improvement")})


def summarize(rows):
    wins = [n for seed, n, ok in rows if ok]
    return dict(n=len(rows), wins=len(wins), fail_at700=sum(not ok and n == 700 for _, n, ok in rows),
                success_p50_p90_p95_p99_max=np.percentile(wins, [50, 90, 95, 99, 100]).round(2).tolist(),
                wins_by_step={str(c): sum(n <= c for n in wins) for c in (250, 275, 280, 300, 350, 400, 700)},
                wins_after300=sorted([[seed, n] for seed, n, ok in rows if ok and n > 300]))


def audit(root, soft=None):
    runs = []
    for stage, tag in (("guided-selection", "GAR"), ("raw-selection", "AE")):
        directory = root / stage
        specs = read(directory / "candidates.json")
        assert len(specs) == (15 if tag == "GAR" else 3)
        for item in specs:
            folder = directory / "rollouts" / item["label"] / "formal/A"
            runs.append((tag, item["step"], item.get("budget"), folder))
    if soft:
        runs.append(("reopen", 27000, None, soft))

    groups, failures, seed61, pooled = [], [], {}, {"GAR": [], "AE": []}
    cohort = None
    for tag, step, k, folder in runs:
        rows, failed, bank = [], [], {}
        name = f"{tag}-{step}" + ("" if k is None else f"-k{k}")
        for case in sorted(folder.glob("seed-*")):
            if not (case / "result.json").exists():
                continue
            init, r = read(case / "initial.json"), read(case / "result.json")
            assert init["task"] == "put_object_cabinet" and init["condition"] == r["condition"] == "A"
            assert (init["limit"], init["horizon"], init["denoising_steps"]) == (700, 50, 10)
            seed, n, ok = r["seed"], r["steps"], r["native_success"]
            assert seed == init["seed"] == int(case.name[5:]) and 1 <= n <= 700 and (ok or n == 700)
            bank[seed] = (init["language_protocol"], init["goal"])
            rows.append((seed, n, ok))
            chunks = list(map(json.loads, (case / "chunks.jsonl").read_bytes().splitlines()))
            assert r["calls"] == len(chunks) and chunks[-1]["end"] == n
            if tag != "reopen":
                assert [c["start"] for c in chunks] == list(range(0, n, 50))
                assert [c["end"] for c in chunks] == [min(a + 50, n) for a in range(0, n, 50)]
            if tag == "GAR" and not ok:
                failed.append(inspect_failure(case, init, chunks))
            if seed == 61:
                m, obj, xy, dz = traces(case, init, n)
                sample = sorted({i for i in [250, 300, 350, 600, n] if i <= n})
                seed61[name] = dict(success=ok, steps=n, xy_dz_mm_and_left_gripper={
                    str(i): [*xy[i-1].round(2).tolist(), round(float(dz[i-1]), 3), round(float(m[i-1, 13]), 6)]
                    for i in sample})
        if cohort is None:
            cohort = bank
        assert len(rows) == len(bank) == 192 and bank == cohort
        group = dict(name=name, **summarize(rows))
        if tag in pooled:
            pooled[tag].extend(rows)
        if failed:
            group["suffix"] = summarize_failure(failed)
            failures.extend(dict(run=name, **r) for r in failed)
        groups.append(group)
    examples = [{**r, **{k: round(v, 3) for k, v in r.items() if isinstance(v, float)}}
                for r in failures if r["object"] > 5 or r["best_gap"] <= 5 or r["final_xy_ok"]]
    return dict(limit=700, block=50, groups=groups, totals={k: summarize(v) for k, v in pooled.items()},
                gar_failure_suffix=summarize_failure(failures), suffix_examples=examples, seed61=seed61)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=1))
