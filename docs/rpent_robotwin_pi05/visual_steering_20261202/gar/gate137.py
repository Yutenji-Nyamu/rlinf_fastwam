"""Offline whole-rollout switch. Choose with the guided first action block only."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


THRESHOLDS = (10, 30, 60, 90)


def read(path):
    return json.loads(path.read_bytes())


def max_jump_deg(actions):
    # Consecutive command pairs 1->2 through 49->50, six joints per arm, no grippers.
    arms = actions[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].astype(float)
    assert arms.shape == (50, 12) and np.isfinite(arms).all()
    return float(np.rad2deg(np.abs(np.diff(arms, axis=0))).max())


def first_block(case):
    with (case / "chunks.jsonl").open("rb") as stream:
        first = json.loads(stream.readline())
    assert first["start"] == 0
    with np.load(case / "input-0000.npz", allow_pickle=False) as data:
        signature = tuple(hashlib.sha256(data[key].tobytes()).digest()
                          for key in ("model_head", "wrists", "state"))
        jump = max_jump_deg(data["actions"])
    return signature + (first["instruction"], first["noise_seed"]), jump


def compare(seeds, base_wins, guided_wins, fallback):
    selected = (base_wins & fallback) | (guided_wins - fallback)
    rescued = (base_wins - guided_wins) & fallback
    rejected = (guided_wins - base_wins) & fallback
    assert len(selected) == len(guided_wins) + len(rescued) - len(rejected)
    return dict(n=len(seeds), k0=len(base_wins), guided=len(guided_wins),
                fallback=len(fallback), keep=len(seeds - fallback),
                rescued=len(rescued), false_reject=len(rejected),
                fallback_both_win=len(fallback & base_wins & guided_wins),
                fallback_both_fail=len(fallback - base_wins - guided_wins),
                success=len(selected), vs_k0=len(selected) - len(base_wins),
                gained_vs_k0=len(selected - base_wins), lost_vs_k0=len(base_wins - selected))


def audit(root):
    s = root / "guided-selection"
    specs = {(r["step"], r["budget"]): r["label"] for r in read(s / "candidates.json")}
    steps = (44000, 45000, 50000)
    assert len(specs) == len(steps) * 5
    choices, cases, signatures = {}, {}, {}
    for step in steps:
        for k in range(5):
            folder = s / "rollouts" / specs[step, k] / "formal/A"
            paths = {int(p.parent.name[5:]): p.parent for p in folder.glob("seed-*/input-0000.npz")}
            assert len(paths) == 192
            cases[step, k] = paths
            pairs = {seed: first_block(case) for seed, case in paths.items()}
            signatures[step, k] = {seed: sig for seed, (sig, _) in pairs.items()}
            assert signatures[step, k] == signatures[step, 0]
            if k:
                for t in THRESHOLDS:
                    choices[step, k, t] = {seed for seed, (_, jump) in pairs.items() if jump > t}

    # Every decision is frozen before any result is read. Score intact historical runs only.
    wins = {}
    for key, paths in cases.items():
        wins[key] = {seed for seed, case in paths.items() if read(case / "result.json")["native_success"]}
        official = read(s / (specs[key] + ".json"))
        assert set(paths) - wins[key] == set(official["failed"]) and len(wins[key]) == official["success"]
    rows, detail = [], {}
    for (step, k, t), fallback in choices.items():
        base, guided = wins[step, 0], wins[step, k]
        row = compare(set(cases[step, k]), base, guided, fallback)
        rows.append(dict(step=step, k=k, threshold_deg=t, **row))
        if t == 30 and k == 4:
            detail[step] = dict(fallback=sorted(fallback), rescued=sorted((base - guided) & fallback),
                                false_reject=sorted((guided - base) & fallback),
                                gained_vs_k0=sorted(guided - base - fallback),
                                lost_vs_k0=sorted(base - guided - fallback))
    summary = []
    for k in range(1, 5):
        for t in THRESHOLDS:
            group = [x for x in rows if (x["k"], x["threshold_deg"]) == (k, t)]
            assert len(group) == 3
            summary.append(dict(k=k, threshold_deg=t, **{key: sum(x[key] for x in group) for key in row}))
    return dict(paired_per_comparison=192, paired_comparisons=len(choices) // len(THRESHOLDS),
                paired_on=["seed", "model_head", "wrists", "state", "instruction", "noise_seed"],
                switch_rule="max absolute consecutive joint difference in guided block 1 > threshold",
                k4_30_seeds=detail, rows=rows, pooled_by_k=summary)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=1))
