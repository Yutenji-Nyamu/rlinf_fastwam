"""Run beside pool182.py in the existing joint job's preparation directory.
Read the saved draw, per-segment mappings and frozen image hashes, with no GPU.
The replay measures the input order and memory cost, not an alternative training run.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

A = Path.cwd()
D = A.parents[1] / "handoff182/joint"
sys.path.insert(0, str(A.parents[1] / "train174-32-12"))
import compact182
from pool182 import drawing, NEW, RAW, BASE, STYLES

GIB = 2**30
BYTES = 17_842_176 + 3_145_728 + 36
N = 32 * 500


def read(path):
    return json.loads(path.read_bytes())


def saved_only(rows, folder):
    with np.load(folder / "drawer_hashes.npz") as f:
        return {k: f[k] for k in f.files if k != "stamp"}


def replay():
    info = read(D / "dense158/manifest159.json")
    meta = read(D / "population.json")
    cfg = read(D / "draws32.json")
    schedule = np.load(D / "draws32.npy")
    before, task, category, episode, _ = drawing(D, info, 32, "joint", True)
    for x, key in [(before, "source_sha256"), (schedule, "draw_sha256")]:
        assert hashlib.sha256(x.tobytes()).hexdigest() == cfg[key]
    # Only this process uses the stored image digests. Never rebuild them here.
    original = compact182.drawer_frames
    try:
        compact182.drawer_frames = saved_only
        group = compact182.aliases(info, A / "prefix-hashes", meta["expanded"], NEW)
    finally:
        compact182.drawer_frames = original
    which = np.zeros(len(group), dtype=np.int8)
    role = np.zeros_like(which)
    role[RAW:BASE] = STYLES.index("recovery")
    ep = np.empty(len(group), dtype=np.int32)
    ranges = read(A.parents[1] / "train174-32-12/mix143.json")["all"]
    ends = np.cumsum([x["spans"][0][1] - x["spans"][0][0] for x in ranges])
    ep[:NEW] = -2 - np.searchsorted(ends, np.arange(NEW) % BASE, side="right")
    start = NEW
    for j, row in enumerate(info):
        k = STYLES.index(row["style"])
        end = start + len(row["starts"]) * (1 + (k < 4))
        which[start:end] = row["t"]
        role[start:end] = k
        ep[start:end] = j
        start = end
    assert start == len(group)
    assert np.array_equal(which[schedule], task)
    assert np.array_equal(role[schedule], category)
    assert np.array_equal(ep[schedule], episode)
    halves = np.array_split(schedule, 2)
    for x, y in zip(halves, np.array_split(before, 2)):
        assert np.array_equal(np.sort(x), np.sort(y))
    segments = []
    seen = np.zeros(len(group), dtype=bool)
    all_slots = []
    for i, (lo, hi) in enumerate(zip(cfg["edges"], cfg["edges"][1:])):
        cut = slice(lo * 32, hi * 32)
        chosen = schedule[cut]
        idx, _, _ = compact182.mapping(chosen, group)
        assert np.array_equal(idx, np.load(D / f"active/32-{i}/order.npy"))
        assert len(idx) == len(np.unique(group[chosen]))
        actual = group[chosen]
        slots = group[idx]
        prev = all_slots[-1] if i else np.empty(0, dtype=np.int32)
        x = dict(start=lo, stop=hi, task_counts=np.bincount(task[cut]).tolist(),
                 category_counts=np.bincount(category[cut]).tolist(),
                 unique_episodes=len(np.unique(episode[cut])),
                 features=len(slots), raw_features=len(np.unique(group[before[cut]])),
                 gib=round(len(slots) * BYTES / GIB, 2),
                 first500_seen_ever=int(seen[actual[:N]].sum()),
                 first500_seen_in_previous=int(np.isin(actual[:N], prev).sum()),
                 last500_seen_in_same=int(np.isin(actual[-N:], actual[:-N]).sum()),
                 adjacent_overlap=int(np.isin(slots, prev).sum()))
        segments.append(x)
        all_slots.append(slots)
        seen[slots] = True
    total = sum(len(z) for z in all_slots)
    overlap = sum(s["adjacent_overlap"] for s in segments)
    return dict(draws=len(schedule), changed_positions=int((before != schedule).sum()),
                same_multiset_each_half=True, task_category_episode_match=True,
                feature_bytes=BYTES, unique_features=int(seen.sum()), fills=total,
                adjacent_savable=overlap, adjacent_max_gib=round(max(
                    x["adjacent_overlap"] for x in segments) * BYTES / GIB, 2),
                segments=segments)


if __name__ == "__main__":
    print(json.dumps(replay(), separators=(",", ":")))
