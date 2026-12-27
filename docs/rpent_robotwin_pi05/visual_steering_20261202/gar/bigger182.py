"""Offline joint GAR 182 prefix-cache replay. Run from the existing five182 directory.

The segment's whole working set is mandatory. Carry additional existing rows
in increasing order of next use. Evict before filling, with no duplicate copy.
Capacity and peak describe feature storage only; no host/GPU allocations are
simulated for the model, simulator, cache copies or input pipeline.
"""
from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

GIB = 1 << 30
BYTES = 17_842_176 + 3_145_728 + 36
CAPS = (900, 1000, 1050, 1100, 1200, 1300, 1600, 1800)


def load_joint():
    import compact182

    a = Path.cwd()
    d = a.parents[1] / "handoff182/joint"
    cfg = json.loads((d / "draws32.json").read_bytes())
    draw = np.load(d / "draws32.npy", mmap_mode="r")
    assert hashlib.sha256(draw.tobytes()).hexdigest() == cfg["draw_sha256"]
    assert cfg["batch"] == 32 and len(cfg["edges"]) == 31
    assert cfg["edges"][-1] * 32 == len(draw) == 6_400_000
    info = json.loads((d / "dense158/manifest159.json").read_bytes())
    size = json.loads((d / "population.json").read_bytes())["expanded"]

    def saved_only(rows, folder):
        with np.load(folder / "drawer_hashes.npz") as f:
            return {k: f[k] for k in f.files if k != "stamp"}

    original = compact182.drawer_frames
    try:
        compact182.drawer_frames = saved_only
        with redirect_stdout(sys.stderr):
            alias = compact182.aliases(info, a / "prefix-hashes", size, 33_540)
    finally:
        compact182.drawer_frames = original
    parts = []
    for i, (lo, hi) in enumerate(zip(cfg["edges"], cfg["edges"][1:])):
        folder = d / "active" / f"32-{i}"
        meta = json.loads((folder / "map.json").read_bytes())
        assert (meta["part"], meta["lo"], meta["hi"]) == (i, lo, hi)
        assert hashlib.sha256((folder / "slots.npy").read_bytes()).hexdigest() == meta["sha"]
        order, slots, _ = compact182.mapping(draw[32*lo:32*hi], alias)
        assert np.array_equal(slots, np.load(folder / "slots.npy"))
        assert np.array_equal(order, np.load(folder / "order.npy"))
        # Representatives can differ across segments even for the same input.
        ids = alias[order]
        assert len(ids) == len(np.unique(ids)) == meta["slots"]
        parts.append(ids)
    assert sum(map(len, parts)) == cfg["cache_slots"]
    return parts, cfg["draw_sha256"]


def replay(parts, caps=CAPS, row_bytes=BYTES):
    count = len(parts)
    total = sum(map(len, parts))
    largest = max(map(len, parts))
    dates = np.full(max(int(x.max()) for x in parts) + 1, count, dtype=np.int32)
    later = [None] * count
    for i in reversed(range(count)):
        later[i] = dates[parts[i]]
        dates[parts[i]] = i
    distinct = int((dates < count).sum())
    adjacent = [int(np.count_nonzero(x == i + 1)) for i, x in enumerate(later[:-1])]

    def row(limit, hits, peak):
        return dict(cap_gib=limit, fills=total-hits, saved=hits,
                    saved_pct=round(100*hits/total, 3), peak_gib=round(peak*row_bytes/GIB, 3))

    results = []
    last = sum(adjacent)
    for limit in sorted(caps):
        capacity = limit*GIB // row_bytes
        if capacity < largest:
            raise ValueError(f"{limit} GiB cannot fit the largest segment")
        resident = np.empty(0, dtype=parts[0].dtype)
        dates.fill(count)
        hits = peak = 0
        for i, required in enumerate(parts):
            due = dates[resident]
            hits += int(np.count_nonzero(due == i))
            spare = resident[(due > i) & (due < count)]
            room = capacity - len(required)
            if len(spare) > room:
                spare = spare[np.argsort(dates[spare], kind="stable")[:room]]
            resident = np.concatenate((required, spare))
            dates[required] = later[i]
            peak = max(peak, len(resident))
        assert last <= hits <= total-distinct and peak <= capacity
        results.append(row(limit, hits, peak))
        last = hits
    return dict(segments=count, unique=distinct, row_bytes=row_bytes,
                cold=row(None, 0, largest), adjacent_only=row(None, sum(adjacent), largest),
                max_adjacent_transfer_gib=round(max(adjacent, default=0)*row_bytes/GIB, 3),
                nearest_next_use=results)


if __name__ == "__main__":
    parts, digest = load_joint()
    print(json.dumps(dict(draw_sha256=digest, **replay(parts)), separators=(",", ":")))
