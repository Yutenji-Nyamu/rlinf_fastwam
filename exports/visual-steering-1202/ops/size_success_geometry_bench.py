"""Measure the geometry portion of the installed sorting success condition on CPU."""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def original(a, b, c):
    eps = [0.13, 0.03]
    return (np.all(abs(a[:2] - b[:2]) < eps) and
            np.all(abs(b[:2] - c[:2]) < eps) and a[0] < b[0] and b[0] < c[0])


def scalar(a, b, c):
    # Subtract in the native pose dtype, then compare at the precision of eps.
    return (a[0] < b[0] < c[0] and
            abs(float(a[0] - b[0])) < 0.13 and abs(float(a[1] - b[1])) < 0.03 and
            abs(float(b[0] - c[0])) < 0.13 and abs(float(b[1] - c[1])) < 0.03)


def compare(rows):
    return sum(bool(original(*row)) != bool(scalar(*row)) for row in rows)


def boundary_rows(dtype):
    samples = []
    for axis, bound in enumerate((0.13, 0.03)):
        center = dtype(bound)
        for gap in (np.nextafter(center, dtype(0)), center, np.nextafter(center, dtype(1))):
            for pair in (0, 1):
                row = np.array([[0, 0, 0], [0.04, 0, 0], [0.08, 0, 0]], dtype=dtype)
                row[pair + 1, axis] = row[pair, axis] + gap
                if pair == 0:
                    row[2] = row[1] + np.array([0.04, 0, 0], dtype=dtype)
                samples.append(tuple(row))
    return samples


def run(root, output):
    files = sorted(root.glob("seed-*/scorer.npz"), key=lambda p: int(p.parent.name[5:]))[:12]
    if not files:
        raise ValueError(f"No completed runs in {root}")
    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            xyz = archive["step_xyz_tcp_grip_qpos"][:, 1:10].reshape(-1, 3, 3)
            rows.extend(tuple(poses) for poses in xyz.astype(np.float32))
    edge = boundary_rows(np.float32) + boundary_rows(np.float64)
    mismatch = compare(rows)
    boundary_mismatch = compare(edge)
    result = dict(episodes=len(files), action_poses=len(rows), boundary_poses=len(edge),
                  matches_at_geometry_true=sum(bool(original(*r)) for r in rows),
                  geometry_mismatches=mismatch, boundary_mismatches=boundary_mismatch)
    if mismatch or boundary_mismatch:
        raise ValueError(result)
    timings = {"original": [], "scalar": []}
    for repeat in range(6):
        for fn in ((original, scalar) if repeat % 2 == 0 else (scalar, original)):
            start = time.perf_counter()
            sum(bool(fn(*row)) for row in rows)
            timings[fn.__name__].append(time.perf_counter() - start)
    result["microseconds_per_geometry_check"] = {
        name: statistics.median(seconds) * 1e6 / len(rows) for name, seconds in timings.items()}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
