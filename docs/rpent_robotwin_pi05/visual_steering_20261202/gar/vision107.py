"""GAR drawer cue from a head RGB image. The evaluator alone reads per-frame truth.

Run with the placement75-early-36000 formal/A directory. Only numpy required.
The fixed clean camera looks at a wooden cabinet on a one-axis slide.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def bar_pixel(head):
    """A light horizontal rail bordered above and below by warmer wood."""
    if head.shape != (240, 320, 3):
        raise ValueError("Expected native 320 x 240 head RGB")
    patch = head[46:173, 63:254]
    warm = patch[:, :, 0].astype(np.float32) - patch[:, :, 2]
    line = np.maximum(0., np.minimum(warm[:-8], warm[8:]) - warm[4:-4] - 15.)
    line[:12] = line[114:] = 0
    score = line.sum(1)
    row = int(np.argmax(score))
    if score[row] < 1500:
        raise ValueError("No visible lower drawer rail")
    band = line[row - 2:row + 3]
    v = np.dot(np.arange(5) + row - 2, band.sum(1)) / band.sum()
    u = np.dot(np.arange(band.shape[1]), band.sum(0)) / band.sum()
    return np.array([63.5 + u, 50.5 + v])


def on_plane(pixel, camera, z):
    intr = np.asarray(camera["intrinsic_K"])
    ext = np.asarray(camera["extrinsic_cv"])[:3]
    rot = ext[:, :3]
    ray = np.linalg.solve(rot, np.linalg.solve(intr, np.r_[pixel, 1.]))
    eye = np.linalg.solve(rot, -ext[:, 3])
    return eye + ray * ((z - eye[2]) / ray[2])


def calibrate(camera, closed, opened, target0, target1, handle_offset):
    """Two measured poses from one calibration run. Fit effective rail height."""
    def travel_at(z):
        return (on_plane(closed, camera, z) - on_plane(opened, camera, z))[1]
    z = (target0[1] - target1[1] - travel_at(0.)) / (travel_at(1.) - travel_at(0.))
    return dict(rail_z=float(z), offset=(target0 - on_plane(closed, camera, z)).tolist(),
                handle_from_target=list(handle_offset))


class DrawerRGB:
    """Read first image before moving the right arm. No labels at inference."""
    def __init__(self, first_rgb, camera, calibration):
        self.camera = camera
        self.cal = calibration
        self.initial = self._estimate(first_rgb)

    def _estimate(self, head):
        return on_plane(bar_pixel(head), self.camera, self.cal["rail_z"]) + self.cal["offset"]

    def observe(self, head):
        target = self._estimate(head)
        # Once fingers cover the middle of the rail, it still moves only in y.
        target[0] = self.initial[0]
        travel = float(self.initial[1] - target[1])
        return dict(target=target, handle=target + self.cal["handle_from_target"],
                    travel=travel, open=travel >= .125)


def object_xy(first_rgb, background, camera):
    """RGB-only comparison for an object on a known table at reset."""
    patch = first_rgb[112:, :115]
    y, x = np.where(np.max(np.abs(patch.astype(float) - background), axis=-1) > 30.)
    if not len(x):
        return None
    return on_plane([x.mean() + .5, y.mean() + 112.5], camera, .741)[:2]


def score(episodes):
    # The first episode supplies calibration only. A median of the first 32
    # reset images supplies a background estimate for the object baseline.
    ordered = sorted(episodes)
    first = ordered[0]
    camera0, relative0, frames = episodes[first]
    samples = {t: (bar_pixel(rgb), xyz[1]) for t, rgb, xyz, _ in frames() if t in (0, 200)}
    cal = calibrate(camera0, samples[0][0], samples[200][0], samples[0][1],
                    samples[200][1], relative0)
    background = np.median([next(episodes[i][2]())[1][112:, :115] for i in ordered[:32]], axis=0)
    summary, mismatches, objects = [], [], []
    # Change only the drawer term in existing gates. Object position stays oracle.
    decisions = {k: dict(true=0, different=0) for k in ("carrying", "inside", "near_center", "near_handle")}
    for seed in ordered:
        camera, relative, frames = episodes[seed]
        for t, rgb, xyz, right in frames():
            if t == 0:
                tracker = DrawerRGB(rgb, camera, cal)
                start = xyz[1]
                obj_z0 = xyz[0, 2]
                if seed not in ordered[:32]:
                    xy = object_xy(rgb, background, camera)
                    objects.append(None if xy is None else float(1000 * np.linalg.norm(xy - xyz[0, :2])))
            pred = tracker.observe(rgb)
            true = start[1] - xyz[1, 1]
            def checks(target, handle, travel):
                delta = xyz[0] - target
                lateral = np.max(np.abs(delta[:2]))
                return dict(carrying=travel >= .125 and xyz[0, 2] - obj_z0 > .08,
                            inside=lateral < .05 and delta[2] > -.025, near_center=lateral <= .025,
                            near_handle=np.linalg.norm(right - handle) < .075)
            ref = checks(xyz[1], xyz[1] + relative, true)
            seen = checks(pred["target"], pred["handle"], pred["travel"])
            for key in decisions:
                decisions[key]["true"] += int(ref[key])
                decisions[key]["different"] += int(ref[key] != seen[key])
            diff = np.linalg.norm(pred["target"] - xyz[1])
            gap = np.linalg.norm(pred["handle"] - (xyz[1] + relative))
            mismatch = bool(pred["open"] != (true >= .125))
            summary.append([seed == first, 1000 * diff, abs(pred["travel"] - true) * 1000,
                            mismatch, 1000 * gap, true >= .125])
            if mismatch:
                mismatches.append(dict(seed=seed, step=t, estimate_mm=round(pred["travel"]*1000, 4),
                                       actual_mm=round(true*1000, 4)))

    def stats(rows):
        return dict(frames=len(rows), target_error_mm_p50_p95_max=np.percentile(
                        rows[:, 1], [50, 95, 100]).round(4).tolist(),
                    max_handle_mm=round(float(rows[:, 4].max()), 4),
                    max_travel_mm=round(float(rows[:, 2].max()), 4),
                    open_truth_count=int(rows[:, 5].sum()), open_matching=int((rows[:, 3] == 0).sum()))

    valid = np.array([v for v in objects if v is not None])
    rows = np.array(summary)
    return dict(run="placement75-early-36000", episodes=len(ordered), calibration_seed=first,
                calibration=cal, all_frames=stats(rows), excluding_calibration_episode=stats(rows[rows[:, 0] == 0]),
                disagreements=mismatches, drawer_only_gate_audit=decisions, object_reset_excluding_background_32=dict(
                    count=len(objects), detected=len(valid), within_10mm=int((valid <= 10).sum()),
                    within_20mm=int((valid <= 20).sum()),
                    error_mm_p50_p90_max=np.percentile(valid, [50, 90, 100]).round(4).tolist()))


def episode(path):
    init = json.loads((path / "initial.json").read_bytes())

    def frames():
        with np.load(path / "scorer.npz") as data:
            labels = data["step_xyz_tcp_grip_qpos"]
        for f in sorted(path.glob("input-*.npz")):
            t = int(f.stem[6:])
            if t and labels[t-1, 0] != t:
                raise ValueError(f"Unexpected step in {path.name}")
            xyz = np.array(init["xyz"]) if not t else labels[t-1, 1:7].reshape(2, 3)
            with np.load(f) as data:
                yield t, data["head"], xyz, np.array(init["tcp"]["right"]) if not t else labels[t-1, 10:13]

    return init["camera"], np.asarray(init["handle_relative"]), frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    print(json.dumps(score({int(p.name[5:]): episode(p) for p in root.glob("seed-*")}), indent=2))
