"""Fixed RGB-only left object finder for clean put_object_cabinet reset frames."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .vision107 import object_xy, on_plane
else:
    from vision107 import object_xy, on_plane


def crop(head):
    if head.shape != (240, 320, 3):
        raise ValueError("Expected native 320 x 240 head RGB")
    return head[112:, :115]


class ObjectRGB:
    """Calibrate once on empty-hand reset views. No per-episode labels at inference."""
    def __init__(self, background):
        self.background = background
        # The static left gripper masks a varying number of columns in each row.
        cols = np.arange(background.shape[1])
        self.hand_edge = np.where(background[:, :, 0] < 120, cols + 1, 0).max(1)

    @classmethod
    def fit(cls, first_frames):
        return cls(np.quantile([crop(h) for h in first_frames], .75, axis=0))

    def estimate(self, head_rgb, camera, *, repair=True, light=True):
        contrast = np.abs(crop(head_rgb).astype(float) - self.background).max(2)
        fg = contrast > 25.
        low_contrast = fg.sum() < 600
        if light and low_contrast:
            fg = contrast > 13.
        cols = np.arange(fg.shape[1])
        fg &= cols >= self.hand_edge[:, None]
        if not fg.any():
            raise ValueError("No visible foreground in the left reset region")

        # Infer a small amount of missing support only along sustained cut edges.
        adjacent = (fg & (cols < self.hand_edge[:, None] + 2)).any(1)
        touched = np.convolve(adjacent.astype(int), np.ones(5), mode="same") >= 3
        clipped = touched.sum() >= 8
        y, x = np.where(fg)
        sx, sy, count = x.sum(), y.sum(), len(x)
        if repair and clipped:
            # Include the hand silhouette and up to 12 px past the left image edge.
            width = self.hand_edge[touched] + 12
            sx += .35 * np.sum(width * (self.hand_edge[touched] - 13) / 2)
            sy += .35 * np.dot(np.flatnonzero(touched), width)
            count += .35 * width.sum()
        pixel = [sx / count + .5, sy / count + 112.5]
        xy = on_plane(pixel, camera, .741)[:2]
        return xy, dict(low_contrast=bool(low_contrast), clipped=bool(clipped),
                        image_edge=bool(fg[:, 0].sum() >= 8 or fg[-1].sum() >= 8))

    def locate(self, head_rgb, camera):
        """Return world XY in metres as a coarse approach cue."""
        return self.estimate(head_rgb, camera)[0]


def metrics(mm):
    err = np.asarray(mm)
    if not len(err):
        return dict(n=0)
    return dict(n=len(err), within_5mm=int(sum(err <= 5)), within_10mm=int(sum(err <= 10)),
                within_20mm=int(sum(err <= 20)),
                mm_p50_p90_max=np.percentile(err, [50, 90, 100]).round(4).tolist())


def evaluate(samples):
    calibration = [h for _, h, _, _ in samples[:32]]
    old_background = np.median([crop(h) for h in calibration], axis=0)
    finder = ObjectRGB.fit(calibration)
    stages = {k: [] for k in ("old", "bright_background", "plus_light_objects", "plus_occlusion")}
    groups = {k: [] for k in ("low_contrast", "clipped", "image_edge", "clear")}
    tail = []
    for seed, rgb, camera, xy in samples[32:]:
        predicted, flags = finder.estimate(rgb, camera)
        choices = [object_xy(rgb, old_background, camera),
                   finder.estimate(rgb, camera, repair=False, light=False)[0],
                   finder.estimate(rgb, camera, repair=False)[0], predicted]
        for group, val in zip(stages.values(), choices):
            group.append(1000 * np.linalg.norm(val - xy))
        error = stages["plus_occlusion"][-1]
        for name, present in flags.items():
            if present:
                groups[name].append(error)
        if not any(flags.values()):
            groups["clear"].append(error)
        if error > 20:
            tail.append(dict(seed=seed, mm=round(float(error), 3), **flags))

    return dict(run="placement75-early-36000", calibration="first 32 seeds in numeric order",
                stages={k: metrics(v) for k, v in stages.items()},
                overlapping_subgroups={k: metrics(v) for k, v in groups.items()},
                over_20mm=tail)


def closure_audit(root, samples):
    """How far is the logged TCP from object center when the left jaw first closes?"""
    finder = ObjectRGB.fit([h for _, h, _, _ in samples[:32]])
    old = np.median([crop(h) for _, h, _, _ in samples[:32]], axis=0)
    folders = {int(p.name[5:]): p for p in root.glob("seed-*")}
    rows = {key: [] for key in ("old_reset_visual", "new_reset_visual", "true_reset", "true_at_closure")}
    for seed, rgb, camera, xy in samples[32:]:
        folder = folders[seed]
        z0 = json.loads((folder / "initial.json").read_bytes())["xyz"][0][2]
        with np.load(folder / "scorer.npz") as data:
            log = data["step_xyz_tcp_grip_qpos"]
        close = np.flatnonzero(log[:, 13] < .5)
        if not close.size:
            continue
        span = log[close[0]:]
        reopen = np.flatnonzero(span[:, 13] > .5)
        if reopen.size:
            span = span[:reopen[0]]
        # Include only a first closure followed by a nearby lift before the next release.
        lifted = (span[:, 3] > z0 + .08) & (np.linalg.norm(span[:, 1:4] - span[:, 7:10], axis=1) < .10)
        if not lifted.any():
            continue
        tcp = span[0, 7:9]
        points = [object_xy(rgb, old, camera), finder.locate(rgb, camera), xy, span[0, 1:3]]
        for group, val in zip(rows.values(), points):
            group.append(1000 * np.linalg.norm(val - tcp))
    return {k: metrics(v) for k, v in rows.items()}


def inputs(root):
    for folder in sorted(root.glob("seed-*"), key=lambda f: int(f.name[5:])):
        init = json.loads((folder / "initial.json").read_bytes())
        with np.load(folder / "input-0000.npz") as data:
            yield int(folder.name[5:]), data["head"], init["camera"], np.array(init["xyz"][0][:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory formal/A of the 192-episode evaluation")
    root = parser.parse_args().root
    samples = list(inputs(root))
    result = evaluate(samples)
    result["horizontal_offset_to_tcp_at_closure"] = closure_audit(root, samples)
    print(json.dumps(result, indent=2))
