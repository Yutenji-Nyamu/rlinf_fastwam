"""CPU visual predicates for the clean block-task replay experiment.

The replay calls prime_target on an unmarked instruction image. The monitor
uses the same head_rgb and memory keys as RPent's monitor(ctx) contract.
"""
import cv2
import numpy as np


def _colors(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    foreground = (chroma > 24) & (rgb.max(axis=2) > 48)
    # The camera's background strip is above the tabletop.
    foreground[:round(rgb.shape[0] * 0.13)] = False
    return rgb / np.maximum(rgb.sum(axis=2, keepdims=True), 1), foreground


def _regions(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels, [(i, stats[i, cv2.CC_STAT_AREA], centers[i]) for i in range(1, count)]


def prime_target(head_rgb, uv, memory):
    """Bind the first single-source command to the visible selected block."""
    colors, mask = _colors(head_rgb)
    labels, regions = _regions(mask)
    height, width = mask.shape
    u, v = np.rint(uv).astype(int)
    if not (0 <= u < width and 0 <= v < height):
        return False
    clicked = labels[v, u]
    blocks = []
    for label, area, center in regions:
        if 0.00055 * mask.size < area < 0.06 * mask.size:
            color = np.median(colors[labels == label], axis=0)
            blocks.append((label, center, area, color))
    selected = next((b for b in blocks if b[0] == clicked), None)
    if selected is None or len(blocks) != 3:
        return False
    ordered = [selected] + [b for b in blocks if b[0] != clicked]
    if any(np.linalg.norm(a[3] - b[3]) < 0.075 for i, a in enumerate(ordered) for b in ordered[i + 1:]):
        return False
    memory["objects"] = ordered
    return True


def _movement(colors, mask, block):
    _, origin, area, color = block
    matching = mask & (np.linalg.norm(colors - color, axis=2) < 0.048)
    _, regions = _regions(matching)
    matches = [center for _, pixels, center in regions if 0.38 * area <= pixels <= 1.90 * area]
    if len(matches) != 1:
        return None
    return float(np.linalg.norm(matches[0] - origin) / np.sqrt(area))


def monitor(ctx):
    colors, mask = _colors(ctx["head_rgb"])
    memory = ctx["memory"]
    prev = memory.get("mask")
    memory["mask"] = mask
    stable = False
    if prev is not None and min(mask.sum(), prev.sum()) > 0.002 * mask.size:
        union = np.count_nonzero(mask | prev)
        stable = np.count_nonzero(mask ^ prev) / union < 0.13
    streak = memory.get("stable", 0) + 1 if stable else 0
    memory["stable"] = streak

    wrong = False
    motion = None
    if memory.get("objects") and not memory.get("first_settled"):
        motion = [_movement(colors, mask, obj) for obj in memory["objects"]]
        if motion[0] is not None:
            if motion[0] > 0.65:
                memory["first_settled"] = True
            elif motion[0] < 0.30 and any(d is not None and d > 0.90 for d in motion[1:]):
                wrong = True
                memory["first_settled"] = True
    reason = "other_block_moved_first" if wrong else "scene_stalled" if streak >= 3 else ""
    return dict(trigger=bool(reason), reason=reason, stable_intervals=streak,
                other_block_moved_first=wrong, motion_in_block_widths=motion)
