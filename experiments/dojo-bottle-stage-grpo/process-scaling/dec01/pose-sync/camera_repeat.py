"""Compare camera variation across two baseline replays and the matched alternatives."""
import json
from pathlib import Path

import numpy as np


def compare(first, second):
    values = []
    with np.load(first) as left, np.load(second) as right:
        for name in sorted(left.files):
            if not name.endswith("images"):
                continue
            a, b = left[name], right[name]
            if a.shape != b.shape:
                raise ValueError(name)
            delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
            if name.endswith("wrist_images"):
                values.extend(float(delta[:, wrist].mean()) for wrist in range(delta.shape[1]))
            else:
                values.append(float(delta.mean()))
    if len(values) != 12:
        raise ValueError(f"Expected four queries and three views, got {len(values)}")
    return dict(views=len(values), median=float(np.median(values)), minimum=min(values), maximum=max(values))


if __name__ == "__main__":
    root = Path.home() / "deployment-20261201/dojo-pose-sync56"
    values = {}
    for g1, arm1, g2, arm2 in ((5,"base",6,"base"),(5,"end",6,"end"),(5,"base",5,"end"),(6,"base",6,"end")):
        left = root/f"gpu{g1}"/f"g{g1}-{arm1}"/"worker/physx-trace.npz"
        right = root/f"gpu{g2}"/f"g{g2}-{arm2}"/"worker/physx-trace.npz"
        values[f"g{g1}_{arm1}-g{g2}_{arm2}"] = compare(left,right)
    print(json.dumps(values))
