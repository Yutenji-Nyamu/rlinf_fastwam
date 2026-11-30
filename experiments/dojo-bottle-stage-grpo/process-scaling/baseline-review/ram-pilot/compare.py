"""Compare fixed-action fresh-process recordings with the retained-process recordings."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(root):
    result = {}
    for path in root.rglob("reuse-timing.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["layout"]
            if key in result:
                raise ValueError(f"Repeated layout {key} in {root}")
            result[key] = row, path.parent / f"layout-{key}.npz"
    return result


def compare(fresh, reused):
    a, b = load(fresh), load(reused)
    if len(a) != 4 or a.keys() != b.keys():
        raise ValueError("Expected the same four layouts in both arms")
    rows = []
    for key in sorted(a):
        base, x = a[key]
        test, y = b[key]
        if base["source_layouts"] != test["source_layouts"]:
            raise ValueError(f"Different native scenes for layout {key}")
        with np.load(x, allow_pickle=False) as x, np.load(y, allow_pickle=False) as y:
            images = {name: round(float(np.abs(x[name].astype(np.int16)-y[name]).mean()), 4)
                      for name in ("head", "wrists", "head_after", "wrists_after")}
            for name in ("wrists","wrists_after"):
                delta = np.abs(x[name].astype(np.int16)-y[name])
                for i in range(delta.shape[1]):
                    images[f"{name}_{i}"] = round(float(delta[:,i].mean()),4)
            states = {name: float(np.max(np.abs(x[name]-y[name]))) for name in ("state", "state_after")}
            outcomes = {name: bool(np.array_equal(x[name], y[name]))
                        for name in ("counts", "terminations", "truncations", "success", "rewards")}
        rows.append(dict(layout=key, mean_abs_pixel_delta=images, max_abs_state_delta=states,
                         matching_outcomes=outcomes))
    def setup(data):
        return round(sum(row["native_startup_s"]+row["close_s"]+row["reset_s"]
                         for row, _ in data.values()), 3)
    return dict(native_startup_plus_close_and_reset_s={"fresh": setup(a), "reuse": setup(b)}, layouts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("reuse", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.fresh, args.reuse), indent=2))
