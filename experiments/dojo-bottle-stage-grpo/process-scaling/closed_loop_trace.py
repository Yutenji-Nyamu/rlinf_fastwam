"""Compare saved observations from live policies before and after their paths diverge."""
import json
from pathlib import Path

import numpy as np


def compare(first, second):
    files = [path / "query-inputs-and-actions.npz" for path in (first, second)]
    if not all(path.is_file() for path in files):
        return None
    meta = [json.loads((path / "result.json").read_text()) for path in (first, second)]
    assert meta[0]["digests"] == meta[1]["digests"] and meta[0]["prompts"] == meta[1]["prompts"]
    common_lengths = np.min([[row["actions"] for row in group["rows"]] for group in meta], axis=0)
    joints = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    trace = []
    with np.load(files[0]) as a, np.load(files[1]) as b:
        for step in (0, 50, 150, 300, 500):
            key = str(step) + "-"
            live = common_lengths > step
            if key + "actions" not in a or key + "actions" not in b or not live.any():
                continue
            assert np.array_equal(a[key+"noise"], b[key+"noise"])
            arm_delta = np.degrees((a[key+"actions"]-b[key+"actions"])[live][:, :, joints])
            observation_delta = np.abs((a[key+"states"]-b[key+"states"])[live])
            rgb = []
            for field in ("main_images", "wrist_images"):
                one = a[key+field][live, ..., ::8, ::8, :].astype(np.int16)
                two = b[key+field][live, ..., ::8, ::8, :].astype(np.int16)
                diff = np.abs(one-two)
                if field == "main_images":
                    diff = diff[:, None]
                rgb.extend(diff.mean(axis=(0, 2, 3, 4)).tolist())
            trace.append(dict(step=step, lanes=int(live.sum()), cameras_mae_every_eighth_pixel=rgb,
                              median_arm_rms_deg=float(np.median(np.sqrt(np.mean(arm_delta**2, axis=(1,2))))),
                              median_robot_state_mae=float(np.median(observation_delta.reshape(live.sum(), -1).mean(axis=1)))))
    return {"layouts": meta[0]["layouts"], "queries": trace}


def available(root):
    pairs = {"render_first": ("eval-first-g5","eval-first-g6"),
             "render_cross": ("eval-cross-g6","eval-cross-g5"),
             "fabric_first": ("eval-first-g6","eval-fabric-g6"),
             "fabric_cross": ("eval-cross-g5","eval-fabric-g5")}
    traces = {}
    for tag, pair in pairs.items():
        cases = [root / key / "worker" for key in pair]
        if not all((case / "result.json").exists() and (case / "query-inputs-and-actions.npz").exists() for case in cases):
            continue
        cache = root / ("live-trace-"+tag+".json")
        if not cache.exists():
            result = compare(*cases)
            cache.write_text(json.dumps(result))
        traces[tag] = json.loads(cache.read_text())
    return traces
