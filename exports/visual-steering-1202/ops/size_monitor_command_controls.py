"""Change only a command on a fixed real grasp/place. These are monitor controls."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_stage_monitor import SizeStageMonitor


def project(p, K, E):
    q = K @ (E @ np.r_[p, 1.0])
    return (q[:2] / q[2]).tolist()


def main(directory, output):
    p = directory / "100008"
    rows = [json.loads(l) for l in (p / "poses.jsonl").read_text().splitlines()]
    cam = np.load(p / "camera.npz")
    endpoint = next(r for r in rows if r["step"] == 175)
    actual = project(endpoint["blocks"]["small"], cam["K"], cam["E"])
    # This recorded policy brought the small block to the centre-right. The
    # comparison holds observations and actions fixed and changes the instruction.
    controls = {}
    for label, expected, dest in (("matched", "small", actual),
                                  ("wrong_grasp", "large", actual),
                                  ("wrong_placement", "small", [actual[0]-90, actual[1]])):
        command = dict(id=label, object=expected, arm="left", target_uv=dest, image_width=320)
        monitor = SizeStageMonitor()
        events = []
        for row in rows:
            if row["step"] > 175:
                break
            blocks = {n: {"world_xyz": xyz, "uv": project(xyz, cam["K"], cam["E"])}
                      for n, xyz in row["blocks"].items()}
            result = monitor.observe(row["step"], blocks, row["grippers"], row["tcp"], command)
            if result["trigger"]:
                events.append([row["step"], result["reason"]])
        controls[label] = events
    assert controls["matched"] == []
    assert any(e[1] == "commanded_grasp_mismatch" for e in controls["wrong_grasp"])
    assert any(e[1] == "off_commanded_target" for e in controls["wrong_placement"])
    result = dict(seed=100008, source="recorded actions replayed in simulator",
                  control="alternative command labels, same physical actions", controls=controls)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
