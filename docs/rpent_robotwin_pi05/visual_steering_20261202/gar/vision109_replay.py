"""CPU physical replay for RGB grasp poses. Launch in the existing RoboTwin environment.

Example: python vision109_replay.py /path/to/cabinet-priority --version 3 --part 0 --parts 10
Run each partition once. Merge the emitted JSON lines and sort by seed.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from grasp108 import reach
from vision108 import ObjectRGB
from vision109 import grasp_pose

# Shared with the grasp108 comparison. Seed 0, expert action 60, left arm only.
HINT = [-.18779100477695465, 1.808539867401123, .9166092276573181,
        -.6788813471794128, .0003215879260096699, -.22977672517299652]


def measure(api, seed, tip):
    with contextlib.redirect_stdout(io.StringIO()):
        ep = api["restore"](seed)
        task = ep.task
        z0 = api["points"](task)[0, 2]
        state = np.asarray(ep.env._robot_state(ep.sub)["qpos_target14"], float)
        touched = api["touched"](task, [task.object, task.cabinet])
        both = 0
        for command in reach(task.robot, state, tip, HINT):
            task.take_action(command, action_type="qpos")
            both += int(touched()[0, 0] == 3)
        height = float(api["points"](task)[0, 2] - z0)
        stable = bool(touched()[0, 0] == 3)
    return dict(seed=seed, ok=stable and height > .08, double=both,
                held=stable, mm=round(height * 1000, 2))


def image(path):
    with np.load(path / "input-0000.npz") as sample:
        return sample["head"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--version", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--calibration", action="store_true", help="Replay the 32 reference scenes instead")
    args = parser.parse_args()
    source = args.stage.parents[1] / "ops/cabinet_cpu_replay.py"
    api = dict(__name__="__main__", __file__=str(source))
    exec(compile(source.read_text().split('if __name__=="__main__":')[0], str(source), "exec"), api)
    api["enable"]()
    root = api["EVALUATION"] / "cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A"
    folders = sorted(root.glob("seed-*"), key=lambda path: int(path.name[5:]))
    finder = ObjectRGB.fit([image(path) for path in folders[:32]])
    targets = folders[:32] if args.calibration else folders[32:]
    for path in targets[args.part::args.parts]:
        seed = int(path.name[5:])
        camera = json.loads((path / "initial.json").read_bytes())["camera"]
        try:
            tip = grasp_pose(image(path), camera, finder, args.version)
            result = measure(api, seed, tip)
        except ValueError as exc:
            result = dict(seed=seed, error=str(exc))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
