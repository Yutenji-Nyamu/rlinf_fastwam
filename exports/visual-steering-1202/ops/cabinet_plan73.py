"""Probe plan geometry on the existing CPU robot replica. Never step or modify the live environment."""
from pathlib import Path
import json
import sys
import numpy as np


def project(robot, targets, held, tip, goal):
    # Predict displacement to the last closed command using only the issued plan.
    release = np.flatnonzero(targets[:, 6] > .15)
    if not len(release):
        return None
    k = max(0, int(release[0]) - 1)
    rig = robot.left_entity
    idx = [i for joint in robot.left_arm_joints
           for i, active in enumerate(rig.get_active_joints()) if active.name == joint.name]
    assert len(idx) == 6
    original = rig.get_qpos()
    pose = original.copy()
    pose[idx] = targets[k, :6]
    try:
        rig.set_qpos(pose)
        hand = np.asarray(robot.get_left_tcp_pose())[:3]
    finally:
        rig.set_qpos(original)
    return dict(open_command=k + 2, dx_cm=round(float(held[0] - goal[0] + hand[0] - tip[0]) * 100, 2),
                dy_cm=round(float(held[1] - goal[1] + hand[1] - tip[1]) * 100, 2))


def run(root):
    replay = Path(__file__).with_name("cabinet_cpu_replay.py")
    api = dict(__name__="__main__", __file__=str(replay))
    core = replay.read_text().split('if __name__=="__main__":')[0]
    exec(compile(core, str(replay), "exec"), api)
    api["enable"]()
    ep = api["restore"](563)
    results = {}
    for seed in (563, 1008, 1471, 1519, 1805):
        folder = api["EVALUATION"] / "cabinet-recenter-best-cabinet-train-origin192-v1/formal/A" / f"seed-{seed}"
        plans = list(map(json.loads, (folder / "chunks.jsonl").read_bytes().splitlines()))
        tick = next(c["start"] for c in plans if c["route"][0] == "recenter")
        with np.load(folder / "scorer.npz") as raw:
            row = raw["step_xyz_tcp_grip_qpos"][tick - 1]
        assert int(row[0]) == tick
        with np.load(root / f"candidate-{seed}.npz") as queries:
            results[seed] = {name: project(ep.task.robot, a, row[1:4], row[7:10], row[4:7])
                             for name, a in queries.items()}
    (root / "forecast.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
