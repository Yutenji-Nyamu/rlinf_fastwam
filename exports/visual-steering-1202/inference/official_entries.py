"""Locate a real pre-grasp intervention after an unreachable held-stamp placement."""
import json
from pathlib import Path

import numpy as np


def stamp_pregrasp_entry(policy: Path, previous: dict):
    steps = policy / "native_steps/policy"
    rows = [json.loads(line) for line in (steps / "steps.jsonl").read_text().splitlines()]
    actions = np.load(policy / "executed-policy-actions.npy", allow_pickle=False)

    def observation(index):
        with np.load(steps / rows[index]["arrays"], allow_pickle=False) as sample:
            scene = json.loads(sample["scene_points_json"].tobytes())
            return scene["seal"]["pose_wxyz"], sample["qpos_target14"].copy()

    initial, _ = observation(0)
    arm = "right" if initial[0] > 0 else "left"
    gripper = 13 if arm == "right" else 6
    old_prefix = previous["prefix_steps"]
    closing = np.flatnonzero((actions[:-1, gripper] >= 0.5) & (actions[1:, gripper] < 0.5)) + 1
    events = []
    supported = []
    for frame in sorted({0, old_prefix, *map(int, closing)}):
        if frame >= len(rows):
            continue
        pose, state = observation(frame)
        events.append(dict(frame=frame, seal_xyz=pose[:3], q_wxyz=pose[3:], gripper_target_before=float(state[gripper])))
        if frame in closing and 1 < frame < old_prefix and abs(pose[2] - initial[2]) < 0.01:
            supported.append(frame)
    if not supported:
        return None
    prefix = supported[-1] - 1
    pose, _ = observation(prefix)
    return dict(source="actual_policy_failure", source_run=str(policy), prefix_steps=prefix,
                previous_prefix=old_prefix, native_arm=arm, original_failure=previous.get("failure_mode"),
                pregrasp_seal_pose=pose, recorded_gripper_events=events, restart_official_grasp=True,
                method="Last real closing transition before the rejected intervention while the seal was within 1 cm of its initial support height.")
