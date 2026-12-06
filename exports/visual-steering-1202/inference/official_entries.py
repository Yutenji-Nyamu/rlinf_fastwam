"""Locate a real pre-grasp intervention after an unreachable held-stamp placement."""
import json
from pathlib import Path

import numpy as np


def held_stamp_placement_rejected(attempt: Path, receipt: dict) -> bool:
    """Recognize an actual zero-motion failure of the official held-stamp placement."""
    if receipt.get("successful_teacher_candidate") is not False or receipt.get("has_corrective_action") is not False:
        return False
    metadata = attempt / "teacher_program.executed.json"
    outcome = attempt / "teacher-program-result.json"
    if not metadata.is_file() or not outcome.is_file():
        return False
    issued = json.loads(metadata.read_bytes())
    stage = issued.get("official_stage") or {}
    result = json.loads(outcome.read_bytes()).get("return")
    return (issued.get("model_configuration", {}).get("model") == "official-task-code"
            and stage.get("action") == "place_actor" and stage.get("actor") == "seal"
            and isinstance(result, dict) and result.get("reason") == "plan_failed")


def stamp_pregrasp_entry(policy: Path, previous: dict):
    steps = policy / "native_steps/policy"
    rows = [json.loads(line) for line in (steps / "steps.jsonl").read_text().splitlines()]
    actions = np.load(policy / "executed-policy-actions.npy", allow_pickle=False)

    def observation(index):
        with np.load(steps / rows[index]["arrays"], allow_pickle=False) as sample:
            if "scene_points_json" not in sample:
                return None, None
            scene = json.loads(sample["scene_points_json"].tobytes())
            return scene.get("seal", {}).get("pose_wxyz"), sample["qpos_target14"].copy()

    initial, _ = observation(0)
    if initial is None:
        return None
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
        if pose is None:
            continue
        events.append(dict(frame=frame, seal_xyz=pose[:3], q_wxyz=pose[3:], gripper_target_before=float(state[gripper])))
        if frame in closing and 1 < frame < old_prefix and abs(pose[2] - initial[2]) < 0.01:
            supported.append(frame)
    if not supported:
        return None
    prefix = supported[-1] - 1
    pose, _ = observation(prefix)
    if pose is None:
        return None
    return dict(source="actual_policy_failure", source_run=str(policy), prefix_steps=prefix,
                previous_prefix=old_prefix, native_arm=arm, original_failure=previous.get("failure_mode"),
                pregrasp_seal_pose=pose, recorded_gripper_events=events, restart_official_grasp=True,
                method="Last real closing transition before the rejected intervention while the seal was within 1 cm of its initial support height.")
