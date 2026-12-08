# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native-loop records for one old-RPent continuation demonstration."""

import json
from pathlib import Path

import numpy as np
from .scene_points import capture_scene_points


def capture_before(env, sub_env, camera_meta, *, observation=None) -> dict:
    """Copy the three current RGB views, robot state and head calibration."""
    if observation is None:
        observation = sub_env.task.get_obs()["observation"]
    state = env._robot_state(sub_env)
    arrays = {
        name: np.asarray(observation[camera]["rgb"]).copy()
        for name, camera in (
            ("head", "head_camera"), ("left_wrist", "left_camera"),
            ("right_wrist", "right_camera"),
        )
    }
    arrays.update({name: np.asarray(value).copy() for name, value in state.items()})
    arrays["head_intrinsic_cv"] = np.asarray(camera_meta["intrinsic_K"]).copy()
    arrays["head_extrinsic_cv"] = np.asarray(camera_meta["extrinsic_cv"]).copy()
    arrays["scene_points_json"] = capture_scene_points(sub_env.task)
    return arrays


def record_step(directory, labels, index, before, action, after, status) -> None:
    """Persist the submitted action and post-execution state only after it executes."""
    phase = labels["phase"]
    if phase not in {"policy", "prefix_replay", "perturbation", "teacher"}:
        raise ValueError("capture phase must be policy, prefix_replay, perturbation or teacher")
    directory = Path(directory) / phase
    directory.mkdir(parents=True, exist_ok=True)
    name = f"step-{index:06d}.npz"
    arrays = {**before, "action14": np.asarray(action).copy()}
    arrays.update({f"after_{key}": np.asarray(value).copy() for key, value in after.items()})
    np.savez(directory / name, **arrays)
    record = {**labels, "before_action_count": index, "arrays": name,
              "action_type": "qpos", "episode_status": status}
    with (directory / "steps.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
