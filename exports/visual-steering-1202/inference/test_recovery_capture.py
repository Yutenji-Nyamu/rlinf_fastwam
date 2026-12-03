# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the old native-loop sample schema and copy semantics."""

import json
from types import SimpleNamespace

import numpy as np

from robots.robotwin.recovery_capture import capture_before, record_step


def test_native_sample_keeps_before_images_and_executed_action(tmp_path):
    images = {
        camera: {"rgb": np.full((3, 4, 3), value, dtype=np.uint8)}
        for value, camera in enumerate(("head_camera", "left_camera", "right_camera"), 1)
    }
    state = {"qpos_target14": np.arange(14, dtype=np.float64), "left_tcp_pose": np.arange(7)}
    env = SimpleNamespace(_robot_state=lambda sub: state)
    sub = SimpleNamespace(task=SimpleNamespace(get_obs=lambda: {"observation": images}))
    before = capture_before(env, sub, {"intrinsic_K": np.eye(3), "extrinsic_cv": np.eye(4)})
    for camera in images.values():
        camera["rgb"][:] = 0
    state["qpos_target14"][:] = -1
    action = np.arange(14, dtype=np.float64) / 10
    record_step(tmp_path, {"phase": "teacher", "instruction": "place A left of B"}, 50,
                before, action, state, {"eval_success": True, "take_action_cnt": 51})
    with np.load(tmp_path / "teacher/step-000050.npz", allow_pickle=False) as saved:
        for value, name in enumerate(("head", "left_wrist", "right_wrist"), 1):
            assert (saved[name] == value).all()
        np.testing.assert_array_equal(saved["qpos_target14"], np.arange(14))
        np.testing.assert_array_equal(saved["action14"], action)
        assert (saved["after_qpos_target14"] == -1).all()
        assert saved["head_extrinsic_cv"].shape == (4, 4)
    metadata = json.loads((tmp_path / "teacher/steps.jsonl").read_text())
    assert metadata["episode_status"]["eval_success"] is True
    assert metadata["phase"] == "teacher" and metadata["before_action_count"] == 50


def test_replay_does_not_overwrite_original_policy_steps(tmp_path):
    for phase, value in (("policy", 1), ("prefix_replay", 2)):
        record_step(tmp_path, {"phase": phase}, 0, {}, np.full(14, value), {}, {"eval_success": False})
    with np.load(tmp_path / "policy/step-000000.npz") as saved:
        assert (saved["action14"] == 1).all()
    with np.load(tmp_path / "prefix_replay/step-000000.npz") as saved:
        assert (saved["action14"] == 2).all()


def test_controlled_perturbation_is_recorded_as_its_own_phase(tmp_path):
    action = np.zeros(14)
    action[6] = 1.0
    labels = {
        "phase": "perturbation", "instruction": "place A left of B",
        "original_instruction": "place A left of B", "instruction_source": "original_task",
    }
    record_step(tmp_path, labels, 100, {}, action, {},
                {"eval_success": False, "take_action_cnt": 101})
    metadata = json.loads((tmp_path / "perturbation/steps.jsonl").read_text())
    assert metadata["phase"] == "perturbation"
    assert metadata["before_action_count"] == 100
    assert metadata["original_instruction"] == labels["original_instruction"]
    assert metadata["instruction_source"] == "original_task"
    with np.load(tmp_path / "perturbation/step-000100.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["action14"], action)
    assert not (tmp_path / "teacher").exists()
