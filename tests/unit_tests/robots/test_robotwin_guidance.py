# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run inside the patched RPent environment; no simulator or GPU is needed."""

from types import SimpleNamespace

import numpy as np

from robots.robotwin.pi05 import Pi05VLAClient, policy_input
from robots.robotwin.primitives import RoboTwinPrimitives
from robots.robotwin.visual_guidance import RECEIPT_KEY, attach_guidance


def observation():
    return {
        "views": {
            name: {"rgb": np.full((48, 64, 3), i, dtype=np.uint8)}
            for i, name in enumerate(("head", "left_wrist", "right_wrist"))
        },
        "robot_state": {"qpos_target14": np.arange(14, dtype=np.float32)},
        "task_language": "native instruction",
    }


def test_adapter_keeps_legacy_payload_and_marks_only_head():
    native = observation()
    legacy = policy_input(native)
    assert set(legacy) == {
        "main_images", "wrist_images", "extra_view_images", "states", "task_descriptions"
    }
    guided = policy_input(attach_guidance(
        native,
        instruction="use the right arm to place A to the right of B",
        guidance={"arm": "right", "grasp": [12, 12], "release": [40, 28]},
    ))
    np.testing.assert_array_equal(legacy["wrist_images"], guided["wrist_images"])
    np.testing.assert_array_equal(legacy["states"], guided["states"])
    assert guided["task_descriptions"] == ["use the right arm to place A to the right of B"]
    np.testing.assert_array_equal(guided["main_images"][0, 28, 40], [0, 255, 255])
    assert guided[RECEIPT_KEY]["effective_instruction"] == guided["task_descriptions"][0]
    assert not native["views"]["head"]["rgb"].any()


def test_tool_transports_effective_instruction_and_markers_to_qpos_executor():
    captured = []
    status = {"eval_success": False, "take_action_cnt": 0, "step_lim": 100}
    env = SimpleNamespace(last_info={"episode_status": status}, execution_capabilities={})

    def predict_call(method, *args, **kwargs):
        # BaseVLAClient's public predict transport is replaced below; this
        # placeholder is never used for model execution.
        raise AssertionError(method)

    model = Pi05VLAClient(SimpleNamespace(call=predict_call))

    def predict(inputs, **kwargs):
        captured.append(inputs)
        return {"action": np.zeros((50, 14), dtype=np.float32)}

    model.predict = predict
    executed = []

    def step(actions, *, action_type, return_all_frames):
        executed.append((actions, action_type))
        status.update(eval_success=True, take_action_cnt=3)
        return {}, None, None, None, {"episode_status": status, "executed_actions": 3}

    env.chunk_step = step
    primitive = RoboTwinPrimitives(
        env=env, model=model, seed=100000, check_cancelled=lambda: None, policy_backend="pi05"
    )
    primitive._build_lingbot_observation = observation
    result = primitive.pi05_act(
        chunks=1,
        instruction="place A to the right of B",
        guidance={"schema": "gr00t2-points-v1", "event_points": [{"arm": "right", "kind": "release", "uv": [40, 28]}], "frame_id": 0},
    )
    assert len(captured) == 1
    assert captured[0]["task_descriptions"] == ["place A to the right of B"]
    np.testing.assert_array_equal(captured[0]["main_images"][0, 28, 40], [0, 255, 255])
    assert executed[0][0].shape == (50, 14) and executed[0][1] == "qpos"
    assert result.data["stop_reason"] == "native_success"
