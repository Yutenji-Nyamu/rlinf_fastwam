# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts through the real primitive; fake only policy/environment edges."""

import io
import inspect
from types import SimpleNamespace

import numpy as np
from PIL import Image

from robots.robotwin.agent_tools import GuidedStageTools, install_agent_tools
from robots.robotwin.primitives import RoboTwinPrimitives


GUIDANCE = {"arm": "left", "grasp": [100, 80], "release": [180, 120], "frame_id": "0"}
EVENT_GUIDANCE = {
    "schema": "gr00t2-points-v1",
    "event_points": [
        {"arm": "left", "kind": "source", "uv": [100, 80]},
        {"arm": "left", "kind": "target", "uv": [180, 120]},
        {"arm": "right", "kind": "source", "uv": [210, 80]},
        {"arm": "right", "kind": "target", "uv": [240, 120]},
    ],
}
INSTRUCTION = "Use the left arm to place A to the left of B."


def fixture(grippers, *, success_at=None, chunk_seconds=1.0):
    qpos = np.zeros(14)
    qpos[[6, 13]] = 1.0
    status = {"eval_success": False, "take_action_cnt": 0, "step_lim": 1000}
    state = {"qpos_target14": qpos, "left_gripper": 1.0, "right_gripper": 1.0}
    env = SimpleNamespace(
        last_info={"episode_status": status, "robot_state": state},
        execution_capabilities={}, terminated=False, truncated=False,
    )
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    env.render_camera = lambda camera: rgb
    observations = []
    now = [0.0]

    def infer(observation):
        observations.append(observation)
        actions = np.tile(qpos, (50, 1))
        actions[:, 6] = grippers[len(observations) - 1]
        return actions

    def chunk_step(actions, *, action_type, return_all_frames):
        assert action_type == "qpos"
        per_step = []
        for action in actions:
            status["take_action_cnt"] += 1
            state.update(qpos_target14=action.copy(), left_gripper=float(action[6]))
            per_step.append({"qpos_target14": action.copy()})
            if status["take_action_cnt"] == success_at:
                status["eval_success"] = env.terminated = True
                break
        now[0] += chunk_seconds
        env.last_info.update(per_step=per_step, executed_actions=len(per_step))
        return {}, None, env.terminated, False, env.last_info

    env.chunk_step = chunk_step
    backend_key = (
        "policy_backend" if "policy_backend" in inspect.signature(RoboTwinPrimitives).parameters
        else "vla_backend"
    )
    primitive = RoboTwinPrimitives(
        env=env, model=SimpleNamespace(infer=infer), seed=100000,
        check_cancelled=lambda: None, **{backend_key: "pi05"},
    )
    primitive._build_lingbot_observation = lambda: {
        "views": {name: {"rgb": rgb} for name in ("head", "left_wrist", "right_wrist")},
        "robot_state": state, "task_language": "native task",
    }
    tools = GuidedStageTools(primitive, clock=lambda: now[0])
    return tools, observations


def test_release_inside_chunk_returns_to_agent_and_keeps_original_points():
    # Final feedback is closed: the middle opening must not be missed.
    second = np.zeros(50)
    second[9:15] = 1.0
    tools, observations = fixture([np.zeros(50), second])
    result = tools.pi05_stage(instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=4).data
    assert result["trigger"] == "gripper_open_transition"
    assert result["executed_steps"] == 100 and len(observations) == 2
    assert result["events"] == [
        {"arm": "left", "executed_offset": 60, "event": "gripper_open_transition"}
    ]
    assert not result["task_success"]
    for obs in observations:
        assert obs["task_language"] == INSTRUCTION
        assert obs["_policy_guidance"] == {**GUIDANCE, "grasp": [100.0, 80.0], "release": [180.0, 120.0]}


def test_checker_completion_does_not_claim_native_task_success():
    tools, _ = fixture([np.zeros(50)])
    tools.completion_checker = lambda observation, instruction: True
    result = tools.pi05_stage(instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=2).data
    assert result["trigger"] == "completion_checker" and result["checker_step_done"]
    assert result["task_success"] is False


def test_timeout_does_not_run_another_chunk():
    tools, observations = fixture([np.zeros(50)], chunk_seconds=45.0)
    result = tools.pi05_stage(instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=3).data
    assert result["trigger"] == "timeout" and len(observations) == 1


def test_native_success_stops_partial_chunk():
    tools, observations = fixture([np.zeros(50)], success_at=3)
    result = tools.pi05_stage(instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=3).data
    assert result["trigger"] == "native_success" and result["task_success"]
    assert result["executed_steps"] == 3 and len(observations) == 1


def test_exhausted_native_budget_executes_nothing():
    tools, observations = fixture([])
    tools.primitives.env.last_info["episode_status"]["step_lim"] = 0
    result = tools.pi05_stage(instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=1).data
    assert result["trigger"] == "budget_exhausted" and result["executed_steps"] == 0
    assert not observations


def test_grounding_uses_original_head_image_and_pixel_coordinates():
    tools, _ = fixture([])
    def ground(image, query):
        with Image.open(io.BytesIO(image)) as rgb:
            assert rgb.size == (320, 240)
        assert query == "blue soap"
        return SimpleNamespace(found=True, point_xy=(174.0, 126.0), image_size=(320, 240))
    tools.grounder = SimpleNamespace(ground=ground)
    result = tools.ground_head(query="blue soap").data
    assert result["point_uv"] == [174.0, 126.0]
    assert result["image_size_wh"] == [320, 240]


def test_optional_grounder_controls_tool_exposure():
    tools, _ = fixture([])
    registered = []
    toolkit = SimpleNamespace(add_tool=lambda definition: registered.append(definition.name))
    install_agent_tools(toolkit, tools.primitives)
    expected = {"observe_stage", "register_monitor", "run_monitored_policy"}
    assert set(registered) == expected
    registered.clear()
    install_agent_tools(toolkit, tools.primitives, grounder=SimpleNamespace())
    assert set(registered) == expected | {"ground_head"}


def test_resident_monitor_continues_without_an_agent_turn_until_triggered():
    tools, observations = fixture([np.zeros(50)] * 3)
    def forbidden_checker(*args):
        raise AssertionError("resident monitor must not call a VLM checker")
    tools.completion_checker = forbidden_checker
    source = '''def monitor(ctx):
    ctx["memory"]["seen"] = ctx["memory"].get("seen", 0) + 1
    assert ctx["head_rgb"].shape == (240, 320, 3)
    if ctx["memory"]["seen"] == 3:
        return {"trigger": True, "reason": "test_observation_count"}
    return False
'''
    registration = tools.register_monitor(code=source, include_head_rgb=True).data
    result = tools.run_monitored_policy(instruction=INSTRUCTION, guidance=GUIDANCE).data
    assert result["trigger"] == "monitor" and result["monitor_triggered"]
    assert result["monitor_decision"]["reason"] == "test_observation_count"
    assert result["monitor_checks"] == 3 and result["executed_steps"] == 150
    assert result["monitor_source_sha256"] == registration["source_sha256"]
    assert tools._monitor_memory == {"seen": 3} and len(observations) == 3
    assert all(obs["task_language"] == INSTRUCTION for obs in observations)
    assert all(obs["_policy_guidance"]["grasp"] == [100.0, 80.0] for obs in observations)


def test_false_monitor_has_no_implicit_45_second_replanning():
    tools, observations = fixture([np.zeros(50)] * 2, chunk_seconds=60.0)
    tools.register_monitor(code="def monitor(ctx):\n    return False\n")
    result = tools.run_monitored_policy(
        instruction=INSTRUCTION, guidance=GUIDANCE, max_chunks=2
    ).data
    assert result["trigger"] == "run_budget" and not result["monitor_triggered"]
    assert result["elapsed_s"] == 120.0 and len(observations) == 2


def test_g2_example_monitor_detects_executed_release_inside_chunk():
    from pathlib import Path
    import robots.robotwin.agent_tools as module

    second = np.zeros(50)
    second[9:15] = 1.0
    tools, observations = fixture([np.zeros(50), second])
    source = Path(module.__file__).with_name("g2_monitor_example.py").read_text()
    tools.register_monitor(code=source, name="g2_events")
    result = tools.run_monitored_policy(instruction=INSTRUCTION, guidance=GUIDANCE).data
    assert result["monitor_decision"] == {
        "trigger": True, "reason": "gripper_open_transition",
        "arm": "left", "chunk_action_offset": 10,
    }
    assert result["executed_steps"] == 100 and len(observations) == 2
    assert result["task_success"] is False


def point_roles(observation):
    return [(point["arm"], point["kind"]) for point in observation["_policy_guidance"]["event_points"]]


def test_resident_policy_consumes_source_then_retires_released_arm_only():
    tools, observations = fixture([np.zeros(50), np.ones(50), np.ones(50)])
    tools.register_monitor(code='''def monitor(ctx):
    ctx["memory"]["active"] = ctx["active_guidance"]
    return False
''')
    result = tools.run_monitored_policy(
        instruction=INSTRUCTION, guidance=EVENT_GUIDANCE, max_chunks=3
    ).data
    assert point_roles(observations[0]) == [
        ("left", "source"), ("left", "target"), ("right", "source"), ("right", "target")
    ]
    assert point_roles(observations[1]) == [("left", "target"), ("right", "source"), ("right", "target")]
    assert point_roles(observations[2]) == [("right", "source"), ("right", "target")]
    assert result["guidance_updates"] == [
        {"arm": "left", "event": "source_consumed_on_close", "executed_offset": 1},
        {"arm": "left", "event": "arm_guidance_retired_on_open", "executed_offset": 51},
    ]
    assert tools._monitor_memory["active"] == result["active_guidance"]
    assert len(EVENT_GUIDANCE["event_points"]) == 4  # Caller input was not mutated.
    assert result["monitor_checks"] == 3 and not result["monitor_triggered"]
    assert all(obs["task_language"] == INSTRUCTION for obs in observations)


def test_source_lifetime_uses_mid_chunk_transitions_not_only_final_gripper_state():
    first = np.zeros(50)
    first[9:15] = 1.0  # Close, release, then close again in one H50.
    tools, observations = fixture([first, np.zeros(50)])
    tools.register_monitor(code="def monitor(ctx):\n    return False\n")
    result = tools.run_monitored_policy(
        instruction=INSTRUCTION, guidance=EVENT_GUIDANCE, max_chunks=2
    ).data
    assert point_roles(observations[1]) == [("right", "source"), ("right", "target")]
    assert [change["executed_offset"] for change in result["guidance_updates"]] == [1, 10]


def test_initial_closed_gripper_and_pregrasp_opening_keep_new_source_until_closure():
    tools, observations = fixture([np.zeros(50), np.ones(50), np.zeros(50), np.zeros(50)])
    state = tools.primitives.env.last_info["robot_state"]
    state["qpos_target14"][6] = 0.0
    state["left_gripper"] = 0.0
    tools.register_monitor(code="def monitor(ctx):\n    return False\n")
    result = tools.run_monitored_policy(
        instruction=INSTRUCTION, guidance=EVENT_GUIDANCE, max_chunks=4
    ).data
    assert all(("left", "source") in point_roles(obs) for obs in observations[:3])
    assert point_roles(observations[3]) == [("left", "target"), ("right", "source"), ("right", "target")]
    assert result["guidance_updates"] == [
        {"arm": "left", "event": "source_consumed_on_close", "executed_offset": 101}
    ]
