# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in stage feedback and visual grounding on existing RoboTwin primitives."""

from __future__ import annotations

import io
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from rpent.tools import ToolResult, iter_tools, tool


class GuidedStageTools:
    """Return stage events to the existing planner without changing its plan."""

    def __init__(
        self,
        primitives: Any,
        *,
        grounder: Any = None,
        completion_checker: Callable[[dict[str, Any], str], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        closed_threshold: float = 0.5,
    ) -> None:
        self.primitives = primitives
        self.grounder = grounder
        self.completion_checker = completion_checker
        self.clock = clock
        self.closed_threshold = closed_threshold

    @tool(readonly=True)
    def observe_stage(self) -> ToolResult:
        """Read native status and gripper feedback; use the usual camera observation to judge the step."""
        state = self.primitives.env.last_info["robot_state"]
        return ToolResult(data={
            "episode_status": self.primitives.status(),
            "gripper": {arm: float(state[f"{arm}_gripper"]) for arm in ("left", "right")},
            "completion_checker_enabled": self.completion_checker is not None,
        })

    @tool
    def pi05_stage(
        self,
        *,
        instruction: str,
        guidance: dict[str, Any],
        max_chunks: int,
        timeout_s: float = 45.0,
    ) -> ToolResult:
        """Run up to max_chunks existing H50 calls with the same instruction and points.

        Return to the planner at an opening transition, checker completion,
        45-second deadline, native episode end, or the caller's chunk budget.
        Keep the original grasp point after grasping. Only the planner starts
        or revises a substep; a checker result never sets native task success.
        """
        if type(max_chunks) is not int or max_chunks < 1:
            raise ValueError("max_chunks must be a positive integer")
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        started = self.clock()
        executed = 0
        chunks = 0
        events = []
        checker_done = False
        trigger = "chunk_budget"
        for _ in range(max_chunks):
            env = self.primitives.env
            status = self.primitives.status()
            if status.get("eval_success") is True:
                trigger = "native_success"
                break
            if env.terminated or env.truncated:
                trigger = "episode_terminal"
                break
            if self.clock() - started >= timeout_s:
                trigger = "timeout"
                break
            previous = np.asarray(env.last_info["robot_state"]["qpos_target14"])[[6, 13]]
            result = self.primitives.pi05_act(
                chunks=1, use_length=50, instruction=instruction, guidance=guidance
            )
            count = int(result.data["executed_steps"])
            if count == 0:
                trigger = result.data["stop_reason"]
                break
            chunks += 1
            per_step = env.last_info.get("per_step", [])
            if len(per_step) != count:
                raise ValueError("stage monitoring requires per-step executed QPOS14 feedback")
            for index, step in enumerate(per_step):
                current = np.asarray(step["qpos_target14"])[[6, 13]]
                opened = (previous <= self.closed_threshold) & (current > self.closed_threshold)
                for arm_index in np.flatnonzero(opened):
                    events.append({
                        "arm": ("left", "right")[int(arm_index)],
                        "executed_offset": executed + index + 1,
                        "event": "gripper_open_transition",
                    })
                previous = current
            executed += count
            status = self.primitives.status()
            if status.get("eval_success") is True:
                trigger = "native_success"
                break
            if env.terminated or env.truncated:
                trigger = result.data["stop_reason"]
                break
            if events:
                trigger = "gripper_open_transition"
                break
            if self.clock() - started >= timeout_s:
                trigger = "timeout"
                break
            if self.completion_checker is not None:
                checker_done = self.completion_checker(
                    self.primitives._build_lingbot_observation(), instruction
                )
                if type(checker_done) is not bool:
                    raise TypeError("completion checker must return a boolean step judgment")
                if checker_done:
                    trigger = "completion_checker"
                    break
        return ToolResult(data={
            "trigger": trigger,
            "query_agent": True,
            "executed_steps": executed,
            "executed_chunks": chunks,
            "elapsed_s": self.clock() - started,
            "events": events,
            "checker_step_done": checker_done,
            "completion_checker_enabled": self.completion_checker is not None,
            "episode_status": self.primitives.status(),
            "task_success": self.primitives.status().get("eval_success") is True,
            "instruction": instruction,
            "guidance": guidance,
        })

    @tool(readonly=True)
    def ground_head(self, *, query: str) -> ToolResult:
        """Locate a visible target with the configured GroundingAgent; return original head pixels [u,v]."""
        from PIL import Image

        rgb = np.asarray(self.primitives.env.render_camera("head"))
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        result = self.grounder.ground(stream.getvalue(), query)
        return ToolResult(data={
            "found": result.found,
            "point_uv": list(result.point_xy) if result.point_xy is not None else None,
            "image_size_wh": list(result.image_size),
            "coordinate_space": "head_rgb_original_pixels_uv",
            "source_take_action_cnt": self.primitives.status()["take_action_cnt"],
        })


def install_agent_tools(
    toolkit: Any,
    primitives: Any,
    *,
    grounder: Any = None,
    completion_checker: Callable[[dict[str, Any], str], bool] | None = None,
) -> GuidedStageTools:
    """Register opt-in tools on the existing toolkit and observation/capture path."""
    tools = GuidedStageTools(
        primitives, grounder=grounder, completion_checker=completion_checker
    )
    for definition in iter_tools(tools):
        if definition.name == "ground_head" and grounder is None:
            continue
        toolkit.add_tool(definition)
    return tools
