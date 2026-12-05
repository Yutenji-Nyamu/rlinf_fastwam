# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resident agent-written monitoring and grounding on existing RoboTwin tools."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from rpent.tools import ToolResult, iter_tools, tool


def retire_executed_points(
    guidance: dict[str, Any], before: dict[str, Any], per_step: list[dict[str, Any]],
    *, closed_threshold: float = 0.5, executed_offset: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Retire consumed stage points from observed transitions, without tracking them.

    The event-point interface is stage-local. An initially closed gripper alone
    does not consume a newly supplied source. Opening before its first closure
    can be preparation for grasping, so it does not discard pending guidance.
    Historical single-pair callers retain their original interface.
    """
    if "event_points" not in guidance:
        return guidance, []
    active = deepcopy(guidance)
    previous = np.asarray(before["qpos_target14"])[[6, 13]]
    updates = []
    source_kinds = {"source", "grasp", "contact"}
    for index, step in enumerate(per_step):
        current = np.asarray(step["qpos_target14"])[[6, 13]]
        for arm_index, arm in enumerate(("left", "right")):
            closed = previous[arm_index] > closed_threshold >= current[arm_index]
            opened = previous[arm_index] <= closed_threshold < current[arm_index]
            points = active["event_points"]
            pending_source = any(
                point["arm"] == arm and point["kind"] in source_kinds for point in points
            )
            if closed:
                remaining = [
                    point for point in points
                    if not (point["arm"] == arm and point["kind"] in source_kinds)
                ]
                event = "source_consumed_on_close"
            elif opened and not pending_source:
                remaining = [point for point in points if point["arm"] != arm]
                event = "arm_guidance_retired_on_open"
            else:
                continue
            if len(remaining) != len(points):
                active["event_points"] = remaining
                updates.append({
                    "arm": arm, "event": event,
                    "executed_offset": executed_offset + index + 1,
                })
        previous = current
    return active, updates


class GuidedStageTools:
    """Keep policy execution local until the registered function requests the agent."""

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
        self._monitor = None
        self._monitor_name = None
        self._monitor_sha256 = None
        self._monitor_memory = {}
        self._monitor_include_head_rgb = False

    @tool(readonly=True)
    def register_monitor(
        self, *, code: str, name: str = "monitor", include_head_rgb: bool = False
    ) -> ToolResult:
        """Compile and retain agent-written monitor(ctx) once for this subtask.

        The function returns False to keep the VLA running, or
        {"trigger": True, "reason": "..."} to recall the agent. ctx contains
        robot_state, before_robot_state, per_step, episode_status, elapsed_s,
        executed_steps, chunk_index, active_guidance, guidance_updates and
        persistent memory. ctx is a dict:
        use ctx["robot_state"]["left_gripper"], not ctx.robot_state.
        np is available.
        Opt into head_rgb only when the function needs current image pixels.
        The function must only inspect observations and update its memory.
        """
        namespace = {"np": np}
        exec(compile(code, f"<robotwin-monitor:{name}>", "exec"), namespace)
        monitor = namespace.get("monitor")
        if not callable(monitor):
            raise ValueError("monitor code must define callable monitor(ctx)")
        self._monitor = monitor
        self._monitor_name = name
        self._monitor_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
        self._monitor_memory = {}
        self._monitor_include_head_rgb = include_head_rgb
        return ToolResult(data={
            "registered": True, "monitor_name": name,
            "source_sha256": self._monitor_sha256,
            "include_head_rgb": include_head_rgb,
        })

    @tool
    def run_monitored_policy(
        self,
        *,
        instruction: str,
        guidance: dict[str, Any],
        max_chunks: int | None = None,
    ) -> ToolResult:
        """Keep the original VLA running inside this call until the monitor fires or the episode ends.

        After each original H50 call, evaluate the already registered function.
        False continues directly to the next H50 without returning to the
        planner or invoking a language model. True returns a reason and the
        usual fresh Toolkit observation. max_chunks is an optional run budget,
        not a monitor condition or a periodic high-level replanning schedule.
        Before the next H50, actual closing transitions consume that arm's
        source point and subsequent opening transitions retire its target.
        """
        if self._monitor is None:
            raise RuntimeError("register_monitor must be called before running the policy")
        if max_chunks is not None and (type(max_chunks) is not int or max_chunks < 1):
            raise ValueError("max_chunks must be a positive integer or null")
        started = self.clock()
        executed = chunks = checks = 0
        trigger = "run_budget"
        decision = {"trigger": False, "reason": ""}
        active_guidance = deepcopy(guidance)
        guidance_updates = []
        while max_chunks is None or chunks < max_chunks:
            env = self.primitives.env
            status = self.primitives.status()
            if status.get("eval_success") is True:
                trigger = "native_success"
                break
            if env.terminated or env.truncated:
                trigger = "episode_terminal"
                break
            before = deepcopy(env.last_info["robot_state"])
            result = self.primitives.pi05_act(
                chunks=1, use_length=50, instruction=instruction, guidance=active_guidance
            )
            count = int(result.data["executed_steps"])
            if count == 0:
                trigger = result.data["stop_reason"]
                break
            chunks += 1
            per_step = deepcopy(env.last_info.get("per_step", []))
            active_guidance, updates = retire_executed_points(
                active_guidance, before, per_step,
                closed_threshold=self.closed_threshold, executed_offset=executed,
            )
            guidance_updates.extend(updates)
            executed += count
            status = self.primitives.status()
            context = {
                "before_robot_state": before,
                "robot_state": deepcopy(env.last_info["robot_state"]),
                "per_step": per_step,
                "active_guidance": deepcopy(active_guidance),
                "guidance_updates": updates,
                "episode_status": deepcopy(status),
                "elapsed_s": self.clock() - started,
                "executed_steps": executed, "chunk_index": chunks,
                "memory": self._monitor_memory,
            }
            if self._monitor_include_head_rgb:
                context["head_rgb"] = np.asarray(env.render_camera("head"))
            value = self._monitor(context)
            checks += 1
            if isinstance(value, (bool, np.bool_)):
                decision = {"trigger": bool(value), "reason": "monitor returned true" if value else ""}
            elif isinstance(value, dict) and isinstance(value.get("trigger"), (bool, np.bool_)):
                decision = {**value, "trigger": bool(value["trigger"])}
            else:
                raise TypeError("monitor must return a boolean or a mapping with boolean trigger")
            if decision["trigger"]:
                trigger = "monitor"
                break
            if status.get("eval_success") is True:
                trigger = "native_success"
                break
            if env.terminated or env.truncated:
                trigger = "episode_terminal"
                break
        return ToolResult(data={
            "trigger": trigger,
            "monitor_triggered": decision["trigger"],
            "monitor_decision": decision,
            "monitor_name": self._monitor_name,
            "monitor_source_sha256": self._monitor_sha256,
            "monitor_checks": checks,
            "executed_steps": executed, "executed_chunks": chunks,
            "elapsed_s": self.clock() - started,
            "active_guidance": active_guidance,
            "guidance_updates": guidance_updates,
            "episode_status": self.primitives.status(),
            "task_success": self.primitives.status().get("eval_success") is True,
        })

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
        if definition.name == "pi05_stage":
            continue
        if definition.name == "ground_head" and grounder is None:
            continue
        toolkit.add_tool(definition)
    return tools


def monitor_prompt(prompt: dict[str, Any]) -> dict[str, Any]:
    """Describe the opt-in resident monitor using the original planner prompt."""
    prompt = dict(prompt)
    prompt["POLICY CONTRACT"] = (
        "Use run_monitored_policy for Sidney pi0.5 motion: the tool internally reuses "
        "the original pi05_act, three RGB cameras, absolute QPOS14 and H50/M10."
    )
    prompt["POLICY INSTRUCTION"] = (
        "Preserve the complete current subtask, object identities, acting arm and spatial relations. "
        "Use the joint training text format: Task goal: <complete user goal>\\n"
        "Current instruction: <current concrete subtask>. "
        "Register a lightweight monitor(ctx) once, then call run_monitored_policy with the "
        "full instruction and guidance. The VLA continues within that tool call while the "
        "function returns False; do not arrange a high-level agent turn after every H50."
    )
    if isinstance(prompt.get("VISUAL GUIDANCE"), str):
        prompt["VISUAL GUIDANCE"] = prompt["VISUAL GUIDANCE"].replace(
            "Use pi05_act(", "Use run_monitored_policy("
        )
    prompt["RESIDENT MONITOR"] = (
        "Use register_monitor(code=..., name=..., include_head_rgb=False). Define monitor(ctx) "
        "returning False while execution should continue, or {trigger: True, reason: ...} "
        "when new agent reasoning is needed. ctx supplies before_robot_state, robot_state, "
        "per_step, episode_status, elapsed_s, executed_steps, chunk_index, active_guidance, "
        "guidance_updates and persistent memory; "
        "ctx is a dict: use ctx['robot_state']['left_gripper'], not attribute access. "
        "np is available. Enable head_rgb only if your function uses image pixels. "
        "Keep the function short and observation-only; do not call any language model or robot "
        "control from it. Gripper qpos_target14 positions are left=6 and right=13. "
        "A closed-to-open crossing from <=0.5 to >0.5 can request a release check. "
        "The native episode end also returns automatically. On a trigger, inspect its reason "
        "and the new observation, then continue, revise the substep, or finish according to "
        "native success. Points identify the current stage's operation part and intended goal, "
        "not a moving EEF/TCP track. The tool removes a source after an actual open-to-closed "
        "transition, then retires that arm's remaining points after release, before the next H50. "
        "Inspect active_guidance and guidance_updates when deciding whether a new stage is needed. "
        "On a new or revised stage, replace the points using the current observation; do not carry "
        "a consumed source or a completed destination into the next instruction. Use the target "
        "object's action site, e.g. the block for hammering or pan interior for placing bread; "
        "do not substitute the tool's current position or a generic lifting TCP endpoint. "
        "max_chunks is an optional explicit run budget."
    )
    prompt.pop("PATH GUIDANCE", None)
    from robots.robotwin.visual_guidance import POINT_GUIDANCE_PROMPT
    prompt["VISUAL GUIDANCE"] = POINT_GUIDANCE_PROMPT
    return prompt
