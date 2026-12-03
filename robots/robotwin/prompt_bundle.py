# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboTwin prompt bundle assembly."""

from __future__ import annotations

import os
from collections.abc import Mapping

from robots.robotwin.prompts import evaluate as evaluate_parts
from robots.robotwin.prompts import explore as explore_parts
from robots.robotwin.prompts import user as user_parts
from rpent.prompt.utils import PromptNode


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Return the RoboTwin system prompt for the selected run mode."""
    variables = variables or {}
    if variables.get("policy_backend") == "pi05":
        prompt = (
            explore_parts.system_prompt() if variables.get("mode") == "explore"
            else evaluate_parts.system_prompt(variables)
        )
        prompt = {
            key: value.replace("lingbot_act", "pi05_act").replace("LingBot-VLA", "Sidney pi0.5").replace("LingBot", "pi0.5")
            if isinstance(value, str) else value
            for key, value in prompt.items()
        }
        prompt["POLICY CONTRACT"] = "Use pi05_act: Sidney pi0.5, three RGB cameras, absolute QPOS14, H50/M10."
        mode = os.environ.get("RPENT_PI05_GUIDANCE_MODE", "legacy")
        if mode in ("language", "visual"):
            prompt["POLICY INSTRUCTION"] = (
                "Pass the complete current subtask using instruction=, preserving object identities "
                "and spatial relations. All robot motion must come from pi05_act. Observe after each call."
            )
        if mode == "visual":
            prompt["VISUAL GUIDANCE"] = (
                "Select the acting arm and grasp/release points in original head RGB pixels (u,v). "
                "Use pi05_act(instruction=..., guidance={arm: left|right, grasp: [u,v] or null, "
                "release: [u,v] or null, frame_id: source frame label}). The tool renders a grasp disc "
                "and release plus, magenta for left and cyan for right. Keep the full instruction. "
                "Reuse the original grasp and release coordinates in each H50 call for the same "
                "grasp-release substep, including the original grasp point after grasping. "
                "Select new points from the current observation only when starting or revising the substep. "
                "The legacy prompt= argument is log-only."
            )
        from os import environ
        if environ.get("RPENT_VISUAL_STAGE_TOOLS") == "1" and (variables or {}).get(
            "policy_backend", (variables or {}).get("vla_backend")
        ) == "pi05":
            from robots.robotwin.agent_tools import monitor_prompt
            prompt = monitor_prompt(prompt)
        return prompt

    if variables.get("policy_backend") == "uniwam":
        from robots.robotwin.prompts.uniwam import evaluate

        return (
            explore_parts.system_prompt(
                transfer=evaluate.TRANSFER, control=evaluate.CONTROL
            )
            if variables.get("mode") == "explore"
            else evaluate.system_prompt()
        )

    if (
        variables.get("mode", "eval") == "explore"
        and variables.get("policy_kind") != "wam"
    ):
        return explore_parts.system_prompt()
    return evaluate_parts.system_prompt(variables)


def user_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode:
    variables = variables or {}
    is_uniwam = variables.get("policy_backend") == "uniwam"
    if variables.get("policy_kind") == "wam" and not is_uniwam:
        return {
            "TASK": user_parts.WAM_TASK,
            "MEMORY": user_parts.WAM_MEMORY,
        }
    checkpoint = (
        "UniWAM RoboTwin history-flow"
        if is_uniwam
        else "Sidney pi0.5 RoboTwin" if variables.get("policy_backend") == "pi05"
        else "RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500"
    )
    prompt = {
        "CELL": user_parts.CELL + f"- checkpoint: {checkpoint}\n",
        "BEGIN": user_parts.BEGIN,
    }
    if variables.get("mode", "eval") == "explore":
        prompt["EXPLORE MODE"] = explore_parts.USER_MODE
    return prompt


__all__ = ["system_prompt", "user_prompt"]
