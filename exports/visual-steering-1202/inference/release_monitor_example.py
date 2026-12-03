# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Recall the agent only on an actually executed gripper opening transition."""


def monitor(ctx):
    if not ctx["per_step"]:
        raise ValueError("release monitor requires executed per-step QPOS14 feedback")
    previous = ctx["before_robot_state"]["qpos_target14"]
    for index, step in enumerate(ctx["per_step"]):
        current = step["qpos_target14"]
        for arm, position in (("left", 6), ("right", 13)):
            if previous[position] <= 0.5 < current[position]:
                return {"trigger": True, "reason": "gripper_open_transition",
                        "arm": arm, "chunk_action_offset": index + 1}
        previous = current
    return False
