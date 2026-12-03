# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Register this source as one G.2-inspired event monitor; not a planner loop."""


def monitor(ctx):
    if len(ctx["per_step"]) == 0:
        raise ValueError("G2 event monitor requires executed per-step QPOS14 feedback")
    previous = ctx["before_robot_state"]["qpos_target14"]
    for index, step in enumerate(ctx["per_step"]):
        current = step["qpos_target14"]
        for arm, position in (("left", 6), ("right", 13)):
            if previous[position] <= 0.5 < current[position]:
                return {"trigger": True, "reason": "gripper_open_transition",
                        "arm": arm, "chunk_action_offset": index + 1}
        previous = current
    if ctx["elapsed_s"] >= 45.0:
        return {"trigger": True, "reason": "no_step_end_after_45_seconds"}
    return False
