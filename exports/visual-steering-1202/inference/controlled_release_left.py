# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Controlled perturbation after a visually confirmed left-arm grasp prefix."""


def perturb(primitives):
    result = primitives.release(arm="left")
    return {
        "kind": "controlled_gripper_release",
        "arm": "left", "primitive": "release",
        "uses_original_default_steps": True,
        "execution": result.data,
    }
