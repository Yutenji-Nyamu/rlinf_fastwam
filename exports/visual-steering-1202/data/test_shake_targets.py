"""Keep a restored-pose goal distinct from the six recorded shake arrivals."""

from copy import deepcopy

import numpy as np

from shake_targets import (add_shake_targets, expert_targets, is_shake_phase,
                           canonical_edge_direction, offscreen_bearing_agrees)


def example(*, combined=True, restore_goal=True):
    # Subsampled canonical indices make accidental canonical/native mixing visible.
    indices = np.arange(32) * 2
    poses = np.zeros((63, 7))
    poses[:, 3] = 1.0
    goals = expert_targets("shake_bottle")
    for ordinal, at in enumerate((4, 8, 12, 16, 20, 24)):
        poses[indices[[at, at + 1]], 3:] = goals[ordinal % 2]
    final_goal = {
        "arm": "left", "native_frame": 62,
        "coordinate_source": "reviewed_demonstrated_stage_goal",
        "description": "Restore the final elevated holding orientation.",
    }
    lift = {
        "start_frame": 0, "end_frame": 3, "arms": ["left"],
        "semantic_phase": "lift_and_orient",
        "spatial_targets": [{**final_goal, "native_frame": 6}],
    }
    shake = {
        "start_frame": 4, "end_frame": 31 if combined else 25, "arms": ["left"],
        "semantic_phase": "shake_and_restore_holding_pose" if combined else "shake",
        "spatial_targets": [final_goal] if combined and restore_goal else [],
    }
    segments = [lift, shake]
    if not combined:
        segments.append({
            "start_frame": 26, "end_frame": 31, "arms": ["left"],
            "semantic_phase": "return_to_target_orientation",
            "spatial_targets": [final_goal],
        })
    return {"task": "shake_bottle", "segments": segments}, {
        "indices": indices, "arms": {"left": {"tcp": poses}},
    }


def test_merged_restore_tail_reuses_future_goal_instead_of_last_shake_arrival():
    label, native = example()
    report = add_shake_targets(label, native)
    targets = label["segments"][1]["spatial_targets"]
    assert report[0]["status"] == "six_recorded_endpoints"
    assert report[0]["canonical_frames"] == [4, 8, 12, 16, 20, 24]
    assert len(targets) == 7
    assert targets[-2]["end_frame"] == 24
    assert targets[-2]["native_frame"] == 48
    assert targets[-1] == {
        "arm": "left", "native_frame": 62,
        "coordinate_source": "reviewed_demonstrated_stage_goal",
        "description": "Restore the final elevated holding orientation.",
        "start_frame": 25, "end_frame": 31,
    }
    # The reviewer calls this once before requesting frames and once afterward.
    once = deepcopy(targets)
    assert add_shake_targets(label, native) == report
    assert label["segments"][1]["spatial_targets"] == once


def test_merged_restore_without_reviewed_goal_reports_the_missing_goal():
    label, native = example(restore_goal=False)
    report = add_shake_targets(label, native)
    assert report[0]["status"] == "needs_endpoint_review"
    assert "restored-pose" in report[0]["reason"]
    targets = label["segments"][1]["spatial_targets"]
    assert len(targets) == 6
    assert targets[-1]["end_frame"] == 24  # No invented goal for the restore tail.


def test_separate_lift_and_return_stages_are_not_replaced_with_half_strokes():
    label, native = example(combined=False)
    lift, restore = deepcopy(label["segments"][0]), deepcopy(label["segments"][2])
    report = add_shake_targets(label, native)
    assert report[0]["status"] == "six_recorded_endpoints"
    assert label["segments"][0] == lift
    assert label["segments"][2] == restore
    targets = label["segments"][1]["spatial_targets"]
    assert len(targets) == 6 and targets[-1]["end_frame"] == 25


def test_preparing_for_shaking_does_not_request_the_first_shake_endpoint():
    # The two real ep17 label spellings must both keep the preparation goal.
    for phase in ("orient_for_shaking", "orientation_and_prepare_shake"):
        label, native = example(combined=False)
        label["segments"][0]["semantic_phase"] = phase
        preparation = deepcopy(label["segments"][0])
        report = add_shake_targets(label, native)
        assert report[0]["status"] == "six_recorded_endpoints"
        assert label["segments"][0] == preparation
        assert all(target["start_frame"] >= 4 for target in label["segments"][1]["spatial_targets"])


def test_actual_shake_and_combined_execution_phases_remain_enabled():
    for phase in ("shake", "shaking", "shake_held_bottle", "shake_and_restore_holding_pose", "orient_and_shake"):
        assert is_shake_phase(phase)
    for phase in ("shake_preparation", "lift_and_orient", "return_to_target_orientation"):
        assert not is_shake_phase(phase)


def test_offscreen_direction_aliases_and_shared_edge_do_not_require_identical_granularity():
    assert canonical_edge_direction("top right") == "top-right"
    assert canonical_edge_direction("UPPER_RIGHT") == "top-right"
    assert canonical_edge_direction("right-top") == "top-right"
    assert offscreen_bearing_agrees("top right", "top")  # Actual horizontal-shake ep32.
    assert offscreen_bearing_agrees("upper right", "top-right")
    assert offscreen_bearing_agrees("top", "top-right")
    assert offscreen_bearing_agrees("lower left", "bottom")


def test_offscreen_direction_rejects_opposition_or_no_shared_edge():
    assert not offscreen_bearing_agrees("top-right", "bottom-right")
    assert not offscreen_bearing_agrees("top-right", "top-left")
    assert not offscreen_bearing_agrees("top-right", "left")
    assert not offscreen_bearing_agrees("top", "right")
    assert not offscreen_bearing_agrees("unknown", "top")
    assert not offscreen_bearing_agrees("top-bottom", "top")
    assert not offscreen_bearing_agrees("top", "")
