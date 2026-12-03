"""Focused CPU checks for the shared renderer and exact RPC-input evidence."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


_spec = importlib.util.spec_from_file_location(
    "visual_guidance_under_test", Path(__file__).with_name("visual_guidance.py")
)
guidance_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guidance_module)


def observation():
    return {
        "views": {
            name: {"rgb": np.full((48, 64, 3), i + 20, dtype=np.uint8)}
            for i, name in enumerate(("head", "left_wrist", "right_wrist"))
        },
        "robot_state": {"qpos_target14": np.arange(14, dtype=np.float32)},
        "task_language": "put A to the left of B",
    }


def test_disc_plus_arm_color_and_original_pixels():
    source = np.zeros((48, 64, 3), dtype=np.uint8)
    markers = {"arm": "left", "grasp": [12, 12], "release": [40, 28]}
    result = guidance_module.render_guidance(
        source, markers, radius_px=6, cross_half_length_px=10, cross_width_px=3, outline_px=0
    )
    np.testing.assert_array_equal(result[12, 12], [255, 0, 255])
    np.testing.assert_array_equal(result[28, 40], [255, 0, 255])
    np.testing.assert_array_equal(result[28, 50], [255, 0, 255])
    np.testing.assert_array_equal(result[33, 45], [0, 0, 0])
    np.testing.assert_array_equal(result[18, 18], [0, 0, 0])
    assert not source.any()
    right = guidance_module.render_guidance(source, dict(markers, arm="right"))
    np.testing.assert_array_equal(right[12, 12], [0, 255, 255])
    assert right.shape == source.shape and right.dtype == source.dtype


@pytest.mark.parametrize(
    "height,width,radius,half_length,line_width,outline",
    [(480, 640, 12, 20, 7, 5), (240, 320, 6, 10, 4, 3)],
)
def test_default_sizes_follow_resolution_without_scaling_coordinates(
    height, width, radius, half_length, line_width, outline
):
    source = np.zeros((height, width, 3), dtype=np.uint8)
    markers = {"arm": "left", "grasp": [40, 40], "release": [100, 100]}
    obs = {"views": {"head": {"rgb": source}}, "task_language": "use the left arm"}
    marked, receipt = guidance_module.mark_head_and_receipt(
        guidance_module.attach_guidance(obs, guidance=markers), source
    )
    colored = np.any(marked, axis=-1)
    assert colored[40, 40] and colored[100, 100]
    assert colored[40, 40 + radius] and not colored[40, 41 + radius]
    assert colored[100, 100 + half_length] and not colored[100, 101 + half_length]
    assert colored[:, 100 + half_length - 1].sum() == line_width
    assert not source.any()
    assert receipt["guidance"]["grasp"] == [40.0, 40.0]
    assert receipt["guidance"]["release"] == [100.0, 100.0]
    assert receipt["head_shape"] == [height, width, 3]
    style = receipt["marker_style"]
    assert style["reference_head_size_wh"] == [640, 480]
    assert style["dimension_units"] == "rendered_head_pixels"
    assert style["size_scale"] == width / 640
    assert (style["radius_px"], style["cross_half_length_px"], style["cross_width_px"]) == (
        radius, half_length, line_width
    )
    assert style["outline_px"] == outline
    assert style["outline_rgb"] == [0, 0, 0]
    if width == 640:
        fixed = guidance_module.render_guidance(
            source, markers, radius_px=12, cross_half_length_px=20, cross_width_px=7, outline_px=5
        )
        np.testing.assert_array_equal(marked, fixed)


def test_explicit_sizes_remain_native_pixels_at_320():
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    markers = {"arm": "right", "grasp": [40, 40], "release": [100, 100]}
    marked = guidance_module.render_guidance(
        source, markers, radius_px=6, cross_half_length_px=10, cross_width_px=3, outline_px=0
    )
    colored = np.any(marked, axis=-1)
    assert colored[40, 46] and not colored[40, 47]
    assert colored[100, 110] and not colored[100, 111]
    assert colored[90:111, 109].sum() == 3


@pytest.mark.parametrize("height,width,radius,half,outline", [(480, 640, 12, 20, 5), (240, 320, 6, 10, 3)])
def test_outline_preserves_color_centers_and_stops_at_declared_extent(height, width, radius, half, outline):
    source = np.full((height, width, 3), 255, dtype=np.uint8)
    result = guidance_module.render_guidance(
        source, {"arm": "right", "grasp": [40, 40], "release": [100, 100]}
    )
    for y, x, core in ((40, 40, radius), (100, 100, half)):
        np.testing.assert_array_equal(result[y, x + core], [0, 255, 255])
        np.testing.assert_array_equal(result[y, x + core + outline], [0, 0, 0])
        np.testing.assert_array_equal(result[y, x + core + outline + 1], [255, 255, 255])
    assert (source == 255).all()


def test_guidance_is_call_local_and_legacy_is_exact():
    original = observation()
    assert guidance_module.attach_guidance(original) is original
    original_head = original["views"]["head"]["rgb"]
    head, receipt = guidance_module.mark_head_and_receipt(original, original_head)
    assert head is original_head and receipt is None
    requested = {"arm": "right", "release": [40, 28], "frame_id": 0}
    guided = guidance_module.attach_guidance(
        original, instruction="put A to the right of B", guidance=requested
    )
    marked, receipt = guidance_module.mark_head_and_receipt(guided, original_head)
    assert guided["task_language"] == "put A to the right of B"
    assert original["task_language"] == "put A to the left of B"
    assert guided["views"] is original["views"]
    assert guided["robot_state"] is original["robot_state"]
    assert (original_head == 20).all()
    assert not np.array_equal(marked, original_head)
    assert receipt["guidance"]["frame_id"] == 0
    assert receipt["original_instruction"] == original["task_language"]


def test_received_input_record_preserves_arrays_and_effective_text(tmp_path):
    obs = observation()
    packed = {
        "main_images": obs["views"]["head"]["rgb"][None],
        "wrist_images": np.stack([
            obs["views"]["left_wrist"]["rgb"], obs["views"]["right_wrist"]["rgb"]
        ])[None],
        "states": obs["robot_state"]["qpos_target14"][None],
        "extra_view_images": None,
        "task_descriptions": ["use the right arm to place A to the right of B"],
    }
    guidance_module.record_policy_input(tmp_path, 1, packed, {"arm": "right"})
    with np.load(tmp_path / "call-000001.npz", allow_pickle=False) as actual:
        for key in ("main_images", "wrist_images", "states"):
            np.testing.assert_array_equal(actual[key], packed[key])
    metadata = json.loads((tmp_path / "call-000001.json").read_text())
    assert metadata["effective_instruction"] == packed["task_descriptions"]
    assert metadata["stage"] == "received_policy_rpc_input_before_model_transforms"


@pytest.mark.parametrize("point", [[-1, 0], [64, 0], [0, 48], [float("nan"), 2]])
def test_points_use_original_head_pixel_space(point):
    with pytest.raises(ValueError, match="outside"):
        guidance_module.render_guidance(
            np.zeros((48, 64, 3), dtype=np.uint8), {"arm": "left", "release": point}
        )


@pytest.mark.parametrize("height,width", [(480, 640), (240, 320)])
def test_current_points_match_accepted_disc_plus_pixels_without_connecting_lines(height, width):
    source = np.full((height, width, 3), 255, dtype=np.uint8)
    old = {"arm": "left", "grasp": [50, 60], "release": [200, 60]}
    guidance = {"schema": "gr00t2-points-v1", "event_points": [
        {"arm": "left", "kind": "grasp", "uv": [50, 60]},
        {"arm": "left", "kind": "release", "uv": [200, 60]}]}
    marked = guidance_module.render_guidance(source, guidance)
    np.testing.assert_array_equal(marked, guidance_module.render_guidance(source, old))
    np.testing.assert_array_equal(marked[60, 125], source[60, 125])
    data_spec = importlib.util.spec_from_file_location("data_points", Path(__file__).parents[1]/"data/robotwin50_guidance.py")
    data_module = importlib.util.module_from_spec(data_spec);data_spec.loader.exec_module(data_module)
    np.testing.assert_array_equal(data_module.render_guidance(source, guidance, guidance_module), marked)


def test_point_schema_allows_two_arms_and_no_actual_event():
    source = np.full((240, 320, 3), 255, dtype=np.uint8)
    guidance = {"schema": "gr00t2-points-v1", "event_points": [
        {"arm": "left", "kind": "grasp", "uv": [50, 60]},
        {"arm": "right", "kind": "release", "uv": [200, 60]}]}
    result = guidance_module.render_guidance(source, guidance)
    np.testing.assert_array_equal(result[60, 50], [255, 0, 255])
    np.testing.assert_array_equal(result[60, 200], [0, 255, 255])
    np.testing.assert_array_equal(guidance_module.render_guidance(source,
        {"schema": "gr00t2-points-v1", "event_points": []}), source)
    with pytest.raises(ValueError, match="archived"):
        guidance_module.render_guidance(source, {"schema": "robotwin50-guidance-v1", "paths": []})


def test_pair_survives_language_subtask_boundary_and_ends_after_release():
    spec = importlib.util.spec_from_file_location("events", Path(__file__).parents[1]/"data/robotwin50_guidance.py")
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    grasp = dict(arm="right", kind="grasp", native_frame=58)
    release = dict(arm="right", kind="release", native_frame=140)
    segments = [dict(arms=["right"], verified_events=[grasp]),
                dict(arms=["right"], verified_events=[grasp, release]),
                dict(arms=["right"], verified_events=[])]
    for frame, segment in [(0, segments[0]), (58, segments[0]), (59, segments[1]), (140, segments[1])]:
        assert module.select_point_events(segments, segment, frame) == [grasp, release]
    assert module.select_point_events(segments, segments[2], 141) == []
    assert module.select_point_events(segments, segments[1], 141) == []
