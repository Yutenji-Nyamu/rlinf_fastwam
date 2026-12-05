# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T-2-style RGB guidance shared by RPent inference and offline data.

Coordinates are (u, v) pixels in the original head-camera image. The marker
semantics follow GR00T 2, Appendix G.2: grasp=disc, release=plus; left=magenta,
right=cyan. Default sizes use a 640x480 reference and scale with image size;
explicit size arguments remain original-image pixels. The 640x480 defaults are
radius 12, cross half-length 20, width 7 and black outline 5. These are project
choices informed by measured Figure 8 proportions, not author hyperparameters.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ARM_RGB = {"left": (255, 0, 255), "right": (0, 255, 255)}
MARKER_REFERENCE_SIZE_WH = (640, 480)
GRASP_RADIUS_PX = 12
RELEASE_HALF_LENGTH_PX = 20
RELEASE_WIDTH_PX = 7
OUTLINE_PX = 5
OUTLINE_RGB = (0, 0, 0)
RECEIPT_KEY = "_visual_guidance_receipt"
PATH_GUIDANCE_SCHEMA = "robotwin50-guidance-v1"
POINT_GUIDANCE_SCHEMA = "gr00t2-points-v1"
OFFSCREEN_POLICY = "edge_symbol_with_direction_language_v2"
POINT_GUIDANCE_PROMPT = (
    'Pass instruction as Task goal: <original goal>\nCurrent instruction: <specific current subtask>. '
    'Use one format: guidance={schema:"gr00t2-points-v1",event_points:['
    '{arm:"left" or "right",kind:"source" or "target",uv:[u,v]}]}. '
    'Use exactly two visual meanings: source disc = object/part to grasp or manipulate; '
    'target cross = desired destination or surface to press, strike, stamp or scan. '
    'A target does NOT imply opening the gripper. State hold/release/orientation in the instruction. '
    'For a hammer, mark its handle as source and the block strike surface as target. '
    'For adjust_bottle, mark the bottle as source and the desired raised holding location as target. '
    'Draw points in original head-image pixels. A source or target may be outside the head image: '
    'retain its estimated original uv; the renderer shows the same symbol at the edge with a direction hint. '
    'Never treat that edge as the true destination; specify height, orientation and stopping condition in language. '
    'left is magenta, right is cyan. Do not supply paths, lines, masks, boxes or arrows. '
    'Before a grasp mark its source and the current subtask destination when already known; '
    'after grasping remove the consumed source; retain only the still-pending high-level destination. '
    'For hammer use the block target, for pouring the receiving bin, for bread the pan center. '
    'Do not replace these with intermediate lift/TCP points or force markers onto supporting hands. '
    'Use source for a handle to pull or lid edge to lift, target for a button to press. '
    'An arm may have no release. Do not invent a grasp or release event. '
    'Remove completed-stage points. New interaction goals are supplied after the next observation.'
)


def _rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("guidance expects uint8 HWC RGB")
    return image


def normalize_guidance(guidance: dict[str, Any], image_shape) -> dict[str, Any]:
    """Validate a JSON guidance object and retain its source-frame identifier."""
    if isinstance(guidance, dict) and guidance.get("schema") == PATH_GUIDANCE_SCHEMA:
        raise ValueError("Path guidance is archived; current baseline uses gr00t2-points-v1")
    if isinstance(guidance, dict) and guidance.get("schema") == POINT_GUIDANCE_SCHEMA:
        if guidance.get("paths") or guidance.get("primitives"):
            raise ValueError("Current baseline uses source/target points only")
        events = guidance.get("event_points")
        if not isinstance(events, list):
            raise ValueError("guidance.event_points must be a list, possibly empty")
        result = {"schema": POINT_GUIDANCE_SCHEMA, "event_points": []}
        for event in events:
            kind = event.get("kind")
            if kind not in ("source", "target", "grasp", "contact", "release"):
                raise ValueError("Point kind must be source or target (legacy grasp/contact/release accepted)")
            shape_kind = "grasp" if kind in ("source", "contact", "grasp") else "release"
            raw=event.get('uv');arm=event.get('arm')
            if arm not in ARM_RGB or not isinstance(raw,(list,tuple)) or len(raw)!=2 or any(isinstance(x,bool) for x in raw):
                raise ValueError('Each point needs an acting arm and two finite pixel coordinates')
            uv=np.asarray(raw,dtype=float)
            if not np.isfinite(uv).all():raise ValueError('Point must be finite')
            height,width=image_shape[:2]
            outside=not (0<=uv[0]<width and 0<=uv[1]<height)
            canonical={**event,'arm':arm,'kind':kind,'uv':uv.tolist(),'outside_image':outside}
            if outside:
                dim=_marker_dimensions(image_shape)
                margin=dim['cross_half_length_px']+dim['outline_px']+1
                mx=min(margin,(width-1)/2);my=min(margin,(height-1)/2)
                canonical['render_uv']=[float(np.clip(uv[0],mx,width-1-mx)),float(np.clip(uv[1],my,height-1-my))]
                canonical['edge_direction']='-'.join(x for x in (
                    'top' if uv[1]<0 else 'bottom' if uv[1]>=height else '',
                    'left' if uv[0]<0 else 'right' if uv[0]>=width else '') if x)
            else:
                canonical.pop('render_uv',None);canonical.pop('edge_direction',None)
            result['event_points'].append(canonical)
        if "frame_id" in guidance:
            result["frame_id"] = guidance["frame_id"]
        return result
    if not isinstance(guidance, dict) or guidance.get("arm") not in ARM_RGB:
        raise ValueError("guidance.arm must be 'left' or 'right'")
    height, width = image_shape[:2]
    result = {"arm": guidance["arm"], "grasp": None, "release": None}
    for key in ("grasp", "release"):
        point = guidance.get(key)
        if point is None:
            continue
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"guidance.{key} must be [u, v] or null")
        if any(isinstance(value, bool) for value in point):
            raise ValueError(f"guidance.{key} must contain numeric pixel coordinates")
        try:
            point = np.asarray(point, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"guidance.{key} must contain numeric pixel coordinates") from error
        if not np.isfinite(point).all() or not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError(f"guidance.{key} lies outside the {width}x{height} head image")
        result[key] = [float(point[0]), float(point[1])]
    if result["grasp"] is None and result["release"] is None:
        raise ValueError("guidance needs a grasp or release point")
    if "frame_id" in guidance:
        frame_id = guidance["frame_id"]
        if frame_id is not None and not isinstance(frame_id, (str, int)):
            raise ValueError("guidance.frame_id must be a string, integer or null")
        result["frame_id"] = frame_id
    return result


def guidance_language_hint(guidance):
    """Identical frame-specific wording for policy inference and SFT labels."""
    hints=[]
    for point in (guidance or {}).get('event_points',[]):
        if point.get('outside_image'):
            is_source=point['kind'] in ('source','grasp','contact')
            role,symbol=('source','disc') if is_source else ('target','cross')
            phrase=f"The {point['arm']}-arm {role} is beyond the {point['edge_direction']} image edge; the edge {symbol} indicates direction, not the actual object or final stopping position."
            if point.get('direction_only'):
                phrase=f"The next {point['arm']}-arm bottle motion goes beyond the {point['edge_direction']} image edge; the cross indicates direction only, not a precise bottle endpoint."
            if phrase not in hints:hints.append(phrase)
        if point.get('motion_phase_instruction') and point['motion_phase_instruction'] not in hints:
            hints.append(point['motion_phase_instruction'])
    return ' '.join(hints)


def _marker_dimensions(
    image_shape,
    radius_px: int | None = None,
    cross_half_length_px: int | None = None,
    cross_width_px: int | None = None,
    outline_px: int | None = None,
) -> dict[str, int]:
    """Round scaled defaults to nearest pixels; explicit sizes stay literal."""
    scale = min(
        image_shape[1] / MARKER_REFERENCE_SIZE_WH[0],
        image_shape[0] / MARKER_REFERENCE_SIZE_WH[1],
    )
    dimensions = {}
    for name, value, reference in (
        ("radius_px", radius_px, GRASP_RADIUS_PX),
        ("cross_half_length_px", cross_half_length_px, RELEASE_HALF_LENGTH_PX),
        ("cross_width_px", cross_width_px, RELEASE_WIDTH_PX),
        ("outline_px", outline_px, OUTLINE_PX),
    ):
        minimum = 0 if name == "outline_px" else 1
        if value is None:
            dimensions[name] = max(minimum, int(reference * scale + 0.5))
        else:
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError("marker dimensions must be integer pixels; only outline may be zero")
            dimensions[name] = value
    if cross_width_px is not None and cross_width_px % 2 != 1:
        raise ValueError("explicit cross_width_px must be odd")
    return dimensions


def render_guidance(
    image_rgb: np.ndarray,
    guidance: dict[str, Any] | None,
    *,
    radius_px: int | None = None,
    cross_half_length_px: int | None = None,
    cross_width_px: int | None = None,
    outline_px: int | None = None,
) -> np.ndarray:
    """Return a marked copy with coordinates in original-image pixels.

    Omitted dimensions scale from 640x480 by the smaller width/height ratio,
    round half up and use at least one pixel. Explicit dimensions keep their
    original pixel meaning (including the odd-width requirement). An even
    scaled cross width uses the extra pixel on the negative-coordinate side.
    Black outlines improve contrast after the policy's 224-pixel resizing.
    """
    image = _rgb(image_rgb)
    output = image.copy()
    if guidance is None:
        return output
    guidance = normalize_guidance(guidance, image.shape)
    if guidance.get("schema") == POINT_GUIDANCE_SCHEMA:
        for event in guidance["event_points"]:
            shape_kind = "grasp" if event["kind"] in ("source", "contact", "grasp") else "release"
            output = render_guidance(output, {"arm": event["arm"], shape_kind: event.get('render_uv',event['uv'])},
                radius_px=radius_px, cross_half_length_px=cross_half_length_px,
                cross_width_px=cross_width_px, outline_px=outline_px)
        return output
    dimensions = _marker_dimensions(image.shape, radius_px, cross_half_length_px, cross_width_px, outline_px)
    radius_px = dimensions["radius_px"]
    cross_half_length_px = dimensions["cross_half_length_px"]
    cross_width_px = dimensions["cross_width_px"]
    outline_px = dimensions["outline_px"]
    height, width = image.shape[:2]
    color = np.asarray(ARM_RGB[guidance["arm"]], dtype=np.uint8)
    for kind in ("grasp", "release"):
        if guidance[kind] is None:
            continue
        u, v = (int(np.rint(value)) for value in guidance[kind])
        u, v = min(u, width - 1), min(v, height - 1)
        extent = (radius_px if kind == "grasp" else cross_half_length_px) + outline_px
        x0, x1 = max(0, u - extent), min(width, u + extent + 1)
        y0, y1 = max(0, v - extent), min(height, v + extent + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        if kind == "grasp":
            mask = (xx - u) ** 2 + (yy - v) ** 2 <= radius_px**2
            outer = (xx - u) ** 2 + (yy - v) ** 2 <= (radius_px + outline_px)**2
        else:
            low, high = -(cross_width_px // 2), (cross_width_px - 1) // 2
            dx, dy = xx - u, yy - v
            mask = ((abs(dx) <= cross_half_length_px) & (low <= dy) & (dy <= high)) | (
                (abs(dy) <= cross_half_length_px) & (low <= dx) & (dx <= high))
            outer = ((abs(dx) <= extent) & (low - outline_px <= dy) & (dy <= high + outline_px)) | (
                (abs(dy) <= extent) & (low - outline_px <= dx) & (dx <= high + outline_px))
        if outline_px:
            output[y0:y1, x0:x1][outer] = OUTLINE_RGB
        output[y0:y1, x0:x1][mask] = color
    return output


def attach_guidance(
    observation: dict[str, Any],
    *,
    instruction: str | None = None,
    guidance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach call-local instruction/markers without mutating the environment.

    With neither argument, return the original object: legacy calls keep the
    original task language and pixels. A guidance frame_id denotes the frame
    on which the agent selected the points; markers stay fixed within one tool
    call and are redrawn on each current head frame.
    """
    if instruction is None and guidance is None:
        return observation
    if instruction is not None and (not isinstance(instruction, str) or not instruction.strip()):
        raise ValueError("instruction must be a non-empty string")
    head = _rgb(observation["views"]["head"]["rgb"])
    canonical = None if guidance is None else normalize_guidance(guidance, head.shape)
    result = dict(observation)
    result["task_language"] = observation["task_language"] if instruction is None else instruction
    hint=guidance_language_hint(canonical)
    if hint and hint not in result['task_language']:result['task_language']+=' '+hint
    result["_policy_guidance"] = canonical
    result["_policy_request"] = {
        "original_instruction": observation["task_language"],
        "requested_instruction": instruction,
        "effective_instruction": result["task_language"],
        "guidance": canonical,
    }
    return result


def mark_head_and_receipt(observation: dict[str, Any], head: np.ndarray):
    """Shared adapter hook; legacy returns the exact original image object."""
    if "_policy_request" not in observation:
        return head, None
    guidance = observation.get("_policy_guidance")
    marked = head if guidance is None else render_guidance(head, guidance)
    receipt = dict(observation["_policy_request"])
    receipt.update(
        coordinate_space="head_rgb_original_pixels_uv",
        head_shape=list(head.shape),
        original_head_sha256=hashlib.sha256(np.ascontiguousarray(head).tobytes()).hexdigest(),
        marker_style={
            "offscreen_policy": OFFSCREEN_POLICY,
            "source": "filled_disc",
            "target": "plus",
            "grasp": "filled_disc",
            "contact": "filled_disc",
            "release": "plus",
            "arm_rgb": {key: list(value) for key, value in ARM_RGB.items()},
            "reference_head_size_wh": list(MARKER_REFERENCE_SIZE_WH),
            "dimension_units": "rendered_head_pixels",
            "outline_rgb": list(OUTLINE_RGB),
            "size_scale": min(
                head.shape[1] / MARKER_REFERENCE_SIZE_WH[0],
                head.shape[0] / MARKER_REFERENCE_SIZE_WH[1],
            ),
            **_marker_dimensions(head.shape),
        },
    )
    return marked, receipt


def record_policy_input(
    directory: Path | str,
    call_index: int,
    policy_input: dict[str, Any],
    receipt: dict[str, Any] | None = None,
) -> None:
    """Save the exact arrays received by the policy RPC, before model transforms.

    Uncompressed NPZ avoids image re-encoding and preserves uint8 pixels and
    float32 state exactly. JSON contains the effective text and file reference.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"call-{call_index:06d}"
    arrays = {key: value for key, value in policy_input.items() if isinstance(value, np.ndarray)}
    np.savez(directory / f"{stem}.npz", **arrays)
    metadata = {
        "call_index": call_index,
        "stage": "received_policy_rpc_input_before_model_transforms",
        "effective_instruction": list(policy_input["task_descriptions"]),
        "arrays": f"{stem}.npz",
        "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
        "guidance": receipt,
    }
    (directory / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
