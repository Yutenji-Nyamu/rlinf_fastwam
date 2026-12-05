"""Source-guided semantic labels; explicit unresolved cases need real annotation.

Frame intervals are inclusive. A close/open event is accepted as a grasp/release
only for a reviewed pick-place task whose complete event count matches its code.
No generic contact stage is inferred from a closed gripper.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

STACK_STEPS = {
    "stack_blocks_two": ["place the red block at the stack base", "place the green block on the red block"],
    "stack_blocks_three": ["place the red block at the stack base", "place the green block on the red block", "place the blue block on the green block"],
}


def automatic_labels(source: dict, native: dict, frames: int) -> dict | None:
    from robotwin50_native import complete_pairs
    task = source["name"]
    if task in STACK_STEPS:
        instructions = STACK_STEPS[task]
    else:
        return None
    pairs = complete_pairs(native)
    if len(pairs) != len(instructions) or any(pairs[i]["grasp_frame"] <= pairs[i-1]["release_frame"] for i in range(1, len(pairs))):
        return None
    if sum(event["kind"] == "close" for event in native["events"]) != len(pairs):
        return None
    indices = native["indices"]
    segments, start = [], 0
    for number, (sentence, pair) in enumerate(zip(instructions, pairs)):
        end = int(np.searchsorted(indices, pair["release_frame"], side="right") - 1)
        if not start <= end < frames:
            return None
        segments.append({"start_frame": start, "end_frame": end, "subtask_id": f"step_{number}",
                         "instruction": f"Use the {pair['arm']} arm to {sentence}.",
                         "arms": [pair["arm"]], "semantic_phase": "pick_and_place", "physical_phase": None,
                         "verified_events": [{"arm": pair["arm"], "kind": kind, "native_frame": pair[field]}
                                             for kind, field in (("grasp", "grasp_frame"), ("release", "release_frame"))]})
        start = end + 1
    # Final post-release retreat/settling remains part of the last semantic
    # pick-place instruction; do not invent a universal source-code stage.
    if start < frames:
        segments[-1]["end_frame"] = frames - 1
    return {"task": task, "provenance": {"method": "reviewed_expert_order_plus_recorded_gripper_events",
             "source_url": source["source_url"], "source_sha256": source["source_sha256"]}, "segments": segments}


def validate_labels(labels: dict, task: str, episode: int, frame_count: int) -> list[dict]:
    if labels["task"] != task or int(labels["episode_index"]) != episode:
        raise ValueError("Annotation task/episode identity mismatch")
    provenance = labels.get("provenance", {})
    if not provenance.get("method") or not provenance.get("source_url"):
        raise ValueError("Annotation requires method and expert source provenance")
    segments, next_start = labels["segments"], 0
    for segment in segments:
        start, end = segment["start_frame"], segment["end_frame"]
        if not isinstance(start, int) or not isinstance(end, int) or start != next_start or not start <= end < frame_count:
            raise ValueError(f"Annotation intervals must cover every frame exactly once: {segment}")
        text = segment.get("instruction", "").strip()
        if not text or text.lower() in {"todo", "pending", "unknown"} or "<" in text or "{" in text or "task-specified" in text:
            raise ValueError("Annotation instruction must be actual text, not a placeholder")
        if 'arms' not in segment or set(segment['arms']) - {'left','right'}:
            raise ValueError("Annotation must name the actual active arm(s)")
        if not segment['arms'] and (segment.get('verified_events') or segment.get('operation_points')):
            raise ValueError('Visual events require an actual acting arm; idle intervals have no points')
        for point in segment.get('operation_points',[]):
            if point.get('semantic_role','source') not in ('source','target'):
                raise ValueError('Operation-point semantic role must be source or target')
            if point['arm'] not in segment['arms'] or not 0<=point['reference_frame']<frame_count:
                raise ValueError('Operation point requires an actual arm and reference frame')
            uv=point['uv_normalized']
            geometry_source=point.get('coordinate_source')=='recorded_sim_actor_functional_point'
            if len(uv)!=2 or not all(isinstance(v,(int,float)) and np.isfinite(v) and (geometry_source or 0<=v<=1) for v in uv):
                raise ValueError('Operation point must be normalized within the head image')
        for point in segment.get('spatial_targets',[]):
            if point['arm'] not in segment['arms'] or not isinstance(point['native_frame'],int):
                raise ValueError('Spatial target requires acting arm and actual native frame')
            if 'world_xyz' in point and (len(point['world_xyz'])!=3 or not np.isfinite(point['world_xyz']).all()):
                raise ValueError('Expert spatial target must contain three finite world coordinates')
        next_start = end + 1
    if next_start != frame_count:
        raise ValueError("Annotation must cover the full episode")
    return segments


def training_text(original: str, instruction: str) -> str:
    # Task+current-instruction format follows RACER III-C.2; the semantic step
    # itself follows GR00T2 G.2/VP-VLA source-guided decomposition.
    return f"Task goal: {original}\nCurrent instruction: {instruction}"
