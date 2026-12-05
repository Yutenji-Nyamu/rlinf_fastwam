"""Join 50 reviewed task plans to pinned source and existing dataset inventories."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


# Each plan describes actual task-program behavior, not inferred frame boundaries.
# Exact source methods/calls/line ranges and SHA256 are carried into the result.
PLANS = {
    "adjust_bottle": ("held_orientation", "grasp the bottle; lift and orient it upright while keeping it held"),
    "beat_block_hammer": ("tool_contact", "grasp and lift the hammer; align its striking face with the block; strike the block"),
    "blocks_ranking_rgb": ("sequential_pick_place", "place the red, green and blue blocks at their ordered target locations"),
    "blocks_ranking_size": ("sequential_pick_place", "place the three blocks in descending size order at the target locations"),
    "click_alarmclock": ("direct_contact", "approach the clock top button; press downward; retreat after the successful press"),
    "click_bell": ("direct_contact", "approach the bell top; press downward; retreat after the successful press"),
    "dump_bin_bigbin": ("transfer_pour", "grasp the small bin; stage and regrasp it with the other arm if required; move above the large bin and tilt to pour"),
    "grab_roller": ("coordinated_hold", "grasp the two roller handles with both arms; lift the roller together"),
    "handover_block": ("handover", "grasp the block; hold at the handover location; receive with the other arm; release the first arm; place on the pad"),
    "handover_mic": ("handover", "grasp and raise the microphone; present it at the handover location; receive with the other arm; release and withdraw the first arm"),
    "lift_pot": ("coordinated_hold", "grasp both pot handles; lift the pot with both arms"),
    "move_can_pot": ("single_pick_place", "grasp and lift the can; place the can at the pot target"),
    "move_playingcard_away": ("single_pick_place", "grasp the playing cards; move them laterally away; release"),
    "move_stapler_pad": ("single_pick_place", "grasp and lift the stapler; align and place it on the pad"),
    "hanging_mug": ("regrasp_fixture", "grasp the mug; stage and regrasp it if required; align its handle with the rack; hang and withdraw"),
    "open_laptop": ("articulated_contact", "approach the laptop contact region; establish contact and raise the lid"),
    "open_microwave": ("articulated_contact", "approach and engage the microwave door or handle; open it along the task-program branch; release and reposition if required"),
    "pick_diverse_bottles": ("coordinated_hold", "grasp the two selected bottles with their assigned arms; lift and orient both while retaining the grasps"),
    "pick_dual_bottles": ("coordinated_hold", "grasp both bottles with the assigned arms; lift and orient both while retaining the grasps"),
    "place_a2b_left": ("single_pick_place", "grasp object A; place it to the left of object B using the arm selected by the expert"),
    "place_a2b_right": ("single_pick_place", "grasp object A; place it to the right of object B using the arm selected by the expert"),
    "place_bread_basket": ("bimanual_sequence", "pick the two bread pieces using the actual single-arm or dual-arm branch; place each into the basket"),
    "place_bread_skillet": ("support_and_place", "grasp the skillet and bread with opposite arms; position the held skillet; place the bread into it"),
    "place_can_basket": ("support_and_place", "grasp and position the can; place it into the basket; grasp and lift the basket with the other arm"),
    "place_cans_plasticbox": ("bimanual_sequence", "grasp and lift both cans; place the first and then the second at the box target regions"),
    "place_container_plate": ("single_pick_place", "grasp and lift the container; place it on the plate; withdraw"),
    "place_dual_shoes": ("bimanual_sequence", "grasp and lift both shoes; align and place the two shoes at their respective targets"),
    "place_empty_cup": ("single_pick_place", "grasp and lift the empty cup; place it at the target; withdraw"),
    "place_fan": ("single_pick_place", "grasp and lift the fan; align and place it at the target"),
    "place_burger_fries": ("bimanual_sequence", "grasp the hamburger and fries with their assigned arms; place each at its tray target"),
    "place_mouse_pad": ("single_pick_place", "grasp and lift the mouse; align and place it on the pad"),
    "place_object_basket": ("support_and_place", "grasp and position the object; release it into the basket; grasp and lift the basket with the opposite arm"),
    "place_object_scale": ("single_pick_place", "grasp and lift the object; place it on the scale"),
    "place_object_stand": ("single_pick_place", "grasp and lift the object; place it on the display stand"),
    "place_phone_stand": ("single_pick_place", "grasp the phone; align and place it in the phone stand"),
    "move_pillbottle_pad": ("single_pick_place", "grasp and lift the pill bottle; place it on the pad"),
    "place_shoe": ("single_pick_place", "grasp and lift the shoe; orient and place it at the target; release"),
    "press_stapler": ("direct_contact", "approach the stapler top with the gripper; close the gripper; press the stapler at its contact region"),
    "put_bottles_dustbin": ("handover_sequence", "pick the next bottle; hand it to the left arm when required by the source branch; release it into the dustbin; repeat for all bottles"),
    "put_object_cabinet": ("support_and_place", "grasp the object while the opposite arm engages the cabinet; open the cabinet; place the object inside"),
    "rotate_qrcode": ("orient_and_place", "grasp and lift the QR-code object; rotate it to the required orientation and place it"),
    "scan_object": ("coordinated_tool", "grasp the scanner and object with opposite arms; lift and present the object; align the scanner with the object target"),
    "shake_bottle": ("held_motion", "grasp and raise the bottle; perform the demonstrated shaking motion while retaining the grasp; return to the target pose"),
    "shake_bottle_horizontally": ("held_motion", "grasp and orient the bottle horizontally; perform the demonstrated shaking motion; return to the target pose"),
    "stack_blocks_three": ("sequential_pick_place", "place red at the stack base; place green on red; place blue on green"),
    "stack_blocks_two": ("sequential_pick_place", "place red at the stack base; place green on red"),
    "stack_bowls_three": ("sequential_pick_place", "place the first bowl at the stack base; stack the second and then the third bowl"),
    "stack_bowls_two": ("sequential_pick_place", "place the first bowl at the stack base; stack the second bowl on it"),
    "stamp_seal": ("tool_contact", "grasp and raise the seal; align its stamping surface with the target; stamp"),
    "turn_switch": ("direct_contact", "close the gripper; approach the switch contact region and operate the switch"),
}

G2_REAL = "https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=103"
G2_PATH = "https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=107"
HINT = "https://arxiv.org/html/2609.02653v3"
SKETCH = "https://arxiv.org/html/2601.01618v1"
VPVLA = "https://arxiv.org/html/2603.22003v3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    archive_inventory = json.loads(args.archives.read_text(encoding="utf-8"))
    archives = {row["task"]: row for row in archive_inventory["archives"]}
    if set(PLANS) != {row["task"] for row in inventory["tasks"]} or set(PLANS) != set(archives):
        raise ValueError("Plans, pinned source list and archive list must cover exactly the same 50 tasks")
    tasks = []
    for source in inventory["tasks"]:
        task = source["task"]
        family, plan = PLANS[task]
        pnp = family in {"single_pick_place", "sequential_pick_place", "bimanual_sequence"}
        coordinated = family in {"coordinated_hold", "bimanual_sequence", "support_and_place", "coordinated_tool", "handover", "handover_sequence", "transfer_pour", "regrasp_fixture"}
        orientation = family in {"held_orientation", "held_motion", "orient_and_place", "transfer_pour", "coordinated_tool", "articulated_contact"}
        tasks.append({
            "task": task, "family": family, "source_guided_plan": plan,
            "source_url": source["source_url"], "source_sha256": source["source_sha256"],
            "source_methods": [{k: m[k] for k in ("name", "line", "end_line")} for m in source["source_methods"]],
            "canonical": source["canonical"],
            "canonical_alias_candidate": "/data/chenyiteng/datasets/robotwin2/canonical/pi0-aloha-clean50-v1" if task == "adjust_bottle" else None,
            "canonical_alias_status": "task text matches; builder must verify every native state and next-frame action" if task == "adjust_bottle" else None,
            "archive": archives[task],
            "native_restore_status": "already_restored" if task in {"place_a2b_left", "place_a2b_right"} else "reuse_pinned_archive_required",
            "visual_representation": {
                "required_base": "time_colored_tcp_paths_for_annotated_active_arms",
                "event_discs": "optional_only_at_verified_grasp_or_release; no fictitious release at episode end",
                "grasp_release_pair_usable": pnp,
                "coordinated_or_arm_transfer": coordinated,
                "direction_or_rotation_arrows": "annotate_from_subtask_and_visible_object_goal" if orientation else "optional_if_semantically_required",
                "object_or_goal_box": "optional_annotation; requires actual target localization",
            },
            "language_annotation": {
                "original_instruction": "preserve_canonical_prompt",
                "subtask_instruction": "new_source_guided_segment_label; bind objects/goals/actual arms",
                "phase": "new_Human_or_VLM_video_annotation_using_HINT_definitions",
                "boundaries": "expert_execution_trace_if_available; otherwise source_guided_video_annotation with gripper events as candidates",
                "status": "not_yet_frame_annotated",
            },
            "method_sources": [G2_PATH, G2_REAL, HINT, VPVLA, SKETCH],
        })
    groups = {}
    for task in tasks:
        groups.setdefault(task["family"], []).append(task["task"])
    result = {
        "format": "robotwin50-visual-language-coverage-v1", "verified_at": "2026-12-03",
        "goal": "one augmented RoboTwin50 dataset; one visual-plus-fine-language SFT",
        "task_count": 50, "demonstration_target": 2500,
        "source_revision": inventory["source_revision"],
        "archive_revision": archive_inventory["revision"],
        "groups": groups, "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"task_count": len(tasks), "groups": {k:len(v) for k,v in groups.items()}, "output": str(args.output)}))


if __name__ == "__main__":
    main()
