"""Export one successful replay-plus-teacher trajectory with G.2 RGB labels.

Uses native per-action records from inference/recovery_capture.py. TCP poses
are already recorded: no EEF offset, action conversion, image resize or agent
pixel reuse is applied. Run on the server CPU; outputs stay on the data disk.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from relabel_g2 import detect_grasp_release, frame_guidance, select_event_pair

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from visual_guidance import render_guidance


def read_records(root: Path, teacher_only: bool = False) -> list[tuple[dict, Path]]:
    records = []
    for phase in (("teacher",) if teacher_only else ("prefix_replay", "teacher")):
        manifest = root / phase / "steps.jsonl"
        if not manifest.exists() and phase == "prefix_replay":
            continue  # An explicitly zero-length replay starts the teacher at reset.
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item["phase"] != phase or item["action_type"] != "qpos":
                    raise ValueError(f"Unexpected phase/action type in {manifest}")
                records.append((item, manifest.parent / item["arrays"]))
    if not records or records[-1][0]["phase"] != "teacher":
        raise ValueError("A recorded teacher continuation is required")
    if records[-1][0]["episode_status"].get("eval_success") is not True:
        raise ValueError("The final recorded native status is not successful")
    counts = [int(item["before_action_count"]) for item, _ in records]
    start = counts[0] if teacher_only else 0
    if counts != list(range(start, start + len(records))):
        raise ValueError("Selected supervision must be one contiguous recorded action segment")
    identity = {(item["task_name"], item["task_config"], item["seed"]) for item, _ in records}
    if len(identity) != 1:
        raise ValueError("Replay and teacher records refer to different episodes")
    return records


def recorded_events(records: list[tuple[dict, Path]], threshold: float):
    grippers = {arm: [] for arm in ("left", "right")}
    tcp = {arm: [] for arm in ("left", "right")}
    for _, path in records:
        with np.load(path, allow_pickle=False) as arrays:
            for arm in grippers:
                grippers[arm].append(float(arrays[f"{arm}_gripper"]))
                tcp[arm].append(arrays[f"{arm}_tcp_pose"].copy())
    # The last executed action can be the release. Include its after-state
    # for event detection without inventing an extra image/action sample.
    with np.load(records[-1][1], allow_pickle=False) as arrays:
        for arm in grippers:
            grippers[arm].append(float(arrays[f"after_{arm}_gripper"]))
            tcp[arm].append(arrays[f"after_{arm}_tcp_pose"].copy())
    pairs = []
    for arm in grippers:
        pairs.extend(detect_grasp_release(
            arm, np.asarray(grippers[arm]), np.asarray(tcp[arm]),
            closed_threshold=threshold,
        ))
    if not pairs or len({pair.arm for pair in pairs}) != 1:
        raise ValueError("This exporter retains the existing A2B single-active-arm event contract")
    return sorted(pairs, key=lambda pair: pair.grasp_frame)


def export(records_root: Path, output: Path, threshold: float, teacher_only: bool = False) -> dict:
    records = read_records(records_root, teacher_only)
    pairs = recorded_events(records, threshold)
    output.mkdir(parents=True, exist_ok=False)
    marked_frames = 0
    with (output / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for index, (item, source) in enumerate(records):
            with np.load(source, allow_pickle=False) as arrays:
                head = arrays["head"]
                pair = select_event_pair(pairs, index)
                guidance = frame_guidance(
                    pair,
                    intrinsic_cv=arrays["head_intrinsic_cv"],
                    extrinsic_cv=arrays["head_extrinsic_cv"],
                    image_shape=head.shape,
                    frame_id=f"recovery/frame-{index}",
                )
                guidance = {"schema": "gr00t2-points-v1", "frame_id": f"recovery/frame-{index}",
                            "event_points": ([{"arm": guidance["arm"], "kind": kind, "uv": guidance[kind]}
                                              for kind in ("grasp", "release") if guidance.get(kind) is not None]
                                             if guidance else [])}
                marked = render_guidance(head, guidance)
                marked_frames += bool(guidance["event_points"])
                image_dir = output / "images" / f"frame-{index:06d}"
                image_dir.mkdir(parents=True)
                images = {
                    "head-raw": head,
                    "head-marked": marked,
                    "left-wrist": arrays["left_wrist"],
                    "right-wrist": arrays["right_wrist"],
                }
                for name, rgb in images.items():
                    Image.fromarray(rgb).save(image_dir / f"{name}.png")
                image_path = lambda name: (image_dir / f"{name}.png").relative_to(output).as_posix()
                state = arrays["qpos_target14"]
                action = arrays["action14"]
                if state.shape != (14,) or action.shape != (14,):
                    raise ValueError(f"Expected original QPOS14 in {source}")
                sample = {
                    "frame_index": index,
                    "phase": item["phase"],
                    "before_action_count": item["before_action_count"],
                    "source_arrays": str(source.resolve()),
                    "instruction": item["instruction"],
                    "original_instruction": item.get("original_instruction", item["instruction"]),
                    "instruction_source": item.get("instruction_source", "original_task"),
                    "training_text": (
                        f"Task goal: {item.get('original_instruction', item['instruction'])}\n"
                        f"Current instruction: {item['instruction']}"
                    ),
                    "observation.images.cam_high": image_path("head-marked"),
                    "observation.images.cam_left_wrist": image_path("left-wrist"),
                    "observation.images.cam_right_wrist": image_path("right-wrist"),
                    "raw_head": image_path("head-raw"),
                    "observation.state": state.tolist(),
                    "action": action.tolist(),
                    "guidance": guidance,
                    "events": pair.record() if pair else None,
                    "head_image_size_wh": [head.shape[1], head.shape[0]],
                    "episode_status_after_action": item["episode_status"],
                }
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    first = records[0][0]
    summary = {
        "task_name": first["task_name"], "task_config": first["task_config"],
        "seed": first["seed"], "native_success": True,
        "frames": len(records), "marked_frames": marked_frames,
        "phase_counts": dict(Counter(item["phase"] for item, _ in records)),
        "source_records": str(records_root.resolve()),
        "supervision": "teacher_only" if teacher_only else "prefix_replay_plus_teacher",
        "first_native_action_count": first["before_action_count"],
        "event_pairs": [pair.record() for pair in pairs],
        "closed_threshold": threshold,
        "positions": "recorded native TCP; no additional EEF offset",
        "projection": "event TCP world point with each current image's recorded K/extrinsic_cv",
        "action_alignment": "pre-action observation/state paired with that executed action14",
        "language": "recorded instruction preserved; no generated stage rewrite",
        "guidance_schema": "gr00t2-points-v1",
        "requested_agent_pixels_used_for_labels": False,
        "samples": "samples.jsonl",
    }
    (output / "episode.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--closed-threshold", type=float, default=0.5)
    parser.add_argument("--teacher-only", action="store_true", help="Export only the successful teacher segment from its real initial state; exclude any perturbation")
    args = parser.parse_args()
    print(json.dumps(export(args.records_root, args.output_dir, args.closed_threshold, args.teacher_only), ensure_ascii=False))


if __name__ == "__main__":
    main()
