"""Prepare/merge semantic labels and build one visual-language RoboTwin50 root.

CPU only. Reuses accepted canonical schema, action alignment, metadata and point
renderer; does not call a simulator, policy or annotation API. Unresolved labels
become real multimodal annotation requests, never placeholder training text.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from build_visual_pair import (HEAD, ImageStats, calibration_at, decode_image,
    encoded_png, load_renderer, numeric_stats, prepare_source, replace_column,
    write_json, write_jsonl)
from robotwin50_native import load_native, project_path
from robotwin50_language import automatic_labels, validate_labels, training_text
from robotwin50_guidance import render_guidance

CAMS = [HEAD, "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


def episode_data(config: dict, source: dict, episode: int):
    parquet = source["root"] / source["info"]["data_path"].format(
        episode_chunk=episode // source["info"]["chunks_size"], episode_index=episode)
    table = pq.read_table(parquet)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if state.shape != action.shape or state.shape[1:] != (14,):
        raise ValueError(f"Expected absolute QPOS14: {parquet}")
    native = load_native(config, episode, state, action)
    prompts = [source["tasks"][int(index)] for index in table["task_index"].to_pylist()]
    return parquet, table, state, action, native, prompts


def annotation_path(root: Path, task: str, episode: int) -> Path:
    return root / task / f"episode_{episode:06d}.json"


def emit_request(root: Path, config: dict, episode: int, parquet: Path, table, native: dict, prompts: list):
    destination = annotation_path(root, config["name"], episode)
    frames = len(prompts)
    indices = native["indices"]
    selected = {0, frames - 1, *np.linspace(0, frames - 1, 8, dtype=int).tolist()}
    for event in native["events"]:
        center = int(np.argmin(np.abs(indices - event["native_frame"])))
        selected.update({max(0, center - 1), center, min(frames - 1, center + 1)})
    selected = sorted(selected)
    sheet = Image.new("RGB", (3 * 240, len(selected) * 204), "white")
    draw = ImageDraw.Draw(sheet)
    for row, frame in enumerate(selected):
        for column, key in enumerate(CAMS):
            image = decode_image(table[key][frame].as_py(), Path(config["canonical_root"]))
            tile = Image.fromarray(image).resize((240, 180))
            sheet.paste(tile, (column * 240, row * 204 + 24))
        draw.text((4, row * 204 + 4), f"frame {frame} | head / left wrist / right wrist", fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    preview = destination.with_suffix(".jpg")
    sheet.save(preview, quality=90)
    request = {
        "task": config["name"], "episode_index": episode, "frame_count": frames,
        "canonical_parquet": str(parquet), "native_hdf5": native["path"],
        "original_instructions": list(dict.fromkeys(prompts)),
        "expert_source_url": config["source_url"], "expert_source_sha256": config["source_sha256"],
        "source_guided_plan": config["source_guided_plan"], "keyframe_sheet": str(preview),
        "keyframe_indices": selected, "native_frame_indices": indices.tolist(),
        "recorded_gripper_transitions": native["events"],
        "annotation_instruction": (
            "Read the actual expert source and synchronized head/wrist keyframes. Label contiguous inclusive frame intervals "
            "covering the entire episode with actual semantic subtask instructions, object/goal relations, and active arms. "
            "Use source branch plus observed video, not task-name-only guesses. For uncertain non-gripper boundaries, inspect "
            "additional frames in canonical_parquet. Gripper transitions are candidates, not contact ground truth. "
            "Keep task goal separate from current subtask. physical_phase is optional: assign HINT free_move/pre_contact/"
            "transport_contact/dexterous_contact only when visible evidence supports it; otherwise null. "
            "Optional boxes/arrows must specify exact frame_index and image pixel coordinates; do not propagate a moving box "
            "without tracking. Return an actual JSON annotation with task, episode_index, provenance(method,source_url,"
            "source_sha256,annotator,evidence_frames), and segments(start_frame,end_frame,subtask_id,instruction,arms,"
            "semantic_phase,physical_phase,verified_events). verified_events are only semantically verified grasp/release "
            "events using native_frame. No invented release at episode end. Add primitives_by_frame only if explicitly labeled."
        ),
        "method_sources": ["https://arxiv.org/html/2603.22003v3#S3.SS3",
                           "https://arxiv.org/html/2609.02653v3",
                           "https://arxiv.org/html/2601.01618v1#A3.SS1"],
    }
    write_json(destination, request)


def selected_sources(manifest: dict, tasks: list | None, limit: int | None):
    unknown = set(tasks or []) - {source["name"] for source in manifest["sources"]}
    if unknown:
        raise ValueError(f"Requested sources not yet restored: {unknown}")
    sources = []
    for config in manifest["sources"]:
        if tasks and config["name"] not in tasks:
            continue
        source = prepare_source(config)
        selected = source["episodes"] if limit is None else source["episodes"][:limit]
        sources.append((config, source, selected))
    if not sources:
        raise ValueError("No selected sources")
    return sources


def prepare(args, manifest: dict):
    receipts = []
    for config, source, episodes in selected_sources(manifest, args.tasks, args.limit_per_task):
        for meta in episodes:
            episode = int(meta["episode_index"])
            parquet, table, state, action, native, prompts = episode_data(config, source, episode)
            destination = annotation_path(args.annotations, config["name"], episode)
            existing = destination.exists()
            labels = json.loads(destination.read_text(encoding="utf-8")) if existing else automatic_labels(config, native, len(prompts))
            if labels is not None:
                if not existing:
                    labels["episode_index"] = episode
                validate_labels(labels, config["name"], episode, len(prompts))
                if not destination.exists():
                    write_json(destination, labels)
                status = "labeled"
            else:
                emit_request(args.requests, config, episode, parquet, table, native, prompts)
                status = "needs_visual_annotation"
            receipt = {"task": config["name"], "episode_index": episode, "frames": len(prompts),
                       "status": status, "state_alignment_max_error": native["state_alignment_max_error"],
                       "canonical_mapping": "verified_by_all_frame_state_and_next_action"}
            receipts.append(receipt)
            print(json.dumps(receipt), flush=True)
    write_json(args.annotations / "PREPARATION_REPORT.json", {
        "episodes": len(receipts), "labeled": sum(row["status"] == "labeled" for row in receipts),
        "requests": sum(row["status"] != "labeled" for row in receipts), "receipts": receipts})


def frame_geometry(native: dict, frame: int, segment: dict, rgb: np.ndarray, path_points: int, primitives: list):
    indices = native["indices"]
    native_frame = int(indices[frame])
    start = int(indices[segment["start_frame"]])
    end = int(indices[segment["end_frame"]])
    # One reference path per semantic subtask, held until its monitor fires.
    # Match the online agent's persistent guidance; do not silently shrink it
    # every policy frame. Action-Sketcher C.3 likewise shares a subtask sketch.
    sample_indices = np.unique(np.linspace(start, end, min(path_points, end - start + 1), dtype=int))
    intr = calibration_at(native["intrinsic"], native_frame, (3, 3))
    extr = calibration_at(native["extrinsic"], native_frame, (3, 4))
    paths = []
    for arm in segment["arms"]:
        tcp = native["arms"][arm]["tcp"][sample_indices]
        paths.append({"arm": arm, "native_frames": sample_indices.tolist(),
                      "tcp_world_wxyz": tcp.tolist(), "uv": project_path(tcp[:, :3], intr, extr, rgb.shape)})
    points = []
    events = segment.get("verified_events", [])
    releases = [int(event["native_frame"]) for event in events if event["kind"] == "release"]
    if releases and native_frame > max(releases):
        events = []
    for event in events:
        arm, at, kind = event["arm"], int(event["native_frame"]), event["kind"]
        if arm not in segment["arms"] or kind not in ("grasp", "release") or not 0 <= at < len(native["arms"][arm]["tcp"]):
            raise ValueError(f"Invalid verified event: {event}")
        uv = project_path(native["arms"][arm]["tcp"][[at], :3], intr, extr, rgb.shape)[0]
        if uv is not None:
            points.append({"arm": arm, "kind": kind, "uv": uv, "native_frame": at})
    return {"schema": "robotwin50-guidance-v1", "paths": paths, "event_points": points, "primitives": primitives}


def build(args, manifest: dict):
    sources = selected_sources(manifest, args.tasks, args.limit_per_task)
    annotations, missing = {}, []
    for config, source, episodes in sources:
        for meta in episodes:
            episode = int(meta["episode_index"])
            path = annotation_path(args.annotations, config["name"], episode)
            if not path.is_file():
                missing.append({"task": config["name"], "episode_index": episode})
                continue
            labels = json.loads(path.read_text(encoding="utf-8"))
            validate_labels(labels, config["name"], episode, int(meta["length"]))
            annotations[(config["name"], episode)] = labels
    if missing:
        write_json(args.annotations / "MISSING_LABELS.json", {"count": len(missing), "episodes": missing})
        raise ValueError(f"Need actual annotations for {len(missing)} episodes; see MISSING_LABELS.json")
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh build destination: {args.output}; annotation ingestion is incremental in --annotations")
    reference = sources[0][1]["info"]
    for _, source, _ in sources:
        for key in ("features", "fps", "robot_type"):
            if source["info"][key] != reference[key]:
                raise ValueError(f"Canonical schema mismatch: {source['root']}: {key}")
    args.output.mkdir(parents=True)
    write_json(args.output / "source_manifest.json", manifest)
    point_renderer = load_renderer(args.point_renderer)
    tasks, episode_metas, stats_rows, receipts = {}, [], [], []
    global_frame = 0
    for config, source, episodes in sources:
        for meta in episodes:
            old_episode = int(meta["episode_index"])
            new_episode = len(episode_metas)
            parquet, table, state, action, native, prompts = episode_data(config, source, old_episode)
            labels = annotations[(config["name"], old_episode)]
            segments = validate_labels(labels, config["name"], old_episode, len(prompts))
            per_frame = [segment for segment in segments for _ in range(segment["start_frame"], segment["end_frame"] + 1)]
            texts = [training_text(original, segment["instruction"]) for original, segment in zip(prompts, per_frame)]
            text_ids = []
            for sentence in texts:
                if sentence not in tasks:
                    tasks[sentence] = len(tasks)
                text_ids.append(tasks[sentence])
            table = replace_column(table, "episode_index", [new_episode] * len(prompts))
            table = replace_column(table, "index", range(global_frame, global_frame + len(prompts)))
            table = replace_column(table, "task_index", text_ids)
            image_stats, heads, sidecar = ImageStats(), [], []
            for frame, segment in enumerate(per_frame):
                rgb = decode_image(table[HEAD][frame].as_py(), source["root"])
                guidance = frame_geometry(native, frame, segment, rgb, args.path_points,
                                          labels.get("primitives_by_frame", {}).get(str(frame), []))
                marked = render_guidance(rgb, guidance, point_renderer)
                image_stats.add(marked)
                heads.append(encoded_png(marked))
                sidecar.append({"frame_index": frame, "native_frame_index": int(native["indices"][frame]),
                                "original_instruction": prompts[frame], "instruction": segment["instruction"],
                                "subtask_id": segment["subtask_id"], "semantic_phase": segment.get("semantic_phase"),
                                "physical_phase": segment.get("physical_phase"), "guidance": guidance})
            table = replace_column(table, HEAD, heads)
            relative = Path(f"data/chunk-{new_episode // 1000:03d}/episode_{new_episode:06d}.parquet")
            (args.output / relative).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, args.output / relative)
            stats = copy.deepcopy(source["stats"][old_episode])
            for key in ("episode_index", "index", "task_index"):
                stats[key] = numeric_stats(np.asarray(table[key].to_pylist()))
            stats[HEAD] = image_stats.result()
            stats_rows.append({"episode_index": new_episode, "stats": stats})
            episode_metas.append({"episode_index": new_episode, "length": len(prompts), "tasks": list(dict.fromkeys(texts))})
            write_jsonl(args.output / "labels" / f"episode_{new_episode:06d}.jsonl", sidecar)
            write_json(args.output / "annotations" / f"episode_{new_episode:06d}.json", labels)
            # Full poses preserve orientation and timing beyond the rendered
            # path samples; neither actions nor model state are changed.
            geometry = args.output / "geometry" / f"episode_{new_episode:06d}.npz"
            geometry.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(geometry, left_tcp=native["arms"]["left"]["tcp"], right_tcp=native["arms"]["right"]["tcp"],
                                canonical_native_indices=native["indices"])
            receipt = {"episode_index": new_episode, "source": config["name"], "source_episode_index": old_episode,
                       "canonical_parquet": str(parquet), "frames": len(prompts), "subtasks": len(segments),
                       "state_alignment_max_error": native["state_alignment_max_error"],
                       "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                       "action_sha256": hashlib.sha256(action.tobytes()).hexdigest(),
                       "annotation_method": labels["provenance"]["method"]}
            receipts.append(receipt)
            global_frame += len(prompts)
            print(json.dumps(receipt), flush=True)
    info = copy.deepcopy(reference)
    info.update(total_episodes=len(episode_metas), total_frames=global_frame, total_tasks=len(tasks), total_videos=0,
                total_chunks=(len(episode_metas) + 999) // 1000, chunks_size=1000,
                splits={"train": f"0:{len(episode_metas)}"},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    write_json(args.output / "meta/info.json", info)
    write_jsonl(args.output / "meta/episodes.jsonl", episode_metas)
    write_jsonl(args.output / "meta/episodes_stats.jsonl", stats_rows)
    write_jsonl(args.output / "meta/tasks.jsonl", [{"task_index": index, "task": text} for text, index in tasks.items()])
    write_jsonl(args.output / "episodes_manifest.jsonl", receipts)
    counts = {config["name"]: len(episodes) for config, _, episodes in sources}
    full = (manifest.get("complete") is True and len(counts) == 50 and len(manifest["expected_tasks"]) == 50
            and set(counts) == set(manifest["expected_tasks"]) and all(count == 50 for count in counts.values()))
    summary = {"format": "robotwin50-joint-visual-language-v1", "ready_for_formal_training": full,
               "tasks": counts, "episodes": len(receipts), "frames": global_frame,
               "output": str(args.output), "language_complete": True,
               "action_space": "unchanged_canonical_absolute_qpos14", "fps": info["fps"],
               "path_points": args.path_points, "path_sampling": "fixed_semantic_segment_equidistant_native_frames",
               "renderer": str(Path(__file__).with_name("robotwin50_guidance.py")),
               "normalization": "reuse_Sidney_original_mean_std_no_reestimation"}
    write_json(args.output / ("BUILD_COMPLETE.json" if full else "SAMPLE_COMPLETE.json"), summary)


def ingest(args, manifest: dict):
    sources = {config["name"]: prepare_source(config) for config in manifest["sources"]}
    paths = [args.responses] if args.responses.is_file() else sorted(args.responses.rglob("*.json"))
    for path in paths:
        labels = json.loads(path.read_text(encoding="utf-8"))
        task, episode = labels["task"], int(labels["episode_index"])
        source = sources[task]
        meta = next(row for row in source["episodes"] if int(row["episode_index"]) == episode)
        validate_labels(labels, task, episode, int(meta["length"]))
        if labels["provenance"]["method"] != "reviewed_expert_order_plus_recorded_gripper_events" and not labels["provenance"].get("annotator"):
            raise ValueError("Actual video annotation requires annotator provenance")
        write_json(annotation_path(args.annotations, task, episode), labels)
        print(json.dumps({"event": "annotation_merged", "task": task, "episode_index": episode}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "ingest", "build"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--limit-per-task", type=int)
    parser.add_argument("--path-points", type=int, default=16)
    parser.add_argument("--point-renderer", type=Path, default=Path(__file__).resolve().parents[1] / "inference/visual_guidance.py")
    args = parser.parse_args()
    if args.path_points < 2 or args.limit_per_task is not None and args.limit_per_task < 1:
        parser.error("path-points >= 2; limit-per-task positive")
    if args.mode == "prepare" and args.requests is None or args.mode == "build" and args.output is None or args.mode == "ingest" and args.responses is None:
        parser.error("prepare needs --requests; build needs --output; ingest needs --responses")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    {"prepare": prepare, "ingest": ingest, "build": build}[args.mode](args, manifest)


if __name__ == "__main__":
    main()
