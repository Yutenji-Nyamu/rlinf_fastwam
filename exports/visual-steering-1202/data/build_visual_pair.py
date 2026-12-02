"""Build matched raw/marked LeRobot v2.1 datasets from existing canonical data.

Runs on the server's CPU. Images and arrays stay on Data. The manifest supplies
verified native HDF5 keys and frame alignment; action/state/prompt values are
copied from canonical Parquet. Only the marked head-image bytes are changed.

Metadata reindexing follows RLinf toolkits/lerobot/merge_lerobot_datasets.py.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from relabel_g2 import detect_grasp_release, eef_to_tcp, frame_guidance, select_event_pair

HEAD = "observation.images.cam_high"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def replace_column(table: pa.Table, name: str, values: Any) -> pa.Table:
    index = table.schema.get_field_index(name)
    return table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type))


def decode_image(value: dict, root: Path) -> np.ndarray:
    payload = value.get("bytes")
    if payload is not None:
        image = Image.open(io.BytesIO(payload))
    else:
        image = Image.open(root / value["path"])
    with image:
        return np.asarray(image.convert("RGB"))


def encoded_png(image: np.ndarray) -> dict[str, Any]:
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG", compress_level=3)
    return {"bytes": stream.getvalue(), "path": None}


def numeric_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0, keepdims=True).tolist(),
        "max": np.max(values, axis=0, keepdims=True).tolist(),
        "mean": np.mean(values, axis=0, keepdims=True).tolist(),
        "std": np.std(values, axis=0, keepdims=True).tolist(),
        "count": [len(values)],
    }


class ImageStats:
    def __init__(self) -> None:
        self.minimum = np.ones(3)
        self.maximum = np.zeros(3)
        self.total = np.zeros(3)
        self.squared = np.zeros(3)
        self.pixels = 0
        self.frames = 0

    def add(self, image: np.ndarray) -> None:
        pixels = image.reshape(-1, 3).astype(np.float64) / 255.0
        self.minimum = np.minimum(self.minimum, pixels.min(axis=0))
        self.maximum = np.maximum(self.maximum, pixels.max(axis=0))
        self.total += pixels.sum(axis=0)
        self.squared += np.square(pixels).sum(axis=0)
        self.pixels += len(pixels)
        self.frames += 1

    def result(self) -> dict[str, Any]:
        mean = self.total / self.pixels
        std = np.sqrt(np.maximum(0, self.squared / self.pixels - mean * mean))
        return {
            "min": self.minimum.reshape(3, 1, 1).tolist(),
            "max": self.maximum.reshape(3, 1, 1).tolist(),
            "mean": mean.reshape(3, 1, 1).tolist(),
            "std": std.reshape(3, 1, 1).tolist(),
            "count": [self.frames],
        }


def load_renderer(path: Path):
    spec = importlib.util.spec_from_file_location("shared_visual_guidance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration_at(array: np.ndarray, index: int, matrix_shape: tuple[int, int]) -> np.ndarray:
    return array if array.ndim == 2 else array[index]


def load_native(source: dict, episode: int, canonical_state: np.ndarray, canonical_action: np.ndarray) -> tuple:
    member = source["native_file_template"].format(episode_index=episode)
    if "native_archive" in source:
        native_path = f"{source['native_archive']}::{member}"
        with zipfile.ZipFile(source["native_archive"]) as archive:
            native_input = io.BytesIO(archive.read(member))
    else:
        native_path = Path(source["native_root"]) / member
        native_input = native_path
    keys = source["native_keys"]
    with h5py.File(native_input, "r") as h5:
        joints = np.asarray(h5[keys["joint_vector"]], dtype=np.float32)
        intrinsic = np.asarray(h5[keys["intrinsic_cv"]], dtype=np.float64)
        extrinsic = np.asarray(h5[keys["extrinsic_cv"]])
        native_rgb = h5[keys["head_rgb"]][0]
        with Image.open(io.BytesIO(np.asarray(native_rgb).tobytes())) as image:
            native_width, native_height = image.size
        arm_arrays = {
            arm: (np.asarray(h5[keys[f"{arm}_gripper"]]), np.asarray(h5[keys[f"{arm}_endpose"]]))
            for arm in ("left", "right")
        }
    alignment = source["frame_alignment"]
    indices = alignment["start"] + np.arange(len(canonical_state), dtype=np.int64) * alignment["stride"]
    if len(indices) == 0 or indices[-1] >= len(joints):
        raise ValueError(f"Native frame alignment exceeds {native_path}")
    max_error = float(np.max(np.abs(joints[indices] - canonical_state)))
    if not np.allclose(joints[indices], canonical_state, atol=1e-6, rtol=0):
        raise ValueError(f"Canonical/native state misalignment in {native_path}: {max_error}")
    action_indices = indices + alignment["action_offset"]
    if action_indices[-1] >= len(joints) or not np.allclose(joints[action_indices], canonical_action, atol=1e-6, rtol=0):
        raise ValueError(f"Canonical/native next-frame action mismatch in {native_path}")
    # The pinned native->Aloha converter resizes the complete RGB to 640x480.
    # Scale camera intrinsics by that same transformation before drawing.
    target_width, target_height = source["canonical_image_size_wh"]
    intrinsic[..., 0, :] *= target_width / native_width
    intrinsic[..., 1, :] *= target_height / native_height
    event_position = source["event_position"]
    if event_position["frame"] != "tcp" or event_position["recorded_quaternion_order"] != "wxyz":
        raise ValueError("Expected explicitly sourced RoboTwin EEF-wxyz to TCP conversion")
    pairs = []
    for arm, (gripper, pose) in arm_arrays.items():
        tcp_pose = eef_to_tcp(pose, event_position["translation_from_recorded_eef_local_m"])
        pairs.extend(detect_grasp_release(arm, gripper, tcp_pose, closed_threshold=source["gripper_closed_threshold"]))
    if not pairs or len({pair.arm for pair in pairs}) != 1:
        raise ValueError(f"A2B needs one recorded active arm: {native_path}, pairs={pairs}")
    pairs.sort(key=lambda event: event.grasp_frame)
    return native_path, indices, intrinsic, extrinsic, pairs, max_error


def prepare_source(source: dict) -> dict:
    root = Path(source["canonical_root"])
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["features"][HEAD]["dtype"] != "image":
        raise ValueError(f"Expected canonical v2.1 embedded-image dataset: {root}")
    return {
        "root": root,
        "info": info,
        "episodes": read_jsonl(root / "meta/episodes.jsonl"),
        "tasks": {x["task_index"]: x["task"] for x in read_jsonl(root / "meta/tasks.jsonl")},
        "stats": {x["episode_index"]: x["stats"] for x in read_jsonl(root / "meta/episodes_stats.jsonl")},
    }


def build(manifest_path: Path, output: Path, renderer_path: Path, limit_per_source: int | None) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a fresh destination: {output}")
    renderer = load_renderer(renderer_path)
    sources = [(source, prepare_source(source)) for source in manifest["sources"]]
    reference_info = sources[0][1]["info"]
    for _, source in sources:
        for key in ("features", "fps", "robot_type"):
            if source["info"][key] != reference_info[key]:
                raise ValueError(f"Dataset schema mismatch in {source['root']}: {key}")
    output.mkdir(parents=True)
    write_json(output / "source_manifest.json", manifest)
    task_to_id: dict[str, int] = {}
    episode_metas, raw_stats, marked_stats, episode_receipts = [], [], [], []
    global_frame = 0
    for config, source in sources:
        selected = source["episodes"] if limit_per_source is None else source["episodes"][:limit_per_source]
        for meta in selected:
            old_episode = int(meta["episode_index"])
            new_episode = len(episode_metas)
            parquet = source["root"] / source["info"]["data_path"].format(
                episode_chunk=old_episode // source["info"]["chunks_size"], episode_index=old_episode)
            table = pq.read_table(parquet)
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if state.shape != action.shape or state.shape[1:] != (14,):
                raise ValueError(f"Expected aligned absolute QPOS14 in {parquet}")
            native_path, indices, intrinsics, extrinsics, pairs, error = load_native(config, old_episode, state, action)
            frame_count = len(state)
            prompts = [source["tasks"][int(index)] for index in table["task_index"].to_pylist()]
            tasks = []
            for prompt in prompts:
                if prompt not in task_to_id:
                    task_to_id[prompt] = len(task_to_id)
                tasks.append(task_to_id[prompt])
            table = replace_column(table, "episode_index", [new_episode] * frame_count)
            table = replace_column(table, "index", range(global_frame, global_frame + frame_count))
            table = replace_column(table, "task_index", tasks)
            # Canonical v2.1 images are embedded bytes; preserve them in raw and
            # preserve both wrists byte-for-byte in marked.
            for image_key in (HEAD, "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"):
                if any(value.get("bytes") is None for value in table[image_key].to_pylist()):
                    raise ValueError(f"Expected embedded image bytes: {parquet}:{image_key}")
            marked_heads, labels = [], []
            image_stats = ImageStats()
            preview_rows = []
            preview_indices = {0, frame_count - 1}
            for pair in pairs:
                preview_indices.add(int(np.argmin(np.abs(indices - pair.grasp_frame))))
                preview_indices.add(int(np.argmin(np.abs(indices - pair.release_frame))))
            for frame, (native_frame, image_value) in enumerate(zip(indices, table[HEAD].to_pylist())):
                rgb = decode_image(image_value, source["root"])
                pair = select_event_pair(pairs, int(native_frame))
                guidance = frame_guidance(
                    pair,
                    intrinsic_cv=calibration_at(intrinsics, int(native_frame), (3, 3)),
                    extrinsic_cv=calibration_at(extrinsics, int(native_frame), (3, 4)),
                    image_shape=rgb.shape,
                    frame_id=f"{config['name']}/episode-{old_episode}/frame-{frame}",
                )
                marked = renderer.render_guidance(rgb, guidance)
                marked_heads.append(encoded_png(marked))
                image_stats.add(marked)
                labels.append({"frame_index": frame, "native_frame_index": int(native_frame),
                               "guidance": guidance, "events": None if pair is None else pair.record()})
                if new_episode in (0, len(sources[0][1]["episodes"]) if limit_per_source is None else limit_per_source) and frame in preview_indices:
                    preview_rows.append((frame, rgb, marked))
            marked_table = replace_column(table, HEAD, marked_heads)
            relative_parquet = Path(f"data/chunk-{new_episode // 1000:03d}/episode_{new_episode:06d}.parquet")
            for variant, dataset_table in (("raw", table), ("marked", marked_table)):
                destination = output / variant / relative_parquet
                destination.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(dataset_table, destination)
            stats = copy.deepcopy(source["stats"][old_episode])
            for key in ("episode_index", "index", "task_index"):
                stats[key] = numeric_stats(np.asarray(table[key].to_pylist()))
            raw_stats.append({"episode_index": new_episode, "stats": stats})
            modified_stats = copy.deepcopy(stats)
            modified_stats[HEAD] = image_stats.result()
            marked_stats.append({"episode_index": new_episode, "stats": modified_stats})
            episode_metas.append({"episode_index": new_episode, "length": frame_count,
                                  "tasks": list(dict.fromkeys(prompts))})
            write_jsonl(output / "labels" / f"episode_{new_episode:06d}.jsonl", labels)
            receipt = {
                "episode_index": new_episode, "source": config["name"], "source_episode_index": old_episode,
                "canonical_parquet": str(parquet), "native_hdf5": str(native_path),
                "frames": frame_count, "marked_frames": sum(x["guidance"] is not None for x in labels),
                "events": [pair.record() for pair in pairs], "state_alignment_max_error": error,
                "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                "action_sha256": hashlib.sha256(action.tobytes()).hexdigest(),
                "prompt_sha256": hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
            }
            episode_receipts.append(receipt)
            if preview_rows:
                height, width = preview_rows[0][1].shape[:2]
                sheet = Image.new("RGB", (width * 2, (height + 24) * len(preview_rows)), "white")
                drawer = ImageDraw.Draw(sheet)
                for row, (frame, rgb, marked) in enumerate(preview_rows):
                    top = row * (height + 24)
                    drawer.text((4, top + 4), f"{config['name']} ep {old_episode} frame {frame} | raw / marked", fill="black")
                    sheet.paste(Image.fromarray(rgb), (0, top + 24))
                    sheet.paste(Image.fromarray(marked), (width, top + 24))
                sheet.save(output / f"preview-{config['name']}.jpg", quality=90)
            global_frame += frame_count
            print(json.dumps({"episode": new_episode, "source": config["name"], "frames": frame_count,
                              "events": [pair.record() for pair in pairs]}, ensure_ascii=False), flush=True)
    info = copy.deepcopy(reference_info)
    info.update(total_episodes=len(episode_metas), total_frames=global_frame, total_tasks=len(task_to_id),
                total_videos=0, total_chunks=(len(episode_metas) + 999) // 1000, chunks_size=1000,
                splits={"train": f"0:{len(episode_metas)}"},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    for variant, stats in (("raw", raw_stats), ("marked", marked_stats)):
        write_json(output / variant / "meta/info.json", info)
        write_jsonl(output / variant / "meta/episodes.jsonl", episode_metas)
        write_jsonl(output / variant / "meta/episodes_stats.jsonl", stats)
        write_jsonl(output / variant / "meta/tasks.jsonl", [
            {"task_index": index, "task": prompt} for prompt, index in task_to_id.items()])
    summary = {
        "episodes": len(episode_metas), "frames": global_frame, "sources": [c["name"] for c, _ in sources],
        "variants": {name: str(output / name) for name in ("raw", "marked")},
        "renderer": str(renderer_path), "renderer_sha256": hashlib.sha256(renderer_path.read_bytes()).hexdigest(),
        "action_space": "unchanged_canonical_absolute_qpos14", "fps": info["fps"],
        "event_position_frame": "tcp",
        "paired_fields": ["action", "observation.state", "prompt", "both_wrist_images", "all_indices"],
    }
    write_jsonl(output / "episodes_manifest.jsonl", episode_receipts)
    write_json(output / "BUILD_COMPLETE.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, default=Path(__file__).resolve().parents[1] / "inference/visual_guidance.py")
    parser.add_argument("--limit-per-source", type=int)
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    print(json.dumps(build(args.manifest, args.output, args.renderer, args.limit_per_source), indent=2))


if __name__ == "__main__":
    main()
