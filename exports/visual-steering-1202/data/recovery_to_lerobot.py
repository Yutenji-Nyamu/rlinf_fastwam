"""Convert one successful teacher-only recovery export to LeRobot v2.1.

Use the existing canonical Arrow/schema contract and the three exported images
without resizing. Preserve original samples.jsonl; report only the numeric cast
needed by the canonical storage dtype. This writes a sample root, not formal
RoboTwin50 readiness or a new normalization asset.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from build_visual_pair import ImageStats, encoded_png, numeric_stats, read_jsonl, write_json, write_jsonl

IMAGE_KEYS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
VECTOR_KEYS = ("observation.state", "action")
INDEX_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def convert(source_root: Path, template_root: Path, output: Path, *, supervision="teacher_only", load_rgb=None) -> dict:
    episode = json.loads((source_root / "episode.json").read_text(encoding="utf-8"))
    samples_file = source_root / episode.get("samples", "samples.jsonl")
    samples = read_jsonl(samples_file)
    if supervision not in ("teacher_only", "policy_success") or episode.get("native_success") is not True or episode.get("supervision") != supervision:
        raise ValueError(f"Expected a native-success {supervision} export")
    if not samples or len(samples) != int(episode["frames"]):
        raise ValueError("Recovery episode frame count mismatch")
    phase = "teacher" if supervision == "teacher_only" else "policy"
    if any(row.get("phase") != phase for row in samples):
        raise ValueError(f"Expected actual {phase} actions throughout the export")
    if samples[-1]["episode_status_after_action"].get("eval_success") is not True:
        raise ValueError("Final recorded action must have native eval_success=true")
    if [int(row["frame_index"]) for row in samples] != list(range(len(samples))):
        raise ValueError("Recovery export frame indices must be contiguous from zero")
    if output.exists():
        raise FileExistsError(f"Choose a fresh sample destination: {output}")

    info = json.loads((template_root / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1":
        raise ValueError("Expected a canonical LeRobot v2.1 template")
    first_episode = int(read_jsonl(template_root / "meta/episodes.jsonl")[0]["episode_index"])
    template_parquet = template_root / info["data_path"].format(
        episode_chunk=first_episode // info["chunks_size"], episode_index=first_episode)
    schema = pq.read_schema(template_parquet)
    if set(schema.names) != set(IMAGE_KEYS + VECTOR_KEYS + INDEX_KEYS):
        raise ValueError(f"Unsupported canonical columns: {schema.names}")
    fps = info["fps"]
    if fps <= 0:
        raise ValueError("Canonical fps must be positive")
    frame_count = len(samples)
    columns = {}
    original_vectors = {}
    for key in VECTOR_KEYS:
        values = np.asarray([row[key] for row in samples], dtype=np.float64)
        if values.shape != (frame_count, 14) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite recorded QPOS14: {key}")
        original_vectors[key] = values
        columns[key] = values.tolist()

    tasks, task_indices = {}, []
    for sample in samples:
        text = sample["training_text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every recovery sample needs its recorded training_text")
        if text not in tasks:
            tasks[text] = len(tasks)
        task_indices.append(tasks[text])
    columns.update(timestamp=[frame / fps for frame in range(frame_count)],
                   frame_index=list(range(frame_count)), episode_index=[0] * frame_count,
                   index=list(range(frame_count)), task_index=task_indices)

    image_shapes, image_stats = {}, {}
    info = copy.deepcopy(info)
    for key in IMAGE_KEYS:
        if info["features"][key]["dtype"] != "image":
            raise ValueError(f"Expected embedded image feature: {key}")
        accumulator, encoded = ImageStats(), []
        for sample in samples:
            if load_rgb is None:
                with Image.open(source_root / sample[key]) as image:
                    if image.mode != "RGB":
                        raise ValueError(f"Expected actual RGB export: {sample[key]}")
                    rgb = np.asarray(image)
            else:
                rgb = load_rgb(sample,key)
                if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                    raise ValueError(f"Expected uint8 RGB: {key}")
            shape = [3, int(rgb.shape[0]), int(rgb.shape[1])]
            if key in image_shapes and image_shapes[key] != shape:
                raise ValueError(f"Image shape changes within the recovery episode: {key}")
            image_shapes[key] = shape
            encoded.append(encoded_png(rgb))
            accumulator.add(rgb)
        columns[key] = encoded
        image_stats[key] = accumulator.result()
        # Existing canonical convention is CHW metadata, while the stored PNG
        # decodes to HWC. Preserve actual dimensions, including 320x240 inputs.
        info["features"][key]["shape"] = image_shapes[key]

    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    cast_report = {}
    stats = dict(image_stats)
    for key in VECTOR_KEYS + INDEX_KEYS:
        field_type = schema.field(key).type
        value_type = field_type.value_type if pa.types.is_list(field_type) or pa.types.is_fixed_size_list(field_type) else field_type
        stored = np.asarray(table[key].to_pylist(), dtype=value_type.to_pandas_dtype())
        stats[key] = numeric_stats(stored)
        if key in original_vectors:
            cast_report[key] = {
                "arrow_type": str(schema.field(key).type),
                "max_abs_error": float(np.max(np.abs(stored.astype(np.float64) - original_vectors[key]))),
                "stored_sha256": hashlib.sha256(stored.tobytes()).hexdigest(),
            }

    relative_parquet = Path("data/chunk-000/episode_000000.parquet")
    (output / relative_parquet).parent.mkdir(parents=True)
    pq.write_table(table, output / relative_parquet)
    info.update(total_episodes=1, total_frames=frame_count, total_tasks=len(tasks), total_videos=0,
                total_chunks=1, chunks_size=1000, splits={"train": "0:1"},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    write_json(output / "meta/info.json", info)
    write_jsonl(output / "meta/episodes.jsonl", [{"episode_index": 0, "length": frame_count, "tasks": list(tasks)}])
    write_jsonl(output / "meta/episodes_stats.jsonl", [{"episode_index": 0, "stats": stats}])
    write_jsonl(output / "meta/tasks.jsonl", [{"task_index": index, "task": text} for text, index in tasks.items()])
    shutil.copyfile(samples_file, output / "samples.jsonl")
    shutil.copyfile(source_root / "episode.json", output / "episode.json")
    summary = {
        "format": ("recovery-teacher-only-lerobot-v2.1-sample" if phase=="teacher" else "size-policy-success-lerobot-v2.1"),
        "source_export": str(source_root.resolve()), "canonical_template": str(template_root.resolve()),
        "output": str(output.resolve()), "task_name": episode["task_name"], "native_success": True,
        "supervision": supervision, "episodes": 1, "frames": frame_count, "text_entries": len(tasks),
        "fps": fps, "image_shapes_chw": image_shapes, "numeric_cast": cast_report,
        "original_samples_sha256": hashlib.sha256(samples_file.read_bytes()).hexdigest(),
        "action_alignment": "recorded pre-action state/image paired with that executed action14",
        "language": "recorded training_text, no rewrite", "images": "actual RGB pixels, no resize",
        "normalization": "loader retains existing Sidney mean/std; no normalization asset generated",
        "ready_for_formal_training": False,
    }
    write_json(output / "SAMPLE_COMPLETE.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-export", type=Path, required=True)
    parser.add_argument("--canonical-template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.source_export, args.canonical_template, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
