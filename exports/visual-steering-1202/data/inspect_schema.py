"""Read one real A2B episode per side and its conversion provenance; CPU only."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np
import pyarrow.parquet as pq

BASE = Path("/data/chenyiteng/datasets/robotwin2")
REV = "9dc9299c163db059931898a9f0852098a61155a1"
NATIVE = Path("/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support")


def array_summary(array):
    array = np.asarray(array)
    result = {"shape": list(array.shape), "dtype": str(array.dtype)}
    if array.size and np.issubdtype(array.dtype, np.number):
        result.update(min=float(array.min()), max=float(array.max()))
        if array.ndim:
            result.update(head=array[:3].tolist(), tail=array[-3:].tolist())
        else:
            result["value"] = array.item()
    return result


def hdf5_schema(path, payload=None):
    result = {"path": str(path), "datasets": {}, "samples": {}}
    with h5py.File(path if payload is None else io.BytesIO(payload), "r") as h5:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                result["datasets"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
                allowed = any(k in name.lower() for k in (
                    "endpose", "gripper", "intrinsic", "extrinsic", "cam2world", "joint_action", "qpos", "joint_states"))
                allowed = allowed or name in ("action", "actions", "state")
                if allowed and obj.size < 100000:
                    values = np.asarray(obj)
                    result["samples"][name] = array_summary(values)
                    if "gripper" in name and values.size < 1000:
                        result["samples"][name]["all"] = values.tolist()
        h5.visititems(visit)
        result["attributes"] = {k: str(v) for k, v in h5.attrs.items()}
    return result


def excerpts(path, names):
    text = path.read_text()
    lines = text.splitlines()
    tree = ast.parse(text)
    return {node.name: "\n".join(f"{i+1}: {lines[i]}" for i in range(node.lineno - 1, node.end_lineno))
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names}


output = {"datasets": {}, "source": {}, "converter_candidates": []}
for side in ("left", "right"):
    canonical = BASE / "canonical" / f"place-a2b-{side}-aloha-clean50-20261023"
    item = {"canonical": str(canonical)}
    for filename in ("prepared.json", "meta/info.json"):
        if (canonical / filename).exists():
            item[filename] = json.loads((canonical / filename).read_text())
    for filename in ("meta/episodes.jsonl", "meta/tasks.jsonl", "meta/episodes_stats.jsonl"):
        if (canonical / filename).exists():
            item[filename] = [json.loads(x) for x in (canonical / filename).read_text().splitlines()[:2]]
    parquet = sorted((canonical / "data").glob("*/*.parquet"))[0]
    table = pq.read_table(parquet)
    item["parquet"] = {"path": str(parquet), "schema": str(table.schema), "rows": len(table)}
    for key in ("action", "observation.state", "frame_index", "task_index"):
        item["parquet"][key] = array_summary(np.asarray(table[key].to_pylist()))
    head = table["observation.images.cam_high"][0].as_py()
    item["parquet"]["head_image_storage"] = {
        "keys": list(head), "bytes_length": None if head.get("bytes") is None else len(head["bytes"]),
        "path": head.get("path"),
    }
    for group in ("raw", "intermediate"):
        root = BASE / group / REV / f"place_a2b_{side}"
        files = sorted(root.rglob("*.hdf5"))
        item[group] = {"root": str(root), "count": len(files), "first_files": [str(p) for p in files[:3]],
                       "exists": root.exists(), "is_symlink": root.is_symlink(),
                       "children": [str(p) for p in root.iterdir()] if root.exists() else []}
        if files:
            item[group]["first_schema"] = hdf5_schema(files[0])
    # Compare the recorded native joint vector against canonical state/action
    # at matching indices and one-frame offsets; this only reads small arrays.
    raw = item["raw"].get("first_schema", {})
    if raw:
        with h5py.File(raw["path"], "r") as h5:
            if "joint_action/vector" in h5:
                native = np.asarray(h5["joint_action/vector"], dtype=np.float32)
                alignment = {}
                for key in ("observation.state", "action"):
                    canonical_array = np.asarray(table[key].to_pylist(), dtype=np.float32)
                    for offset in (0, 1):
                        rows = min(len(canonical_array), len(native) - offset)
                        if rows > 0:
                            alignment[f"{key}:native_offset{offset}"] = {
                                "compared_frames": rows,
                                "max_abs_error": float(np.abs(canonical_array[:rows] - native[offset:offset+rows]).max()),
                            }
                item["alignment"] = alignment
    output["datasets"][side] = item
    archive = Path(item.get("prepared.json", {}).get("archive", "MISSING"))
    item["archive"] = {"path": str(archive), "exists": archive.exists(), "is_symlink": archive.is_symlink()}
    if archive.exists():
        with zipfile.ZipFile(archive) as package:
            members = [name for name in package.namelist() if name.endswith(".hdf5")]
            item["archive"].update(hdf5_count=len(members), first_members=members[:3])
            if members:
                member = sorted(members, key=lambda name: (len(name), name))[0]
                payload = package.read(member)
                item["archive"]["first_schema"] = hdf5_schema(member, payload)
                with h5py.File(io.BytesIO(payload), "r") as h5:
                    if "joint_action/vector" in h5:
                        native = np.asarray(h5["joint_action/vector"], dtype=np.float32)
                        item["archive"]["alignment"] = {}
                        for key in ("observation.state", "action"):
                            canonical_array = np.asarray(table[key].to_pylist(), dtype=np.float32)
                            for offset in (0, 1):
                                rows = min(len(canonical_array), len(native) - offset)
                                item["archive"]["alignment"][f"{key}:native_offset{offset}"] = {
                                    "compared_frames": rows,
                                    "max_abs_error": float(np.abs(canonical_array[:rows] - native[offset:offset+rows]).max()),
                                }

for path, names in (
    (NATIVE / "envs/camera.py", {"get_config", "get_rgb"}),
    (NATIVE / "envs/_base_task.py", {"get_arm_pose", "get_obs", "_take_picture"}),
):
    if path.exists():
        output["source"][str(path)] = excerpts(path, names)
output["camera_paths"] = [str(path) for path in (NATIVE / "envs").glob("*camera*")]
for path in (NATIVE / "envs/camera").glob("*.py"):
    found = excerpts(path, {"get_config", "get_rgb"})
    if found:
        output["source"][str(path)] = found

tooling = BASE / "tooling" / "RoboTwin-c3ddfa8b97d5519efa828b075999bd0006778e5e" / "policy/pi0"
for root in (tooling, NATIVE / "policy/pi0"):
    if root.exists():
        for path in root.rglob("*.py"):
            if any(part in {".venv", "site-packages", "__pycache__"} for part in path.parts):
                continue
            content = path.read_text(errors="replace")
            if "h5py" in content and ("joint_action" in content or "observations/qpos" in content):
                output["converter_candidates"].append(str(path))
                if len(content) < 25000:
                    output["source"][str(path)] = content
print(json.dumps(output, ensure_ascii=False))
