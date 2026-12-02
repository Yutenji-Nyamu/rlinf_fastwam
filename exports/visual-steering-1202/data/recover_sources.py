"""Reuse or restore the two pinned native archives needed for event labels."""
from __future__ import annotations

import concurrent.futures
import io
import json
import os
from pathlib import Path
import zipfile

import h5py

BASE = Path("/data/chenyiteng/datasets/robotwin2")
OUTPUT = Path("/data/chenyiteng/datasets/visual-steering-20261202")
REV = "9dc9299c163db059931898a9f0852098a61155a1"
REPO = "TianxingChen/RoboTwin2.0"
KEYS = {
    "joint_vector": "joint_action/vector",
    "intrinsic_cv": "observation/head_camera/intrinsic_cv",
    "extrinsic_cv": "observation/head_camera/extrinsic_cv",
    "head_rgb": "observation/head_camera/rgb",
    "left_endpose": "endpose/left_endpose",
    "right_endpose": "endpose/right_endpose",
    "left_gripper": "endpose/left_gripper",
    "right_gripper": "endpose/right_gripper",
}


def restore(side: str) -> dict:
    task = f"place_a2b_{side}"
    filename = f"dataset/{task}/aloha-agilex_clean_50.zip"
    existing = BASE / "source" / REV / filename
    restored = OUTPUT / "source" / REV / filename
    if existing.is_file():
        archive_path, origin = existing, "existing_pinned_source"
    elif restored.is_file():
        archive_path, origin = restored, "reused_restored_pinned_source"
    else:
        from huggingface_hub import hf_hub_download
        print(json.dumps({"event": "download_start", "task": task, "revision": REV}), flush=True)
        archive_path = Path(hf_hub_download(
            repo_id=REPO, repo_type="dataset", revision=REV,
            filename=filename, local_dir=str(OUTPUT / "source" / REV)))
        origin = "restored_pinned_source"
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.endswith("/data/episode0.hdf5")]
        if len(members) != 1:
            raise ValueError(f"Expected one native episode0 member: {archive_path}, {members}")
        template = members[0].replace("episode0.hdf5", "episode{episode_index}.hdf5")
        missing = [i for i in range(50) if template.format(episode_index=i) not in archive.namelist()]
        if missing:
            raise ValueError(f"Missing native episodes {missing}: {archive_path}")
        with h5py.File(io.BytesIO(archive.read(members[0])), "r") as h5:
            absent = [key for key in KEYS.values() if key not in h5]
            if absent:
                raise ValueError(f"Native event/calibration fields absent: {absent}")
            schema = {key: {"shape": list(h5[path].shape), "dtype": str(h5[path].dtype)} for key, path in KEYS.items()}
    result = {
        "name": task,
        "canonical_root": str(BASE / "canonical" / f"place-a2b-{side}-aloha-clean50-20261023"),
        "native_archive": str(archive_path), "native_file_template": template,
        "native_keys": KEYS,
        "frame_alignment": {"start": 0, "stride": 1, "action_offset": 1},
        "canonical_image_size_wh": [640, 480], "gripper_closed_threshold": 0.5,
        "event_position": {
            "frame": "tcp", "recorded_quaternion_order": "wxyz",
            "translation_from_recorded_eef_local_m": [0.12, 0.0, 0.0],
            "basis": "get_*_ee_pose uses is_endpose=False; get_*_tcp_pose True; _trans_endpose subtracts 0.12 only for EEF",
            "source": "/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support/envs/robot/robot.py:591-637",
            "source_verified": "2026-12-02; local evidence data/robot_current.py",
        },
        "provenance": {"repo_id": REPO, "revision": REV, "filename": filename,
                       "origin": origin, "archive_bytes": archive_path.stat().st_size,
                       "native_episode0_schema": schema},
    }
    print(json.dumps({"event": "source_ready", "task": task, "archive": str(archive_path), "schema": schema}), flush=True)
    return result


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        sources = list(executor.map(restore, ("left", "right")))
    manifest = {
        "format": "visual-steering-g2-pair-v2-tcp",
        "paper_event_semantics": "GR00T 2 Appendix G.2: next grasp/release, retain prior grasp while holding",
        "gripper_threshold_basis": "Normalized RoboTwin gripper 0=closed, 1=open; explicit midpoint event boundary",
        "alignment_basis": "Pinned RoboTwin pi0/scripts/process_data.py retains native t as state/image and native t+1 as action",
        "sources": sources,
    }
    destination = OUTPUT / "source_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"event": "MANIFEST_READY", "manifest": str(destination)}), flush=True)


if __name__ == "__main__":
    main()
