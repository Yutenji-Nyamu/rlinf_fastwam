"""Restore pinned RoboTwin50 native archives; no simulator or GPU use.

Reuse the accepted A2B manifest fields and archives. Native/canonical alignment
is checked by robotwin50_build.py, including the adjust_bottle alias candidate.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import io
import json
import os
from pathlib import Path
import zipfile
import h5py
from recover_sources import KEYS, REV, REPO


def restore(row: dict, output: Path, reuse_roots: list[Path]) -> dict:
    filename = row["archive"]["path"]
    candidates = [root / REV / filename for root in reuse_roots]
    candidates.append(output / REV / filename)
    archive_path = next((path for path in candidates if path.is_file()), None)
    if archive_path is None:
        from huggingface_hub import hf_hub_download
        print(json.dumps({"event": "download_start", "task": row["task"]}), flush=True)
        archive_path = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REV,
                                          filename=filename, local_dir=str(output / REV)))
    if archive_path.stat().st_size != row["archive"]["bytes"]:
        raise ValueError(f"Pinned archive size mismatch: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        matches = [name for name in names if name.endswith("/data/episode0.hdf5")]
        if len(matches) != 1:
            raise ValueError(f"Expected one native episode0: {archive_path}: {matches}")
        template = matches[0].replace("episode0.hdf5", "episode{episode_index}.hdf5")
        if any(template.format(episode_index=i) not in names for i in range(50)):
            raise ValueError(f"Native archive lacks 50 episodes: {archive_path}")
        with h5py.File(io.BytesIO(archive.read(matches[0])), "r") as h5:
            absent = [path for path in KEYS.values() if path not in h5]
            if absent:
                raise ValueError(f"Native geometry fields absent: {archive_path}: {absent}")
            schema = {key: {"shape": list(h5[path].shape), "dtype": str(h5[path].dtype)} for key, path in KEYS.items()}
    canonical = row["canonical"]
    if len(canonical) > 1:
        raise ValueError(f"Ambiguous canonical mapping: {row['task']}")
    canonical_root = canonical[0]["root"] if canonical else row["canonical_alias_candidate"]
    if not canonical_root:
        raise ValueError(f"No canonical candidate: {row['task']}")
    result = {
        "name": row["task"], "family": row["family"], "source_guided_plan": row["source_guided_plan"],
        "source_url": row["source_url"], "source_sha256": row["source_sha256"],
        "canonical_root": canonical_root, "canonical_alias_requires_alignment": not bool(canonical),
        "native_archive": str(archive_path), "native_file_template": template, "native_keys": copy.deepcopy(KEYS),
        "frame_alignment": {"start": 0, "stride": 1, "action_offset": 1},
        "canonical_image_size_wh": [640, 480], "gripper_closed_threshold": 0.5,
        "event_position": {"frame": "tcp", "recorded_quaternion_order": "wxyz",
                           "translation_from_recorded_eef_local_m": [0.12, 0.0, 0.0],
                           "source": "RoboTwin robot.py:get_*_ee_pose/get_*_tcp_pose/_trans_endpose; accepted A2B conversion"},
        "provenance": {"repo_id": REPO, "revision": REV, "filename": filename,
                       "archive_bytes": archive_path.stat().st_size, "expected_lfs_sha256": row["archive"]["lfs"]["oid"],
                       "native_episode0_schema": schema},
    }
    print(json.dumps({"event": "source_ready", "task": row["task"], "archive": str(archive_path)}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path("/data2/chenyiteng/visual-steering-20261203/robotwin50/source"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse-source-root", type=Path, action="append", default=[
        Path("/data/chenyiteng/datasets/robotwin2/source"),
        Path("/data/chenyiteng/datasets/visual-steering-20261202/source")])
    args = parser.parse_args()
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    rows = coverage["tasks"]
    if args.tasks:
        unknown = set(args.tasks) - {row["task"] for row in rows}
        if unknown:
            parser.error(f"Unknown tasks: {unknown}")
        rows = [row for row in rows if row["task"] in args.tasks]
    # Provide the exact alias proof and a multi-step sample first during the
    # same full restore job; preserve deterministic manifest task order below.
    priority = {"adjust_bottle": 0, "stack_blocks_two": 1, "place_a2b_left": 2}
    scheduled = sorted(rows, key=lambda row: (priority.get(row["task"], 3), row["task"]))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    result = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(restore, row, args.source_root, args.reuse_source_root): row["task"] for row in scheduled}
        for future in concurrent.futures.as_completed(futures):
            source = future.result()
            result[source["name"]] = source
            partial = {"format": "robotwin50-native-sources-v1", "revision": REV,
                       "complete": len(result) == len(rows), "expected_tasks": [row["task"] for row in rows],
                       "sources": [result[row["task"]] for row in rows if row["task"] in result]}
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.manifest)
    print(json.dumps({"event": "MANIFEST_READY", "manifest": str(args.manifest), "tasks": len(result)}), flush=True)


if __name__ == "__main__":
    main()
