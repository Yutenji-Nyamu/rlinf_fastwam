"""Generalize the accepted native alignment to both arms and non-release tasks."""
from __future__ import annotations
import io
import json
from pathlib import Path
import zipfile
import h5py
import numpy as np
from PIL import Image
from relabel_g2 import eef_to_tcp


def load_native(source: dict, episode: int, canonical_state: np.ndarray, canonical_action: np.ndarray) -> dict:
    if source.get('native_format') == 'recorded_npz':
        path=Path(source['native_root'])/f'episode_{episode:06d}.npz'
        with np.load(path,allow_pickle=False) as saved:
            state=saved['state'];action=saved['action']
            if not np.array_equal(state,canonical_state) or not np.array_equal(action,canonical_action):
                raise ValueError(f'Recorded pre-action state/action mismatch: {path}')
            arms={arm:dict(gripper=saved[f'{arm}_gripper'],tcp=saved[f'{arm}_tcp']) for arm in ('left','right')}
            intrinsic=saved['intrinsic'];extrinsic=saved['extrinsic']
            scene_points=[json.loads(str(v)) for v in saved['scene_points_json']] if 'scene_points_json' in saved else []
        events=[]
        for arm,arrays in arms.items():
            closed=arrays['gripper']<=source['gripper_closed_threshold']
            for frame in np.flatnonzero(closed[1:]!=closed[:-1])+1:
                events.append(dict(arm=arm,native_frame=int(frame),kind='close' if closed[frame] else 'open',
                                   tcp_world=arrays['tcp'][frame,:3].tolist()))
        return dict(path=str(path),indices=np.arange(len(state)),intrinsic=intrinsic,extrinsic=extrinsic,
                    arms=arms,events=sorted(events,key=lambda e:(e['native_frame'],e['arm'])),state_alignment_max_error=0.,scene_points=scene_points)
    member = source["native_file_template"].format(episode_index=episode)
    with zipfile.ZipFile(source["native_archive"]) as archive:
        native_input = io.BytesIO(archive.read(member))
    keys = source["native_keys"]
    with h5py.File(native_input, "r") as h5:
        joints = np.asarray(h5[keys["joint_vector"]], dtype=np.float32)
        intrinsic = np.asarray(h5[keys["intrinsic_cv"]], dtype=np.float64)
        extrinsic = np.asarray(h5[keys["extrinsic_cv"]], dtype=np.float64)
        with Image.open(io.BytesIO(np.asarray(h5[keys["head_rgb"]][0]).tobytes())) as image:
            width, height = image.size
        arms = {arm: {"gripper": np.asarray(h5[keys[f"{arm}_gripper"]]).reshape(-1),
                      "tcp": eef_to_tcp(np.asarray(h5[keys[f"{arm}_endpose"]]),
                                         source["event_position"]["translation_from_recorded_eef_local_m"])}
                for arm in ("left", "right")}
    alignment = source["frame_alignment"]
    indices = alignment["start"] + np.arange(len(canonical_state), dtype=np.int64) * alignment["stride"]
    action_indices = indices + alignment["action_offset"]
    if not len(indices) or action_indices[-1] >= len(joints):
        raise ValueError(f"Native frame alignment exceeds {source['name']}:{episode}")
    error = float(np.max(np.abs(joints[indices] - canonical_state)))
    if not np.allclose(joints[indices], canonical_state, atol=1e-6, rtol=0):
        raise ValueError(f"Canonical/native state mismatch {source['name']}:{episode}: {error}")
    if not np.allclose(joints[action_indices], canonical_action, atol=1e-6, rtol=0):
        raise ValueError(f"Canonical/native action mismatch {source['name']}:{episode}")
    target_width, target_height = source["canonical_image_size_wh"]
    intrinsic[..., 0, :] *= target_width / width
    intrinsic[..., 1, :] *= target_height / height
    events = []
    for arm, arrays in arms.items():
        closed = arrays["gripper"] <= source["gripper_closed_threshold"]
        for frame in np.flatnonzero(closed[1:] != closed[:-1]) + 1:
            events.append({"arm": arm, "native_frame": int(frame),
                           "kind": "close" if closed[frame] else "open",
                           "tcp_world": arrays["tcp"][frame, :3].tolist()})
    events.sort(key=lambda event: (event["native_frame"], event["arm"]))
    return {"path": f"{source['native_archive']}::{member}", "indices": indices,
            "intrinsic": intrinsic, "extrinsic": extrinsic, "arms": arms,
            "events": events, "state_alignment_max_error": error}


def complete_pairs(native: dict) -> list[dict]:
    """Candidates, not contact ground truth; unmatched closes remain in events."""
    pairs = []
    for arm in ("left", "right"):
        events = [event for event in native["events"] if event["arm"] == arm]
        for index, event in enumerate(events[:-1]):
            following = events[index + 1]
            if event["kind"] == "close" and following["kind"] == "open":
                pairs.append({"arm": arm, "grasp_frame": event["native_frame"],
                              "release_frame": following["native_frame"]})
    return sorted(pairs, key=lambda pair: pair["grasp_frame"])


def project_path(points: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray, image_shape, *, keep_outside=False) -> list:
    xyz = np.column_stack((points, np.ones(len(points)))) @ extrinsic[:3, :].T
    pixels = xyz @ intrinsic.T
    valid = np.isfinite(pixels).all(axis=1) & (xyz[:, 2] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = pixels[:, :2] / pixels[:, 2:3]
    height, width = image_shape[:2]
    if not keep_outside:
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return [point.tolist() if okay else None for point, okay in zip(uv, valid)]
