"""Project demonstration gripper-event positions into the current head image.

GR00T 2 Appendix G.2 supplies the event-pair semantics. RoboTwin's recorded
world-frame EEF pose is converted to the recorded robot's gripper-center TCP;
OpenCV world-to-camera calibration supplies the projection geometry. No action
conversion is performed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GraspRelease:
    arm: str
    grasp_frame: int
    release_frame: int
    grasp_world: tuple[float, float, float]
    release_world: tuple[float, float, float]

    def record(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "grasp_frame": self.grasp_frame,
            "release_frame": self.release_frame,
            "grasp_world": list(self.grasp_world),
            "release_world": list(self.release_world),
            "position_frame": "tcp",
        }


def eef_to_tcp(endpose: np.ndarray, translation_local_m: list[float]) -> np.ndarray:
    """Convert RoboTwin recorded [xyz, qw,qx,qy,qz] EEF poses to TCP poses.

    RoboTwin robot.py:get_*_ee_pose/get_*_tcp_pose/_trans_endpose use the same
    rotation, but EEF subtracts 0.12 m from the local-x gripper displacement.
    The caller supplies that sourced offset explicitly through the manifest.
    """
    pose = np.asarray(endpose, dtype=np.float64)
    offset = np.asarray(translation_local_m, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] != 7 or offset.shape != (3,):
        raise ValueError(f"Invalid EEF pose/offset shapes: {pose.shape}, {offset.shape}")
    norm = np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    if not np.isfinite(pose).all() or not np.isfinite(offset).all() or np.any(norm < 1e-12):
        raise ValueError("Invalid recorded EEF pose or TCP offset")
    quat = pose[:, 3:] / norm
    qvec = quat[:, 1:]
    first_cross = np.cross(qvec, offset)
    rotated_offset = offset + 2 * (quat[:, :1] * first_cross + np.cross(qvec, first_cross))
    tcp = pose.copy()
    tcp[:, :3] += rotated_offset
    return tcp


def detect_grasp_release(
    arm: str,
    gripper: np.ndarray,
    endpose: np.ndarray,
    *,
    closed_threshold: float,
) -> list[GraspRelease]:
    """Pair normalized open-to-closed and closed-to-open recorded transitions.

    ``closed_threshold`` is an explicit dataset conversion setting: the paper
    describes gripper events but does not prescribe a RoboTwin threshold.
    Event poses are demonstration TCP poses, converted using the robot source.
    """
    grip = np.asarray(gripper, dtype=np.float64).reshape(-1)
    pose = np.asarray(endpose, dtype=np.float64)
    if arm not in ("left", "right") or pose.shape != (len(grip), 7):
        raise ValueError(f"Invalid {arm} TCP/gripper arrays: {pose.shape}, {grip.shape}")
    if not np.isfinite(grip).all() or not np.isfinite(pose).all():
        raise ValueError("Nonfinite recorded gripper or TCP position")
    closed = grip <= closed_threshold
    closes = np.flatnonzero(~closed[:-1] & closed[1:]) + 1
    opens = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
    pairs: list[GraspRelease] = []
    for start in closes:
        following = opens[opens > start]
        if not len(following):
            raise ValueError(f"{arm} grasp at frame {start} has no recorded release")
        end = int(following[0])
        pairs.append(GraspRelease(
            arm=arm,
            grasp_frame=int(start),
            release_frame=end,
            grasp_world=tuple(float(x) for x in pose[start, :3]),
            release_world=tuple(float(x) for x in pose[end, :3]),
        ))
    return pairs


def select_event_pair(pairs: list[GraspRelease], native_frame: int) -> GraspRelease | None:
    """Before grasp use next pair; while held retain that grasp and next release.

    After the final release there is no remaining grasp/place directive.
    ``native_frame`` is a frame index in the recorded native demonstration.
    """
    for pair in pairs:
        if native_frame <= pair.release_frame:
            return pair
    return None


def project_world_to_image(
    xyz: tuple[float, float, float] | np.ndarray,
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
    image_shape: tuple[int, ...],
) -> list[float]:
    """Project with verified OpenCV world-to-camera extrinsics, in (u,v)."""
    point = np.asarray([*xyz, 1.0], dtype=np.float64)
    intrinsic = np.asarray(intrinsic_cv, dtype=np.float64)
    extrinsic = np.asarray(extrinsic_cv, dtype=np.float64)
    if intrinsic.shape != (3, 3) or extrinsic.shape not in ((3, 4), (4, 4)):
        raise ValueError(f"Unexpected calibration shapes {intrinsic.shape}, {extrinsic.shape}")
    camera_xyz = (extrinsic @ point)[:3]
    if not np.isfinite(camera_xyz).all() or camera_xyz[2] <= 0:
        raise ValueError(f"Event point is behind camera: {camera_xyz.tolist()}")
    pixel = intrinsic @ camera_xyz
    uv = pixel[:2] / pixel[2]
    height, width = image_shape[:2]
    if not np.isfinite(uv).all() or not (0 <= uv[0] < width and 0 <= uv[1] < height):
        raise ValueError(f"Event point projects outside {width}x{height}: {uv.tolist()}")
    return [float(uv[0]), float(uv[1])]


def frame_guidance(
    pair: GraspRelease | None,
    *,
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
    image_shape: tuple[int, ...],
    frame_id: str,
) -> dict[str, Any] | None:
    if pair is None:
        return None
    return {
        "arm": pair.arm,
        "grasp": project_world_to_image(pair.grasp_world, intrinsic_cv, extrinsic_cv, image_shape),
        "release": project_world_to_image(pair.release_world, intrinsic_cv, extrinsic_cv, image_shape),
        "frame_id": frame_id,
    }
