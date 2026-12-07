"""Reconcile a correction's grasp point with the block that the agent actually named."""
import cv2
import numpy as np


def named_source(uv, block):
    if uv is None or not block or not block.get("visible") or block.get("world_xyz") is None:
        return uv, "unverified"
    contour = np.asarray(block.get("contour_uv") or [], dtype=np.float32)
    centre = block.get("uv")
    if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3 or centre is None:
        return uv, "unverified"
    signed_distance = cv2.pointPolygonTest(contour, tuple(map(float, uv)), True)
    if signed_distance >= 0:
        return uv, "confirmed"
    # A partial silhouette may omit a legitimate grasp near the middle of an
    # occluded block. Reassign only a point separated by over half its visible span.
    half_span = float(np.ptp(contour, axis=0).max()) / 2
    if -signed_distance <= half_span:
        return uv, "boundary_ambiguous"
    if cv2.pointPolygonTest(contour, tuple(map(float, centre)), False) < 0:
        return uv, "unverified"
    return list(centre), "replaced_with_named_mask"
