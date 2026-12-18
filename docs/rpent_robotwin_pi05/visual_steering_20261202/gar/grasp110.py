"""Use the same pose generator for a fresh grasp and a valid tabletop retry.
Camera, image region and the gripper mask must still match the calibration.
"""
import numpy as np
from vision109 import (dark_contact, tile_contact, short_axis, silhouette,
                       tabletop_points, tcp_pose)


def grasp_pose(head, camera, finder, finger_travel=.04424):
    special = dark_contact(head, camera, finder)
    if special is None:
        special = tile_contact(head, camera)
    if special is not None:
        return tcp_pose(*special)
    center = finder.locate(head, camera)
    points = tabletop_points(silhouette(head, finder), camera)
    angle = short_axis(points)
    # Width about the proposed grasp center, not just max minus min of visible pixels.
    a = np.deg2rad(angle)
    axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    lo, hi = np.percentile((points - center) @ axes, [1, 99], axis=0)
    along, across = np.maximum(-lo, hi)
    if across < along and across < finger_travel:
        angle += 90
    return tcp_pose(center, .759, angle)
