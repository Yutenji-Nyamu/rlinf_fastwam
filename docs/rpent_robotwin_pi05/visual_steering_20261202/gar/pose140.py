"""Align planner119 left wrist on a clean reset. No scene ID or object ground truth."""
import numpy as np

from planner119 import calibration
from vision109 import silhouette, tabletop_points


def turns(left, head, camera, pick, instruction):
    """Two equivalent finger directions, or four if the other axis also fits."""
    tip = left.fk(pick)
    yaw = np.rad2deg(2 * np.arctan2(tip[6], tip[3]))
    yaw = (yaw + 180.) % 360 - 180.
    _, finder = calibration()
    points = tabletop_points(silhouette(head, finder), camera)
    rad = np.deg2rad(yaw)
    # Measured about the actual grasp center. The long side cannot be squeezed
    # just because the narrow side fits. A cube is symmetric on the tabletop.
    support = (points - tip[:2]) @ np.array([np.cos(rad), np.sin(rad)])
    across = max(abs(np.percentile(support, [1, 99])))
    quarter_turn = 'cube' in instruction.lower() or across < .04424
    return yaw, (0, -180, 180, -90, 90) if quarter_turn else (0, -180, 180)


def align(left, head, camera, candidates, free=None, *, instruction=''):
    """Return new pose anchors; positive turns increase q6 and decrease TCP yaw.

    The optional free [50,14] is an autonomous proposal from this same reset.
    Only its wrist near contact participates in ranking. Neither the object's
    name from the simulator nor previous evaluations are used.
    """
    pick = candidates['pick']
    if pick is None:
        return candidates
    yaw, options = turns(left, head, camera, pick, instruction)
    def cost(delta):
        # Base_Task.choose_grasp_pose prefers top_down_little_right for the left hand.
        geometric = abs(yaw - delta - 60.)
        if free is None:
            return geometric
        reference = float(np.median(np.asarray(free)[44:50, 5]))
        return abs(np.rad2deg(pick[5] - reference) + delta) + .5 * geometric

    affected = ('approach', 'pick', 'lift')
    feasible = [d for d in options if all(
        candidates[key] is None or left.lo[5] <= candidates[key][5] + np.deg2rad(d) <= left.hi[5]
        for key in affected)]
    delta = min(feasible, key=cost)
    if delta == 0:
        return candidates
    new = candidates.copy()
    for key in affected:
        if candidates[key] is not None:
            q = np.asarray(candidates[key], dtype=float).copy()
            q[5] += np.deg2rad(delta)
            new[key] = q
    return new


def check_proposal(block, delta_deg, slots=(31, 49)):
    """Accept a change only if both anchors together reduce worst local jump.

    block is the already generated 50-action guided proposal, before execution.
    Adapt slots if the timing changes. Check again after any new sampling.
    """
    a = np.asarray(block)
    idx = np.asarray(slots, dtype=int) - 1
    if min(idx) < 1 or max(idx) + 1 >= len(a):
        return False
    wrist = np.rad2deg(a[:, 5])
    adjacent = wrist[idx[:, None] + np.array([-1, 1])]
    error = wrist[idx, None] - adjacent
    return bool(np.max(np.abs(error + delta_deg)) < np.max(np.abs(error)))
