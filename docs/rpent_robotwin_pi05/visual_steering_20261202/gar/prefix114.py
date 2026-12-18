"""Sparse drawer prefix. One-time initialization at process startup, no policy model."""
import numpy as np
from drawer_tools import functions
from right_open import right_open as original_open
from grasp108 import reach as original_reach


def sparse_open(robot, center_x, ref_center_x, reference, k=3):
    """139 right-side steps. k=2/3 is the number of commanded poses.
    'derived' generates three poses from just the grip. None is the dense control.
    """
    if k is None:
        return original_open(robot, center_x, ref_center_x, reference)
    if k not in (2, 3, 'derived'):
        raise ValueError("k must be 2, 3, 'derived' or None")
    fk, solve = functions(robot)
    def goal(t):
        q = np.asarray(reference[53 + (65 if k == 'derived' else t)][7:13], float)
        target = fk('right', q)
        target[0] += center_x - ref_center_x
        if k == 'derived':
            from scipy.spatial.transform import Rotation
            if t == 52:
                target[:3] -= .05 * Rotation.from_quat(np.roll(target[3:], -1)).as_matrix()[:, 0]
            elif t == 131:
                target[1] -= .16
        v = solve('right', target, q)
        if np.linalg.norm(fk('right', v)[:3] - target[:3]) > .001:
            raise ValueError('unreachable handle')
        return v
    grip, end = goal(65), goal(131)
    knots = [(0, np.zeros(6))]
    if k != 2:
        knots.append((52, goal(52)))
    knots.extend([(65, grip), (88, grip), (131, end), (139, end)])
    right = np.empty((139, 7))
    for (i, start), (j, stop) in zip(knots, knots[1:]):
        t = np.arange(1, j-i+1)[:, None] / (j-i)
        right[i:j, :6] = start + (stop-start)*t*t*(3-2*t)
    right[:, 6] = np.interp(np.arange(1, 140), [67, 81], [1., 0.])
    return right


def direct_reach(robot, initial, target, arm_hint):
    """Two distinct goals. Keep the same IK branch, closure and lift as the three-goal control."""
    left = list(original_reach(robot, initial, target, arm_hint))
    grip = left[49][:6].copy()
    for i in range(49):
        t = (i+1)/49
        left[i][:6] = initial[:6] + (grip-initial[:6])*t*t*(3-2*t)
    yield from left


def install(chain, k=3, left=3):
    """Use chain109.episode unchanged in a dedicated replay process."""
    chain.right_open = lambda *args: sparse_open(*args, k=k)
    chain.reach = {2: direct_reach, 3: original_reach}[left]


if __name__ == '__main__':
    import sys
    import chain109
    from chain110 import Carry, grasp_pose
    right = {'2': 2, '3': 3, 'dense': None, 'derived': 'derived'}[sys.argv.pop(1)]
    install(chain109, right, int(sys.argv.pop(1)))
    chain109.main(grasp_pose, Carry)
