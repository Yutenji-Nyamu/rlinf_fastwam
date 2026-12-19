"""Sparse feedback for put_object_cabinet. Produces targets, never executes actions.

The planner receives one native Episode and the observation at each 50-action
decision. Reference poses are fixed calibration constants, not a replay or a
seed lookup. TCP kinematics below never touch joint or simulation state.
"""
import base64
from functools import lru_cache
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from drawer_tools import give_targets, may_open, place_from_centers
from grasp110 import grasp_pose
from vision107 import DrawerRGB
from vision108 import ObjectRGB

# Identical to label114.draw_mask. Slot numbers are 1-based, channel offsets 0-based.
ORDER = ('pick', 'align', 'place', 'grab_end', 'close_end', 'release_end',
         'lift', 'pull', 'approach', 'front', 'grab_start', 'close_start', 'release_start')
OFFSET = {r: (7 if r in ('align', 'pull', 'front') else 13 if r.startswith('grab_')
              else 6 if '_' in r else 0) for r in ORDER}


def select(phase, budget, events):
    """(relative action number, role, original joint angle(s) or aperture)."""
    if budget not in range(5):
        raise ValueError("Expected one shared budget in 0..4")
    events = [(s, name, value) for s, name, value in events if 1 <= s <= 50 and value is not None]
    events.sort(key=lambda item: ORDER.index(item[1]))
    goals = []
    for slot, role, value in events[:budget]:
        offset = OFFSET[role]
        values = np.atleast_1d(np.asarray(value, dtype=float))
        width = 1 if offset in (6, 13) else 6
        if values.shape != (width,) or not np.isfinite(values).all():
            raise ValueError(f"Bad {role} target")
        goals.append(dict(role=role, slot=int(slot), offset=offset, values=values.tolist()))
    return dict(phase=phase, budget=int(budget), available=len(events), goals=goals)


@lru_cache(maxsize=1)
def calibration():
    # vision108.ObjectRGB.fit on the fixed 32 reset images used by chain109.
    # Quarter-intensity precision preserves the exact .75 quantile, losslessly.
    data = json.loads(Path(__file__).with_name("calibration119.json").read_bytes())
    raw = zlib.decompress(base64.b64decode(data["background"]))
    finder = ObjectRGB(np.frombuffer(raw, "<u2").reshape(128, 115, 3) / 4.)
    return data, finder


class Arm:
    """Forward kinematics without calling set_qpos on the live scene."""
    def __init__(self, robot, side):
        entity = getattr(robot, side + '_entity')
        joints = getattr(robot, side + '_arm_joints')
        names = [j.name for j in entity.get_active_joints()]
        ids = [names.index(j.name) for j in joints]
        self.q0 = np.asarray(entity.get_qpos(), float)[ids]
        self.lo, self.hi = np.asarray(entity.get_qlimits(), float)[ids].T
        frames = np.array([j.global_pose.to_transformation_matrix() for j in joints])
        self.anchors = frames[:, :3, 3].astype(float)
        self.axes = frames[:, :3, 0].astype(float)
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        tcp = np.asarray(getattr(robot, 'get_' + side + '_tcp_pose')())
        self.tip = np.eye(4)
        self.tip[:3, 3] = tcp[:3]
        self.tip[:3, :3] = Rotation.from_quat(np.roll(tcp[3:], -1)).as_matrix()

    def fk(self, q):
        rotations = Rotation.from_rotvec((q - self.q0)[:, None] * self.axes).as_matrix()
        transforms = np.repeat(np.eye(4)[None], 6, axis=0)
        transforms[:, :3, :3] = rotations
        transforms[:, :3, 3] = self.anchors - np.einsum('ijk,ik->ij', rotations, self.anchors)
        m = self.tip
        for node in transforms[::-1]:
            m = node @ m
        return np.r_[m[:3, 3], np.roll(Rotation.from_matrix(m[:3, :3]).as_quat(), 1)]

    def solve(self, pose, seed):
        goal = Rotation.from_quat(np.roll(pose[3:], -1))

        def error(q):
            tip = self.fk(q)
            r = Rotation.from_quat(np.roll(tip[3:], -1))
            return np.r_[tip[:3] - pose[:3], .15 * (r.inv() * goal).as_rotvec()]

        fit = least_squares(error, np.clip(seed, self.lo, self.hi),
                            bounds=(self.lo, self.hi), max_nfev=45)
        if np.linalg.norm(fit.fun[:3]) > .002 or np.linalg.norm(fit.fun[3:]) > .15 * np.deg2rad(.5):
            return None
        return fit.x


def anchors(left, right, camera, head):
    """Use grasp110's visual TCP and prefix114's three calibrated handle poses."""
    data, finder = calibration()
    grasp = grasp_pose(head, camera, finder)
    lift = grasp.copy()
    lift[2] += .12
    above = grasp.copy()
    above[2] += .10
    approach = left.solve(above, data['left'])
    pick = left.solve(grasp, data['left'] if approach is None else approach)
    drawer = DrawerRGB(head, camera, data['cal'])
    shift = drawer.initial[0] - data['ref_x']
    handle = []
    for fixed in data['right']:
        tip = right.fk(np.asarray(fixed))
        tip[0] += shift
        handle.append(right.solve(tip, fixed))
    return dict(approach=approach, pick=pick, lift=left.solve(lift, data['left'] if pick is None else pick),
                front=handle[0], align=handle[1], pull=handle[2])


def prefix(step, points, state):
    # 64 actions to close left, then 139 to open. In the expert order
    # the left lift is deferred until the drawer has actually moved.
    if step < 64:
        events = [(31, 'approach', points['approach']), (49, 'pick', points['pick']),
                  (49, 'close_start', 1.), (64, 'close_end', 0.)]
        phase = 'grasp'
    else:
        events = []
        phase = 'open'
    events += [(116, 'front', points['front']), (129, 'align', points['align']),
               (131, 'grab_start', 1.), (145, 'grab_end', 0.), (195, 'pull', points['pull'])]
    if points['pick'] is None:
        events = [e for e in events if not e[1].startswith('close_')]
    if points['align'] is None:
        events = [e for e in events if not e[1].startswith('grab_') and e[1] != 'pull']
    if step >= 100 and state['right_gripper'] < .5:
        # Never ask to approach or reopen the fingers around an already grasped handle.
        events = [e for e in events if e[1] not in ('front', 'align', 'grab_start')]
    return phase, [(t - step, role, value) for t, role, value in events]


def feedback(task, state):
    # Privileged geometric feedback, read only at transfer time.
    from cabinet_slots import touched
    return dict(xyz=centers(task), contacts=touched(task, [task.object, task.cabinet])(),
                left=np.array(state['left_tcp_pose']), right=np.array(state['right_tcp_pose']),
                grip=[state['left_gripper'], state['right_gripper']],
                L=np.array(task.robot.get_left_arm_real_jointState()[:6]))


def centers(task):
    return np.asarray([task.object.get_pose().p, task.cabinet.get_functional_point(0)[:3]])


def transfer(step, obs, origin, left, points):
    # No retrospective insertion of a release goal. A missed grasp or a closed
    # drawer leaves transfer to the model. No teacher takeover on these paths.
    obj, drawer = obs['xyz']
    if origin[1, 1] - drawer[1] < .125:
        return 'not_open', []
    if obs['contacts'][0, 0] != 3 or np.linalg.norm(obj - obs['left'][:3]) >= .10:
        return 'not_held', []
    if may_open(obs):
        if obs['grip'][0] > .1:
            return 'release', [(14, 'release_end', 1.)]
        return 'release', [(1, 'release_start', 0.), (15, 'release_end', 1.)]
    phase, targets = give_targets(obs, origin)
    if phase == 'lift':
        return 'lift', [(max(1, 227 - step) if step < 227 else 24, 'lift', points['lift'])]
    if phase != 'place':
        return phase, []
    # Solve the carried object center target. Clear/over are intermediate IK
    # hints, not additional semantic labels on the 7-pose training vocabulary.
    poses = place_from_centers(targets, obs, lambda side, q: left.fk(q))
    q = obs['L']
    for goal in poses:
        if goal.pose is not None:
            q = left.solve(np.asarray(goal.pose), q)
            if q is None:
                return 'unreachable', []
            due = goal.step
    return 'place', [(due, 'place', q)]


class Planner:
    def __init__(self, ep):
        self.ep = ep
        self.left = self.points = self.origin = None

    def plan(self, observation, budget):
        if budget == 0:
            return select('free', 0, [])
        step = self.ep.step
        state = observation['robot_state']
        if self.points is None:
            if step:
                return select('no_initial_plan', budget, [])
            robot = self.ep.task.robot
            self.left = Arm(robot, 'left')
            self.points = anchors(self.left, Arm(robot, 'right'), self.ep.meta,
                                  observation['views']['head']['rgb'])
            self.origin = centers(self.ep.task)
        if step < 200:
            phase, goals = prefix(step, self.points, state)
        else:
            obs = feedback(self.ep.task, state)
            try:
                phase, goals = transfer(step, obs, self.origin, self.left, self.points)
            except ValueError as e:
                if str(e) != 'point unreachable':
                    raise
                phase, goals = 'unreachable', []
        return select(phase, budget, goals)
