"""CPU-only privileged and RGB baselines for the left tabletop grasp.
Use the same 14-D joint targets as planner119. No teacher IDs or future actions.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from planner119 import Arm, calibration
from pose140 import align
from vision109 import tabletop_points, silhouette, tile_contact
from vision108 import crop


def _distance(q, t):
    # RoboTwin's angular distance is expressed in units of pi.
    return float(2 * np.arccos(np.clip(abs(q @ t) / (np.linalg.norm(q) * np.linalg.norm(t)), 0., 1.)) / np.pi)


def contacts(task):
    """Rank the asset's overhead contacts as in choose_grasp_pose, before cuRobo path search."""
    from robotwin.envs._base_task import GRASP_DIRECTION_DIC as rotations
    top = np.asarray(rotations['top_down_little_right'])
    side = np.asarray(rotations[task.robot.get_grasp_perfect_direction('left')])
    candidates = []
    for idx, matrix in task.object.iter_contact_points('matrix'):
        if matrix is None:
            continue
        orient = matrix[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        if orient[2, 0] > -.85:
            continue
        q = np.roll(Rotation.from_matrix(orient).as_quat(), 1)
        a, b = _distance(q, top), _distance(q, side)
        key = (0, a) if a < .15 else (1, b) if b < .15 else (2, .7*a + .3*b)
        candidates.append((key, idx, np.r_[matrix[:3, 3], q]))
    return sorted(candidates, key=lambda c: c[0])


def solve(left, tip, initial):
    """Approach 10 cm along tool axis, then close on contact, lift 15 cm in world +Z."""
    rot = Rotation.from_quat(np.roll(tip[3:], -1))
    pre, lift = tip.copy(), tip.copy()
    pre[:3] -= .10 * rot.as_matrix()[:, 0]
    lift[2] += .15
    targets = {}
    q = initial
    for name, goal in (('approach', pre), ('pick', tip), ('lift', lift)):
        q = left.solve(goal, q)
        if q is None:
            return None
        targets[name] = q
    return targets


def privileged(task, left=None):
    """Return the three IK anchors, contact index and TCP, or None if unreachable."""
    if left is None:
        left = Arm(task.robot, 'left')
    for key, idx, tip in contacts(task):
        result = solve(left, tip, calibration()[0]['left'])
        if result is not None:
            return result, idx, tip
    return None


def orientation(head,camera,finder):
    """Fold perspective-corrected edge normals modulo 90 degrees on the tabletop."""
    patch=crop(head).astype(float)
    img=patch.mean(2)
    mask=silhouette(head,finder)
    for _ in range(2):
        img=(2*img+np.roll(img,1,axis=0)+np.roll(img,-1,axis=0))/4
        img=(2*img+np.roll(img,1,axis=1)+np.roll(img,-1,axis=1))/4
    mask[0:3]=mask[-3:]=False
    mask &= (np.arange(mask.shape[1])>finder.hand_edge[:,None]+4)
    mask[:,-3:]=False
    gx,gy=np.gradient(img,axis=1),np.gradient(img,axis=0)
    coord=tabletop_points(np.ones_like(mask),camera,z=.79).reshape(*mask.shape,2)
    du,dv=np.gradient(coord,axis=1),np.gradient(coord,axis=0)
    ax=gx*dv[...,1]-gy*du[...,1]
    ay=gy*du[...,0]-gx*dv[...,0]
    weight=np.hypot(gx,gy)[mask]
    if not len(weight) or not weight.sum():
        return None,0.
    angle=np.arctan2(ay,ax)[mask]
    v=np.average(np.exp(4j*angle),weights=weight)
    theta=np.angle(v)/4
    for _ in range(4):
        e=(angle-theta+np.pi/4)%(np.pi/2)-np.pi/4
        theta+=np.average(e,weights=weight*np.exp(-(e/.16)**2))
    return np.degrees(theta)%90,abs(v)


def cube_align(left, head, camera, candidates, instruction):
    """For tasks naming a cube, refine the fitted axis using visible edges."""
    original = align(left, head, camera, candidates, None, instruction=instruction)
    if 'cube' not in instruction.lower() or original['pick'] is None:
        return original
    if tile_contact(head,camera) is not None:
        return original
    yaw, strength = orientation(head, camera, calibration()[1])
    if strength < .10:
        return original
    # Four symmetric approaches, rank by official bias toward +60 degrees.
    yaw = min((yaw + k*90 for k in (-1,0,1)), key=lambda x: abs(x-60.))
    tip = left.fk(candidates['pick'])
    previous = np.rad2deg(2*np.arctan2(tip[6],tip[3]))
    turn = np.deg2rad((previous-yaw+180.)%360-180.)
    adjusted = candidates.copy()
    for key in ('approach','pick','lift'):
        if candidates[key] is not None:
            q = np.array(candidates[key], dtype=float)
            q[5] += turn
            if not left.lo[5] <= q[5] <= left.hi[5]:
                return original
            adjusted[key] = q
    return adjusted


def proposal(left,head,camera,candidates,instruction,free):
    """Ablation. Copy an autonomous wrist proposal for the two classes with broad axes."""
    q = cube_align(left,head,camera,candidates,instruction)
    if not any(k in instruction.lower() for k in ('bread','coffee')) or q['pick'] is None:
        return q
    delta = float(np.median(free[44:50,5])) - q['pick'][5]
    adjusted=q.copy()
    for key in ('approach','pick','lift'):
        if q[key] is None:
            continue
        pose = np.asarray(q[key],float).copy()
        pose[5] += delta
        if not left.lo[5] <= pose[5] <= left.hi[5]:
            return q
        adjusted[key] = pose
    return adjusted
