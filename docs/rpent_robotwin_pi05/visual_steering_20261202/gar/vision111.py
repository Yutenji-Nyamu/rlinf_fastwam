"""RGB reacquisition for a lost object. No simulator actor state."""
import numpy as np
from vision109 import tcp_pose, short_axis
from grasp108 import reach
from drawer_tools import functions


def wrist_camera(link, intrinsics):
    return dict(intrinsic_K=intrinsics, extrinsic_cv=np.linalg.inv(link)[[1, 2, 0]] * np.array([[-1], [-1], [1]]))


def backproject(uv, camera, depth_z):
    inv = np.linalg.inv(np.vstack([np.asarray(camera['extrinsic_cv'])[:3], [0, 0, 0, 1]]))
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(camera['intrinsic_K']).T @ inv[:3, :3].T
    eye = inv[:3, 3]
    return (eye + rays * ((depth_z - eye[2]) / rays[:, 2:3]))[:, :2]


def planar_grasp(mask, cam, plane, height):
    vu = np.argwhere(mask)
    if len(vu) < 75:
        return None
    xy = backproject(vu[:, ::-1] + 0.5, cam, plane)
    xy = xy[np.isfinite(xy).all(1)]
    axis = short_axis(xy)
    theta = np.deg2rad(axis)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    lo, hi = np.percentile(xy @ rot, [1, 99], axis=0)
    center = (lo + hi) * 0.5 @ rot.T
    return tcp_pose(center, height, axis)


def mouse_grasp(image, camera):
    """Fit visible arcs of a 46 x 76 mm mouse. Mask out clipped image edges."""
    rgb = image.astype(float)
    mask = (rgb.max(-1) < 121) & (rgb.min(-1) > 48)
    y, x = np.indices(mask.shape)
    if mask.sum() < 1200:
        return None
    rim = mask & (~np.roll(mask, 1, 0) | ~np.roll(mask, -1, 0) | ~np.roll(mask, 1, 1) | ~np.roll(mask, -1, 1))
    pts = backproject(np.argwhere(rim & (x > 1) & (y > 1) & (x < 318) & (y < 238))[:, ::-1] + 0.5, camera, 0.755)
    if len(pts) < 25:
        return None
    pts = pts[::max(1, len(pts) // 150)] * 1000
    center = np.median(backproject(np.argwhere(mask)[:, ::-1] + 0.5, camera, 0.755), axis=0) * 1000
    for offset, angle in [(np.arange(-20, 21, 4), np.arange(0, 180, 5)), (np.arange(-4, 5, 1), None)]:
        if angle is None:
            angle = np.arange(a - 6, a + 7)
        dx, dy, az = [u.ravel() for u in np.meshgrid(offset, offset, angle)]
        q = center + np.column_stack([dx, dy])
        x, y = (pts[None] - q[:, None]).transpose(2, 0, 1)
        c, s = (np.cos(np.deg2rad(az[:, None])), np.sin(np.deg2rad(az[:, None])))
        radius = np.hypot((x * c + y * s) / 23, (y * c - x * s) / 38)
        score = np.minimum(np.abs(radius - 1), 0.24).mean(axis=1)
        i = score.argmin()
        center, a = (q[i], az[i])
    return tcp_pose(center * 0.001, 0.763, a)


def grasp(name, head, cam, wrist, wc, initial):
    """Input is the current head and left wrist RGB with calibration and the reset image.
    The initial image is used only for the phone. A missing target requests a new view.
    Returns a world TCP pose as x,y,z,w,qx,qy,qz.
    """
    name = name.lower()
    r, g, b = head.astype(float).transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    if 'mouse' in name:
        return mouse_grasp(wrist, wc)
    if 'card' in name:
        red = (r > 165) & (r > g + 55) & (r > b + 45) & (y > 125) & (x < 98)
        if red.sum() > 180:
            return planar_grasp(red, cam, 0.757, 0.749)
        dark = (wrist.max(-1) < 123) & ~((x < 125) & (y > 188))
        if dark.sum() > 15000:
            return planar_grasp(dark, wc, 0.759, 0.749)
        return partially_hidden(head, cam)
    if 'phone' in name:
        mask = (initial.max(-1) < 165) & (x >= 23) & (x < 110) & (y > 140) & (y < 236)
        if mask.sum() < 50:
            return None
        iy, ix = np.where(mask)
        pix = initial[mask].astype(float)
        errors = []
        for dx in range(-10, 100):
            for dy in range(-78, 66):
                sy, sx = (iy + dy, ix + dx)
                if sy.min() < 0:
                    continue
                v = sy < 240
                if v.sum() < 0.55 * len(sx):
                    continue
                err = float(np.minimum(abs(head[sy[v], sx[v]].astype(float) - pix[v]), 40).mean())
                errors.append((err, dx, dy))
        if not errors:
            return None
        _, dx, dy = min(errors)
        mask = (initial.max(-1) < 165) & (x < 110) & (y > 180)
        mask &= ~((x < 19) & (y < 194))
        yy, xx = np.where(mask)
        xy = backproject(np.c_[xx + dx + 0.5, yy + dy + 0.5], cam, 0.75)
        return tcp_pose(np.mean(xy, axis=0), 0.748, short_axis(xy))
    if 'cube' in name:
        mask = (r < 210) & (x < 95) & (y < 47)
        if mask.sum() > 24:
            idx = np.argwhere(mask)
            xy = backproject(idx[:, ::-1] + 0.5, cam, 0.77)
            from scipy.spatial.transform import Rotation
            ori = Rotation.from_euler('zx', [90, 60], degrees=True) * Rotation.from_euler('y', 90, degrees=True)
            return np.r_[np.round(xy.mean(0), 3), 0.78, np.roll(ori.as_quat(), 1)]


def partially_hidden(head, cam):
    """Estimate orientation and center from the visible printed edge of a black card box."""
    r, g, b = head.astype(float).transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    gold = (r - b > 25) & (g - b > 8) & (r > 58) & (r < 182) & (y > 136) & (x < 96)
    ys, xs = np.where(gold)
    if len(xs) < 10:
        return
    sel = ys > ys.max() - 16
    points = backproject(np.c_[xs[sel] + 0.5, ys[sel] + 0.5], cam, 0.748)
    if len(points) < 8:
        return
    _, vx = np.linalg.eigh(np.cov(points.T))
    u = vx[:, 1]
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])
    angle = np.rad2deg(np.arctan2(u[1], u[0]))
    if np.ptp(points @ u) > 0.052:
        xy = u * ((points @ u).min() + 0.03) + n * (np.median(points @ n) + 0.048)
        tip = tcp_pose(xy, 0.749, angle)
        c, s = (tip[3], tip[6])
        # A half turn swaps the fingers and changes the swept volume.
        tip[3:] = (s, c, s, -c)
        return tip
    xy = u * ((points @ u).min() + 0.04) + n * (np.median(points @ n) + 0.035)
    return tcp_pose(xy, 0.749, angle + 90)


def retry_commands(robot, initial, target, arm_hint):
    """Normal top approach or a tilted far reach, followed by a withdrawal toward the robot."""
    if target[1] < 0.2:
        yield from reach(robot, initial, target, arm_hint)
        return
    fk, ik = functions(robot)
    pose = target.copy()
    previous = np.asarray(arm_hint)
    j = []
    for dy, dz in [(-0.09, 0.075), (0, 0), (-0.11, 0.105)]:
        p = pose.copy()
        p[1:3] += [dy, dz]
        previous = ik('left', p, previous)
        mm = float(np.linalg.norm(fk('left', previous)[:3] - p[:3]) * 1000)
        if mm > 8:
            raise ValueError(f'unreachable {len(j)} at {mm:.1f}mm')
        j.append(previous)
    for a, b, count, aperture in ((initial[:6], j[0], 50, 1), (j[0], j[1], 28, 1), (j[1], j[1], 15, None), (j[1], j[2], 34, 0)):
        for k in range(1, count + 1):
            t = k / count
            cmd = initial.copy()
            cmd[:6] = a + (b - a) * t * t * (3 - 2 * t)
            cmd[6] = 1 - t if aperture is None else aperture
            yield cmd
