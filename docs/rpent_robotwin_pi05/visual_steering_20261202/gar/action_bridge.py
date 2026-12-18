"""Local GAR interface experiment. Physical targets use metres, wxyz and aperture.
No model or environment dependencies. Arrays index future actions 1..50 at rows 0..49.
"""
from dataclasses import dataclass
import numpy as np

SIDES = ("left", "right")

@dataclass(frozen=True)
class Target:
    side: str
    step: int
    pose: tuple | None = None      # world TCP xyz plus unit quaternion wxyz
    jaw: float | None = None       # normalized open fraction


def project(xyz, camera):
    p = np.asarray(xyz, dtype=float)
    mat = np.asarray(camera["extrinsic_cv"])[:3]
    h = (p @ mat[:,:3].T + mat[:,3]) @ np.asarray(camera["intrinsic_K"]).T
    if np.any(h[...,2] <= 0):
        raise ValueError("point behind camera")
    return h[...,:2] / h[...,2:]


def pixel_to_world(uv, depth, camera):
    """Depth along camera Z, not range along the ray."""
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("missing metric depth")
    mat = np.asarray(camera["extrinsic_cv"])[:3]
    xyz = np.linalg.solve(camera["intrinsic_K"], np.r_[uv, 1.]) * depth
    return np.linalg.solve(mat[:,:3], xyz - mat[:,3])


def pose_error(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float)
    dot = abs(np.dot(p[3:], q[3:])) / (np.linalg.norm(p[3:])*np.linalg.norm(q[3:]))
    return np.linalg.norm(p[:3]-q[:3]), 2*np.arccos(np.clip(dot,0,1))


def compile_targets(targets, measured, ik, fk, n=50):
    """Pack channel-wise constraints. Reject invalid IK rather than clamping values."""
    values=np.zeros((n,14),dtype=np.float32)
    mask=np.zeros_like(values,dtype=bool)
    prev={k: np.asarray(measured[k]).copy() for k in SIDES}
    for x in sorted(targets,key=lambda x:x.step):
        if not 1<=x.step<=n or (x.pose is None and x.jaw is None):
            raise ValueError("empty or invalid target")
        j=SIDES.index(x.side)*7
        i=x.step-1
        if x.pose is not None:
            if mask[i,j:j+6].any() or len(x.pose)!=7 or not np.isfinite(x.pose).all() or not np.isclose(np.linalg.norm(x.pose[3:]),1,atol=1e-4):
                raise ValueError("conflicting or invalid pose")
            q=np.asarray(ik(x.side, np.asarray(x.pose), prev[x.side]), np.float32)
            if q.shape!=(6,) or not np.isfinite(q).all():
                raise ValueError("invalid joint target")
            pos,ang=pose_error(fk(x.side,q), x.pose)
            if not (pos<=.001 and ang<=np.deg2rad(.5)):
                raise ValueError("pose not achieved by IK")
            values[i,j:j+6],mask[i,j:j+6]=q,True
            prev[x.side]=q
        if x.jaw is not None:
            if mask[i,j+6] or not 0<=x.jaw<=1:
                raise ValueError("invalid jaw command")
            values[i,j+6],mask[i,j+6]=x.jaw,True
    return values,mask


def apply_known(noised, guide, mask):
    """Inputs share the same normalization. Actual actor uses a 32-D padded interface."""
    x=np.asarray(noised).copy()
    x[...,:14]=np.where(mask,guide,x[...,:14])
    return x


def visible_targets(actions, left, right, events=(), length=50):
    """Oracle labels ONLY. Select each arm's times independently, label jaws separately."""
    a=np.asarray(actions)
    m=np.zeros((len(a),14),bool)
    if not 1<=length<=len(a):raise ValueError("bad length")
    for i,steps in enumerate((left,right)):
        if len(set(steps))!=len(steps):raise ValueError("duplicate time")
        for t in steps:
            if not 1<=t<=length:raise ValueError("padding")
            m[t-1,7*i:7*i+6]=True
    for side,t in events:
        if not 1<=t<=length:raise ValueError("padding")
        m[t-1,7*SIDES.index(side)+6]=True
    v=np.zeros_like(m,dtype=a.dtype)
    v[:length]=np.where(m[:length],a[:length,:14],0)
    return v,m
