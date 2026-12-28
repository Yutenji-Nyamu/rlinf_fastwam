"""Window-wise FK for pi185. The original gar/fk185.py remains the geometry reference."""
from pathlib import Path
import importlib
import json
import sys

import numpy as np
import torch

# Resolve the parent explicitly so a direct launch never imports this file as its own base.
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))
core = importlib.import_module(HERE.parent.name + '.fk185')
clean_joints = core.clean_joints


def collaboration(row):
    """One-based, inclusive event interval. Explicitly opt into these two task labels."""
    events = row.get('events', ())
    if row['t'] == 1:  # receiver approaches after the donor's last acquisition
        right = [k for name, k, dim in events if name == 'grasp' and dim == 13]
        if right:
            grip = right[-1]
            incoming = [k for name, k, dim in events if name == 'approach_grasp' and dim == 7 and k <= grip]
            release = [k for name, k, dim in events if name == 'release' and dim == 6 and k >= grip]
            if incoming and release:
                return incoming[-1], release[0]
    if row['t'] == 4:  # scan: both objects held until release or episode end
        close = {dim: k for name, k, dim in events if name == 'grasp' and dim in (6, 13)}
        if len(close) == 2:
            start = max(close.values())
            stop = min([k for name, k, dim in events if name == 'release' and dim in close and k > start]
                       + [row['stop']])
            return start, stop
    return 0, 0


def cooperation_mask(start, spans, valid):
    """start[B] is the zero-based observation index. Its first action has index start+1."""
    action = start[:, None] + 1 + torch.arange(valid.shape[1], device=valid.device)
    return valid.bool() & (spans[:, :1] > 0) & (action >= spans[:, :1]) & (action <= spans[:, 1:])


def per_window(error, mask):
    return error.masked_fill(~mask, 0).sum(-1) / mask.sum(-1).clamp_min(1)


class TCP(core.TCP):
    def loss(self, pred, target, valid, cooperative):
        """[B,H,14] absolute joint commands in radians. Return two [B] vectors before weighting."""
        if pred.ndim != 3 or pred.shape[-1] != 14 or pred.shape != target.shape:
            raise ValueError('expected matched [batch, horizon, 14] commands')
        if pred.shape[:-1] != valid.shape or valid.shape != cooperative.shape:
            raise ValueError('expected two [batch, horizon] masks')
        with torch.autocast(pred.device.type, enabled=False):
            real = valid.bool()
            active = real & cooperative.bool()
            # Remove invalid labels *before* trigonometry, so NaN padding cannot enter the backward.
            p, r = self(pred.masked_fill(~real[..., None], 0))
            q, s = self(target.detach().masked_fill(~real[..., None], 0))
            absolute = core.pose_error(p, r, q, s, .3).mean(-1)
            relative = core.pose_error(*core.pair(p, r), *core.pair(q, s), .1)
            return per_window(absolute, real), per_window(relative, active)


def check(calibration, pool, arms, x185):
    """CPU only. Compare pi TCP to both arm183 and xdata (endpose plus rotated 12 cm)."""
    from scipy.spatial.transform import Rotation
    sys.path[:0] = [str(arms), str(x185), str(HERE)]
    import arm183, xdata, supervision
    torch.set_num_threads(2)
    torch.manual_seed(185)
    rows = json.loads((pool/'dense158/manifest159.json').read_bytes())
    selected = [next(r for r in rows if r['t'] == t and r['stop'] >= 160 and
                     (not t or r['style'] == 'normal')) for t in range(5)]
    starts = torch.tensor([min(100, r['stop']-160) if r['t'] == 1 else 0 for r in selected])
    q = np.stack([np.load(Path(r['folder'])/'q.npy', mmap_mode='r')[int(i)+1:int(i)+161]
                  for r, i in zip(selected, starts)]).astype(np.float64)
    ref = torch.from_numpy(q)
    fk = TCP(calibration, dtype=torch.float64)
    p, rot = fk(ref)
    hands = arm183.load(calibration)
    samples = [arm.compute(v[:6])[:2] for frame in q.reshape(-1,2,7) for arm, v in zip(hands, frame)]
    pa, ra = (np.stack(a) for a in zip(*samples))
    ee = xdata.FK(calibration).ee(q).reshape(-1, 8)
    rx = Rotation.from_quat(ee[:, [4,5,6,3]]).as_matrix()
    px = ee[:, :3] + .12*rx[:, :, 0]
    def error(x, y, pos, mat):
        return dict(max_m=float(np.linalg.norm(x.numpy().reshape(-1,3)-pos, axis=-1).max()),
                    max_R=float(abs(y.numpy().reshape(-1,3,3)-mat).max()))
    arm_err = error(p, rot, pa, ra)
    xv_err = error(p, rot, px, rx)
    fp_err = error(*TCP(calibration)(ref.float()), px, rx)
    assert max(*arm_err.values(), *xv_err.values()) < 1e-7
    assert max(fp_err.values()) < 2e-6
    assert np.allclose(np.linalg.norm(pa-ee[:, :3], axis=1), .12, rtol=0, atol=1e-7)
    coverage = {t: sum(collaboration(r) != (0, 0) for r in rows if r['t'] == t) for t in (1, 4)}
    spans = torch.tensor([collaboration(r) for r in selected])
    valid = torch.arange(160)[None] < torch.tensor([160, 135, 17, 0, 126])[:, None]
    coop = cooperation_mask(starts, spans, valid)
    assert coop[1].any() and coop[4].any() and not coop[[0, 2, 3]].any()
    target = ref.masked_fill(~valid[..., None], float('nan')).requires_grad_()
    x = (ref+.02*torch.randn_like(ref)).masked_fill(~valid[..., None], float('nan')).requires_grad_()
    a, b = fk.loss(x, target, valid, coop)
    assert a.shape == b.shape == (5,) and not a[3] and not b[[0, 2, 3]].any()
    assert torch.isfinite(a+b).all()
    for i in range(5):
        old = core.TCP.loss(fk, x[i:i+1].nan_to_num(), ref[i:i+1], valid[i:i+1], coop[i:i+1])
        torch.testing.assert_close(a[i], old[0])
        torch.testing.assert_close(b[i], old[1])
    ga, = torch.autograd.grad(a.sum(), x, retain_graph=True)
    gb, = torch.autograd.grad(b.sum(), x, retain_graph=True)
    assert not ga[~valid].any() and not gb[~coop].any()
    for v in (ga, gb):
        assert torch.isfinite(v).all() and not v[..., [6, 13]].any()
        assert (v.abs().sum((0,1)).reshape(2,7)[:, :6] > 0).all()
    # Two equal size microbatches with different amounts of padding and cooperation.
    def total(ix):
        z = torch.zeros_like(a[ix])
        pair = fk.loss(x[ix], target[ix], valid[ix], coop[ix])
        return supervision.joint(z, *pair, z, 2000)
    full = total([0, 1, 2, 4])
    split = (total([0, 1]) + total([2, 4]))/2
    torch.testing.assert_close(full, split)
    g1, = torch.autograd.grad(full, x)
    split.backward()
    torch.testing.assert_close(g1, x.grad)
    assert target.grad is None
    tiny = x[1:2, 85:88].detach().requires_grad_()
    assert coop[1, 85:88].all()
    assert torch.autograd.gradcheck(lambda z: fk.loss(z, ref[1:2, 85:88], valid[1:2, 85:88], coop[1:2, 85:88]), (tiny,))
    print(json.dumps(dict(tasks=5, poses=len(samples), arm183=arm_err, xdata=xv_err, xdata_float32=fp_err,
                          valid=valid.sum(-1).tolist(), cooperative=coop.sum(-1).tolist(), coverage=coverage,
                          gradient_delta=float((g1-x.grad).abs().max()), gradcheck=True, teacher_detached=True)))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit('fk185.py kinematics.npz joint_pool arm183_directory x185_directory')
    check(*map(Path, sys.argv[1:]))

