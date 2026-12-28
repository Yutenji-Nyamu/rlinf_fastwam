"""Differentiable GAR TCP auxiliary losses. No dependency on a simulator or inference code."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn


def clean_joints(xt, velocity, t, scale, offset):
    """Invert flow, then the supplied affine normalization. Use true command units."""
    x, v = xt[..., :14].float(), velocity[..., :14].float()
    t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    while t.ndim < x.ndim:
        t = t.unsqueeze(-1)
    q = x - t * v
    return q * torch.as_tensor(scale, device=x.device, dtype=q.dtype) + torch.as_tensor(
        offset, device=x.device, dtype=q.dtype)


class TCP(nn.Module):
    """Pad=.12 in the 183 convention. Pose of the tool center in a shared world frame."""
    def __init__(self, calibration, dtype=torch.float32):
        super().__init__()
        with np.load(calibration, allow_pickle=False) as f:
            for key in ('q0','anchors','axes','tip'):
                self.register_buffer(key, torch.tensor(np.stack([f[f'{i}_{key}'] for i in (0,1)]),dtype=dtype))
        axis = self.axes / self.axes.norm(dim=-1,keepdim=True)
        x,y,z = axis.unbind(-1)
        zero = torch.zeros_like(x)
        k = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(2,6,3,3)
        self.register_buffer('k',k)
        self.register_buffer('k2',k @ k)
        self.register_buffer('eye',torch.eye(3,dtype=dtype))

    def forward(self, q):
        """(...,14) absolute commands -> (...,2,3) metres, (...,2,3,3) rotations."""
        assert q.shape[-1]==14
        with torch.autocast(q.device.type,enabled=False):
            a = q.to(self.q0.dtype).unflatten(-1,(2,7))[...,:6]-self.q0
            a = a[...,None,None]
            nodes = self.eye+a.sin()*self.k+(1-a.cos())*self.k2
            p, r = self.tip[:,:3,3], self.tip[:,:3,:3]
            for j in range(5,-1,-1):
                o, u = self.anchors[:,j], nodes[...,j,:,:]
                p = o + (u @ (p-o).unsqueeze(-1)).squeeze(-1)
                r = u @ r
            return p,r

    def loss(self, pred, target, valid, cooperative):
        """Predicted physical commands, expert commands, real timesteps, collaboration mask."""
        assert pred.shape==target.shape and pred.shape[:-1]==valid.shape==cooperative.shape
        with torch.autocast(pred.device.type,enabled=False):
            p,r = self(pred)
            q,s = self(target.detach())
            absolute = pose_error(p,r,q,s,.3).mean(-1)
            relative = pose_error(*pair(p,r),*pair(q,s),.1)
            return masked(absolute,valid),masked(relative,valid.bool() & cooperative.bool())


def pair(p,r):
    # Transform the right TCP into the left TCP frame.
    inv = r[...,0,:,:].transpose(-1,-2)
    delta = p[...,1,:]-p[...,0,:]
    return (inv @ delta.unsqueeze(-1)).squeeze(-1), inv @ r[...,1,:,:]


def pose_error(p,r,q,s,angle_coef):
    d = r.transpose(-1,-2) @ s
    skew = d-d.transpose(-1,-2)
    sine2 = torch.linalg.vector_norm(skew[..., [2,0,1],[1,2,0]],dim=-1)
    cosine2 = d.diagonal(dim1=-2,dim2=-1).sum(-1)-1
    theta = torch.atan2(sine2,cosine2)
    return (p-q).square().sum(-1) + angle_coef*theta.square()


def masked(error,mask):
    m = mask.bool()
    return error.masked_fill(~m,0.).sum()/m.sum().clamp_min(1)


def check(calibration, pool, arm_dir):
    import sys
    sys.path.insert(0,str(arm_dir))
    import arm183
    torch.set_num_threads(2)
    torch.manual_seed(185)
    rows = json.loads((pool/'dense158/manifest159.json').read_bytes())
    selected = [next(r for r in rows if r['t']==i and r['stop']>=160) for i in range(5)]
    cmd = np.stack([np.load(Path(r['folder'])/'q.npy')[1:161].copy() for r in selected])
    teacher = torch.tensor(cmd,dtype=torch.float64)
    fk = TCP(calibration,dtype=torch.float64)
    hands = arm183.load(calibration)
    poses = [arm.compute(one[:6])[:2] for x in cmd.reshape(-1,2,7) for arm,one in zip(hands,x)]
    p,r = fk(teacher)
    ep,er = (np.stack(a) for a in zip(*poses))
    dp = float((p.reshape(-1,3)-torch.from_numpy(ep)).norm(dim=-1).max())
    dr = float((r.reshape(-1,3,3)-torch.from_numpy(er)).abs().max())
    assert max(dp,dr)<1e-7
    real = torch.arange(160)[None] < torch.tensor([160,127,65,17,1])[:,None]
    # Synthetic masks for gradient tests only.
    coop = (torch.arange(160)[None]%3==0).expand_as(real)
    x = (teacher+torch.randn_like(teacher)*.02).requires_grad_()
    ab,rel = fk.loss(x,teacher,real,coop)
    ga, = torch.autograd.grad(ab,x,retain_graph=True)
    gr, = torch.autograd.grad(rel,x)
    assert not ga[~real].any() and not gr[~(real&coop)].any()
    for v in (ga,gr):
        assert torch.isfinite(v).all() and not v[...,[6,13]].any()
        assert (v.abs().sum((0,1)).reshape(2,7)[:,:6]>0).all()
    zero = teacher.clone().requires_grad_()
    a0,b0 = fk.loss(zero,teacher,real,torch.zeros_like(real))
    (a0+b0).backward()
    assert b0==0 and a0<1e-15 and torch.isfinite(zero.grad).all()
    tiny = x[:1,:2].detach().requires_grad_()
    assert torch.autograd.gradcheck(lambda z: fk.loss(z,teacher[:1,:2],real[:1,:2],coop[:1,:2]),(tiny,))
    velocity = torch.randn_like(x,dtype=torch.float32,requires_grad=True)
    denorm = clean_joints(teacher.float(),velocity,torch.ones(5),torch.ones(14),torch.zeros(14))
    ab2,rel2 = TCP(calibration).loss(denorm,teacher.float(),real,coop)
    (ab2+.1*rel2).backward()
    assert torch.isfinite(velocity.grad).all() and velocity.grad.norm()>0
    print(json.dumps(dict(tasks=5,poses=len(poses),max_m=dp,max_rot_entry=dr,gradcheck=True,
        valid=int(real.sum()),collab=int((real&coop).sum()),pad_grad=0,gripper_grad=0,
        abs_probe=float(ab.detach()),relative_probe=float(rel.detach()))))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('calibration','pool','arm_dir'):
        parser.add_argument(name,type=Path)
    check(**vars(parser.parse_args()))
