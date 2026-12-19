"""Official demonstration targets. Input and output have the same action normalization."""
import json
from pathlib import Path
import numpy as np
import torch
from label114 import draw_mask, identify, raw
from guide_data111 import windows, segment_inputs


def impose(x, goals, known):
    # Reuse at every denoising step, including the last output.
    active = torch.where(known, goals[..., :14], x[..., :14])
    return torch.cat((active, x[..., 14:]), -1) if x.shape[-1] > 14 else active


def training_input(actions, noise, t, known, valid):
    """actions/noise [B,H,D>=14], t [B], known [B,H,14], valid [B,H]."""
    if actions.shape != noise.shape or known.shape != actions[..., :14].shape or valid.shape != known.shape[:2]:
        raise ValueError("mismatched shapes")
    # 'windows' already pads each episode with its own last command.
    t = t[:, None, None]
    x_t = impose((1-t)*actions + t*noise, actions, known)
    use = valid[..., None] & ~known
    return x_t, (noise-actions)[..., :14].masked_fill(~use, 0), use


def loss(prediction, target, use):
    error = (prediction[..., :14].float() - target.float()).square().masked_fill(~use, 0)
    return (error.sum((1,2)) / use.sum((1,2))).mean()


def audit(demos):
    rng = np.random.default_rng(114)
    torch.manual_seed(115)
    p = .55**np.arange(4)
    counts = np.zeros(5,dtype=int)
    given = tail = unknown = total = examples = 0
    for a,s in demos:
        _,y,valid = windows(s,a)
        ev = identify(np.vstack([s[0],a]))
        budgets = rng.choice(5, len(a), p=np.r_[.1,.9*p/p.sum()])
        known = draw_mask(ev,np.arange(len(a)),budgets)
        assert not (known & ~valid[...,None]).any()
        counts += np.bincount(known[:,:,[0,6,7,13]].sum((1,2)),minlength=5)
        # Unit test uses original units and dummy extra channels. No model weights.
        x = torch.nn.functional.pad(torch.from_numpy(y),(0,18))
        z = torch.randn_like(x)
        times = torch.rand(len(a))
        mask = torch.from_numpy(known)
        xt, target, use = training_input(x,z,times,mask,torch.from_numpy(valid))
        assert use.any(2).any(1).all() and torch.equal(x[...,:14][mask], xt[...,:14][mask])
        assert torch.equal(impose(z,x,mask)[...,:14][mask], x[...,:14][mask])
        for i in (0,len(a)//2,len(a)-2,len(a)-1):
            ref = segment_inputs(y[i],z[i,:,:14].numpy(),np.float32(times[i].item()),y[i],known[i],int(valid[i].sum()))
            for r,tensor in zip(ref,(xt[i,:,:14],target[i],use[i])):
                np.testing.assert_allclose(tensor.numpy(),r,atol=1e-6,rtol=1e-6)
            examples += 1
        v = torch.randn_like(x,requires_grad=True)
        loss(v,target,use).backward()
        g = v.grad
        assert torch.isfinite(g).all() and not torch.count_nonzero(g[...,14:])
        assert not torch.count_nonzero(g[...,:14][~use]) and (g.abs().sum((1,2))>0).all()
        given += int(mask.sum())
        tail += int((~valid).sum())*14
        unknown += int(use.sum())
        total += len(a)*50*14
    assert given+tail+unknown==total
    return dict(count_by_budget=counts.tolist(),known=given,unknown=unknown,padding=tail,
                raw_cells=total,reference_examples=examples,
                excluded_gradient_violations=0,windows_with_gradient=int(counts.sum()))


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    print(json.dumps(audit(raw(Path(sys.argv[1])))))
