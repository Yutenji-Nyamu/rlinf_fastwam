"""Isolated H100 proposal. Train from authentic future controls. No online queue dependencies."""
import numpy as np
import torch

PARTS=(slice(0,6),slice(6,7),slice(7,13),slice(13,14))

def sample100(commands, index, handoff, candidates, mandatory, rng, dense=False):
    """index is the current observation. commands starts at the FIRST control.
    Goals are ordered (one-based relative action, part). 0/1 = left arm/jaw,
    2/3 = right arm/jaw. handoff counts supervised commands in the tape.
    """
    assert 0<=index<handoff<=len(commands)
    n=min(handoff-index,100)
    y=commands[index+np.minimum(np.arange(100),n-1),:14].copy()
    valid=np.arange(100)<n
    mask=np.zeros(y.shape,dtype=bool)
    keep=set(mandatory)
    if not all(1<=s<=n and 0<=part<4 for s,part in keep):
        raise ValueError('invalid mandatory goal')
    if rng.random()<.1 and not keep:return y,valid,mask
    # One coin per whole window. Preserve the established low-count bias.
    p=.55**np.arange(4)
    for a in (0,50):
        if a>=n:break
        cap=int(rng.choice(np.arange(1,5),p=p/p.sum()))
        used=sum(a<s<=a+50 for s,k in keep)
        if used>4:raise ValueError('too many required points')
        for s,k in candidates:
            if used>=cap:break
            if (s,k) not in keep and a<s<=min(n,a+50):
                keep.add((s,k));used+=1
    if dense and keep:
        # Optional ablation. Reveal extra real frames from one moving arm.
        arms=sorted({k for s,k in keep if k in (0,2)})
        if arms:
            k=int(rng.choice(arms));target=int(rng.choice([12,16]))
            pool=[i+2 for i in np.flatnonzero(np.linalg.norm(np.diff(y[:n,PARTS[k]],axis=0),axis=1)>1e-5)
                  if (i+2,k) not in keep]
            for s in rng.choice(pool,min(len(pool),target-len(keep)),replace=False):keep.add((int(s),k))
    for s,k in keep:mask[s-1,PARTS[k]]=True
    return y,valid,mask

def objective(errors,valid,known,weight=1.):
    """errors[B,H,D] is per-element squared error from one-step prediction."""
    if weight<=0:raise ValueError('weight')
    loss=errors[...,:14].masked_fill(~valid[...,None],0)
    n=14*valid.sum(1)
    if weight==1:return (loss.sum((1,2))/n).mean()
    pin=known[...,:14]&valid[...,None]
    extra=loss.masked_fill(~pin,0).sum((1,2))
    return ((loss.sum((1,2))+(weight-1)*extra)/(n+(weight-1)*pin.sum((1,2)))).mean()

def guide_cfg(forward,known,w):
    """forward(mask) rebuilds the noisy input from the SAME noise, state, text and goal tensor."""
    if w==1 or not known.any():return forward(known)
    base=forward(torch.zeros_like(known))
    if w==0:return base
    return base+w*(forward(known)-base)

def check():
    n_samples=12000
    rng=np.random.default_rng(173)
    commands=rng.normal(size=(130,14))
    used=[];free=[]
    for i in range(n_samples):
        start=i%111
        n=min(100,111-start)
        dense=i%5==0
        force=[(n,0)] if i%3==0 else []
        y,v,k=sample100(commands,start,111,[(s,int(s%4)) for s in range(1,101,7)],force,rng,dense)
        assert not k[~v].any() and v.sum()==n and np.all(y[~v]==y[n-1])
        assert np.array_equal(y[:n],commands[start:start+n])
        if force:assert k[n-1,:6].all()
        else:free.append(not k.any())
        assert k[:,[0,6,7,13]].sum()<=(16 if dense else 8)
        used.append(k[:,[0,6,7,13]].sum())
    # Includes the 17-action recovery case, an unconditioned last step, and a far goal.
    valid=torch.arange(100)[None,:]<torch.tensor([17,1,100])[:,None]
    pin=torch.zeros(3,100,14,dtype=torch.bool)
    pin[0,16,:6]=True;pin[0,30,:6]=True;pin[2,69,7:13]=True
    e=torch.ones((3,100,32),requires_grad=True)
    old=(e[...,:14].masked_fill(~valid[...,None],0).sum((1,2))/(14*valid.sum(1))).mean()
    assert torch.equal(objective(e,valid,pin,1),old)
    loss=objective(e,valid,pin,4);loss.backward()
    assert loss.item()==1 and not e.grad[~valid].any() and not e.grad[...,14:].any()
    assert e.grad[2,69,7]==4*e.grad[2,69,0] and e.grad[0,16,0]==4*e.grad[0,16,7]
    calls=[]
    def inv(m):calls.append(int(m.sum()));return m.float()
    for w in (0,1,1.25,1.5,2):
        calls.clear();a=guide_cfg(inv,pin,w)
        assert torch.equal(a,pin.float()*w) and len(calls)==(1 if w in (0,1) else 2)
    return dict(synthetic_draws=n_samples,max_points=int(max(used)),unconditional_if_no_forced=float(np.mean(free)),
                unit_weight_equal=True,gradient_ratio=4,invalid_gradient=0,cfg_verified=[0,1,1.25,1.5,2])
if __name__=="__main__":
    import json
    print('REPORT172',json.dumps(check()))
