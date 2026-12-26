"""Single 160-step axis; 0/semantic/mandatory; one score per (time, effector)."""
import numpy as np,math
H=160
COLUMNS=(0,7,6,13)
CHANNELS=tuple(slice(i,i+(1 if i in (6,13) else 6)) for i in COLUMNS)
DECAY=.74
PROB=DECAY**np.arange(20)
PROB=np.r_[.10,.90*PROB/PROB.sum()]
def extrapolate(starts,stop,goals,substitute,horizon=H):
    """Absolute 1-based action ids; keep the actual in-view target ahead of a legacy bridge."""
    starts=np.asarray(starts);end=np.minimum(starts+horizon,stop)
    choice=np.asarray(substitute,dtype=np.int64)
    out=np.where((choice>starts)&(choice<=end),choice,0)
    for k in sorted(goals,reverse=True):
        out=np.where((k>starts)&(k<=end),k,out)
    return out
def choose(rng,x,valid):
    size=len(x);cap=len(PROB)-1
    scores=x.astype(np.float32)+rng.random(x.shape,dtype=np.float32)
    scores[:,:,2:][x[:,:,2:]==0]=-1
    scores[~valid]=-1
    k=np.maximum((x==2).sum((1,2)),rng.choice(cap+1,size,p=PROB))
    scores=scores.reshape(size,-1)
    top=np.argpartition(-scores,cap-1,axis=1)[:,:cap]
    r=np.arange(size)[:,None];top=top[r,np.argsort(-scores[r,top],axis=1)]
    mask=np.zeros_like(scores,bool)
    mask[r,top]=(np.arange(cap)<k[:,None])&(scores[r,top]>=0)
    return mask.reshape(x.shape)
def targets(table,keys,seed,rank,step):
    rng=np.random.default_rng([182,seed,rank,step])
    c,n=table
    flags=choose(rng,c[keys],np.arange(H)[None,:]<n[keys,None])
    return flags[:,:,[0]*6+[2]+[1]*6+[3]]
def kernels():
    # Each normalized side contributes one extra cell. Also measure the unscaled RTC curve.
    f=lambda d:(1-d/3)*math.expm1(1-d/3)/math.expm1(1)
    q=lambda x,y:[1.,x/(x+y),y/(x+y)]
    return {'old4':[3.],'point2':[1.],'triangle':[1.,2/3,1/3],'cosine':[1.,.75,.25],
            'gaussian':q(math.exp(-.5),math.exp(-2)),'exp':q(.5,.25),
            'rtc_shape':[1.,f(1),f(2)],'rtc_normalized':q(f(1),f(2)),
            'wide_cosine':[1.]+[(1+math.cos(math.pi*i/5))*.5 for i in range(1,5)]}
def weighted(errors,valid,mask,scale=2.):
    import torch
    m=(mask&valid[...,None]).float()
    def halo(k):
        return torch.maximum(torch.nn.functional.pad(m[:,k:],(0,0,0,k)),
                             torch.nn.functional.pad(m[:,:-k],(0,0,k,0)))
    w=torch.maximum(m,torch.maximum(.75*halo(1),.25*halo(2)))
    w=valid[...,None]*(1+(scale-1)*w)
    return ((errors[...,:14]*w).sum((1,2))/w.sum((1,2)).clamp_min(1)).mean()
def guided(base,conditioned,strength):
    if strength==1:return conditioned
    if strength==0:return base
    return base+strength*(conditioned-base)
