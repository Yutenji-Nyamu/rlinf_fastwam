"""Semantic times from the EE deck. Labels are always the pi 14-D joint action."""
from pathlib import Path
import numpy as np, functools
D=Path(__file__).resolve().parent

@functools.lru_cache(None)
def timing():
    return tuple(np.load(D/(k+'.npy'),mmap_mode='r') for k in ('frames187','events187'))

def select(c,valid,flags,seed,rank,step):
    from guide182 import PROB
    rng=np.random.default_rng([182,seed,rank,step])
    noise=rng.random(c.shape,dtype=np.float32)
    cap=len(PROB)-1
    must=(c==2)&valid[...,None]
    k=np.maximum(must.sum((1,2)),rng.choice(cap+1,len(c),p=PROB))
    budget=(valid.sum(1)*2+((c[:,:,2:]>0)&valid[...,None]).sum((1,2)))
    k=np.minimum(k,budget)
    use=np.random.default_rng([187,seed,rank,step,2]).random(len(c))<.5
    priority=(flags>0)&use[:,None,None]
    score=c.astype('f4')+noise
    score[priority]+=2
    score[must]+=5
    score[:,:,2:][(c[:,:,2:]==0)&~priority[:,:,2:]]=-1
    score[~valid]=-1
    score=score.reshape(len(c),-1)
    rows=np.arange(len(c))[:,None]
    top=np.argpartition(-score,cap-1,axis=1)[:,:cap]
    top=top[rows,np.argsort(-score[rows,top],axis=1)]
    keep=np.zeros_like(score,dtype=bool)
    keep[rows,top]=(np.arange(cap)<k[:,None])
    return keep.reshape(c.shape)

def targets(table,keys,seed,rank,step):
    c,n=table
    starts,flags=timing()
    valid=np.arange(160)[None,:]<n[keys,None]
    frames=np.where(valid,starts[keys,None]+np.arange(160),0)
    mask=select(c[keys],valid,flags[frames],seed,rank,step)
    return mask[:,:,[0]*6+[2]+[1]*6+[3]]
