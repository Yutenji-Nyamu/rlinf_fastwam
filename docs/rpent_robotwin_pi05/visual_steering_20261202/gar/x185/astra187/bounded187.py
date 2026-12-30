"""Separate pilot, never overwrite onepass results. One call per later block is reserved."""
from pathlib import Path
import sys
import numpy as np
home=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(home/'review146/work187'),str(home/'pi187')]
from flex187 import grouped
def allowance(step,limit,used):
    future=max(0,(limit-step-1)//160)
    n=min(3,8-used-future)
    if n<=0:raise ValueError('no Astra calls left')
    return n
def meaningful(side,a,b,remain):
    x,y=[v[:remain].reshape(-1,2,v.shape[-1]//2)for v in (a,b)]
    # Treat a jaw switch as meaningful even at the threshold.
    cut=.5 if side=='pi'else 0.
    if np.any((x[:,:,-1]>cut)!=(y[:,:,-1]>cut)) or np.max(abs(x[:,:,-1]-y[:,:,-1]))>=.05:return True
    if side=='pi':return np.max(abs(x[:,:,:6]-y[:,:,:6]))>=.01
    if np.linalg.norm(x[:,:,:3]-y[:,:,:3],axis=-1).max()>=.002:return True
    qa,qb=x[:,:,3:7],y[:,:,3:7]
    return np.minimum(np.linalg.norm(qa-qb,axis=-1),np.linalg.norm(qa+qb,axis=-1)).max()>=.01
def run(key,spool):
    import onepass187
    return onepass187.run(key,spool,limited=True)
