"""Combine samples across cameras before extrapolating to invisible vertices.
Uses the recorded reset packet only. Keep the previous per-pixel warp for a clean comparison.
"""
import numpy as np
from scipy.spatial import cKDTree

def observed(v,transform,frame,k):
    view=np.linalg.inv(frame['eye'][k]) @ transform
    p=v @ view[:3,:3].T + view[:3,3]
    z=-p[:,2]
    K=frame['K'][k]
    h,w=frame['z'][k].shape
    x=np.floor(w/2 + K[0,0]*p[:,0]/np.maximum(z,.001)).astype(int)
    y=np.floor(h/2 - K[1,1]*p[:,1]/np.maximum(z,.001)).astype(int)
    cand=np.flatnonzero((x>=0)&(y>=0)&(x<w)&(y<h)&(z>.012))
    a,b=y[cand],x[cand]
    colour=frame['rgb'][k,a,b]
    visible=(abs(frame['z'][k,a,b]-z[cand])<.004)&(abs(colour.astype(float)-frame['blank'][k,a,b]).max(1)>8)
    return cand[visible],colour[visible].astype('f')/255

def union(v,T,frame,which,fallback):
    rgb=fallback.copy()
    valid=np.zeros(len(v),dtype=bool)
    for k in [k for k in range(3) if k!=which]+[which]:
        ix,r=observed(v,T,frame,k)
        if len(ix)<20:continue
        rgb[ix]=r
        valid[ix]=True
    if valid.any() and not valid.all():
        rgb[~valid]=rgb[valid][cKDTree(v[valid]).query(v[~valid])[1]]
    return rgb

def main():
    # Keep exactly the original benchmark except for the vertex colour assignment.
    from pathlib import Path
    import sys
    ref=Path(__file__).with_name('sim_twin_rt.py')
    old=ref.read_text()
    start=old.index('                for k in [t for t in range(3)')
    end=old.index('            else:',start)
    patched=old[:start]+'                mapped=union(v,m[0,j],fs[0],idx,mapped)\n'+old[end:]
    scope={'__file__':str(ref),'__name__':'sim_twin_union','union':union}
    exec(compile(patched,str(ref),'exec'),scope)
    assert sys.argv[1] in ('render','predict')
    scope[sys.argv[1]](Path(sys.argv[2]))

if __name__=='__main__':main()
