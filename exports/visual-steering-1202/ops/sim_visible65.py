"""Keep resting visible surfaces from reset and remove false bottle projections inside the opaque bin.
Limit replacement to the projected body rather than the entire left half of the desk.
"""
import numpy as np
from sim_ground64 import cv2,grow
from sim_hull65 import Outer
from pathlib import Path
import json,sys

def edit(model,p,current):
    m=model.masks(p)
    low=np.zeros_like(model.board)
    stationary=low.copy()
    blocker=low.copy()
    for k,key in enumerate(model.prim):
        if k in model.bottles:
            x=model.pose[k]
            if p[k,2]<.55:
                low|=m[k]
            elif np.linalg.norm(x[:3]-p[k,:3])<.003 and abs(x[3:]@p[k,3:])>.998:
                stationary|=model.start[k]&m[k]
            else:blocker|=m[k]
        elif '/robot' in key:
            blocker|=m[k]|model.start[k]
    keep=grow(blocker,5)==0
    still=(stationary>0)&keep
    # Same fixed mat/desk and bin in the reset plate. Protect anything
    # currently in front as well as the reset silhouettes of the arms.
    for k in model.bottles:keep&=grow(model.start[k],5)==0
    hidden=(grow(low,5)>0)&keep
    def merge(mask):
        w=cv2.GaussianBlur(mask.astype('f'),(7,7),1.0)[...,None]
        return np.rint(current+(model.first.astype('f')-current)*w).clip(0,255).astype(np.uint8)
    return dict(still=merge(still),covered=merge(hidden),combined=merge(still|hidden))

def prepare(root):
    cv2.setNumThreads(1)
    src=root.parent/'accel61/policy3/0/case/worker'
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    data=dict(np.load(src/'input0.npz'))
    info=[]
    for i in range(4,8):
        obj=Outer(src,i,data['main'][i],data['view'][i-4],data['physics'+str(i)],plate)
        obj.bake()
        for tick in range(50,700,50):
            raw=np.load(root/f'hull{i}-{tick}.npy')
            with np.load(src/f'input{tick}.npz')as f:
                v=edit(obj,f[f'physics{i}'],raw)
                ref=f['main'][i]
            np.savez(root/f'still-{i}-{tick}.npz',**v)
            info.append(dict(layout=i-4,tick=tick,**{k:float(abs(y.astype('f')-ref).mean())for k,y in dict(before=raw,**v).items()}))
    (root/'still.json').write_text(json.dumps(info))
if __name__=='__main__':prepare(Path(sys.argv[1]))
