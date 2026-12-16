"""Infer which intrinsics actually align the exported Dojo meshes to the recorded RGB."""
from pathlib import Path
import sys,time,json
import cv2,numpy as np
from sim_cpu79 import save
from sim_regions82 import mesh,paths
from sim_plate84 import labels


def check(d):
    cv2.setNumThreads(1)
    d.mkdir()
    s=d.parents[1]
    sys.path.insert(0,str(s/'accel72/src'))
    with np.load(s/'profile58/DE/spatial/worker/usd/state0.npz')as z:
        fx=float(z['lens0'][0,0])
        fy=float(z['lens0'][1,1])
    assert abs(fx-288.13254)<.001
    scales=[.98,1.,1.02,fy/fx]
    grid=np.indices((480,640),dtype='f')
    options=[np.stack([grid[1],(grid[0]-239.5)/scale+239.5],2)for scale in scales]
    records=[]
    for key,t,i,index in paths(s):
        p=s/'accel65'/key/'case/worker'
        with np.load(p/f'input{t}.npz')as z:
            view=z['view'][i-4];poses=z[f'physics{i}'];image=z['main'][i]
        started=time.monotonic()
        ids,_=labels(mesh(p/f'layout{i}'),poses,view)
        duration=time.monotonic()-started
        edges=cv2.Canny(image,50,110,L2gradient=True)
        distance=cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        trials=[]
        for opt in options:
            moved=cv2.remap(ids.astype('f'),opt,None,cv2.INTER_NEAREST,borderValue=-1)
            scores=[]
            for k in [((moved>=1)&(moved<=4)),moved>=5]:
                boundary=k&(cv2.erode(k.astype('u1'),np.ones((3,3),'u1'))==0)
                boundary[:2,:]=False;boundary[-2:,:]=False
                boundary[:,:2]=False;boundary[:,-2:]=False
                v=distance[boundary]
                scores.append(None if len(v)<20 else [float(np.median(v)),float(np.mean(v<=2)),float(np.mean(np.minimum(v,10)))])
            trials.append(scores)
        records.append(dict(key=key,t=t,i=i,layout=index,t_sec=duration,trials=trials))
    save(d/'calibration.json',dict(fx=fx,fy=fy,scales=scales,results=records))
    print('done',len(records),flush=True)


if __name__=='__main__':check(Path(sys.argv[1]))
