"""Take a few native samples through ResizeImages and show the numerical difference."""
from pathlib import Path
import json
import sys
import os
import cv2
import numpy as np
from PIL import Image

from sim_rt96_twin import model,Camera,ROOT,reference,packet,any_tile
from sim_views79 import half,read


def heat(x,y):
    error=np.abs(x.astype('i')-y).max(-1)
    return np.repeat((error*12).clip(0,255).astype('u1')[:,:,None],3,-1)


def run(folder):
    assert os.sched_getaffinity(0)<=set(range(32,64)) and os.getpriority(os.PRIO_PROCESS,0)==19
    out=folder/'panels'
    out.mkdir(exist_ok=True)
    scenes=[]
    root=folder.parents[1]
    for run,layout,t in [('live65/1',2,250),('live65/1',0,550),('live65/1',0,150),('recheck65/2',5,200),('recheck65/2',6,300),('recheck65/1',1,550)]:
        p=root/'accel65'/run/'case/worker'
        i=read(p/'reset-audit.json')['layout_ids'].index(layout,4)
        with np.load(p/f'input{t}.npz')as f:base=f['main'][i]
        native=model(base)
        direct=model(half(base,False))
        restored=model(half(base,True))
        name=f"dojo-{run.replace('/','-')}-{layout}-{t}.png"
        frame=np.hstack([native,direct,restored,heat(direct,native),heat(restored,native)])
        Image.fromarray(frame).save(out/name)
        delta=[float(np.abs(other.astype('f')-native).mean()) for other in (direct,restored)]
        scenes.append(dict(file=name,run=run,layout=layout,step=t,delta=delta))
    camera=Camera(False)
    for seed,t in [(929,50),(929,200),(929,400),(53,150),(1497,250),(295,100)]:
        with np.load(ROOT/f'loop86/{seed}.npz') as f:
            poses,eye,times=[f[k] for k in ('body','eye','step')]
        views=[]
        for index in (t-50,t):
            j=list(times).index(index)
            native=packet(reference(seed)/f'input-{index:04d}.npz')[0]
            links,cams=camera.pose(poses[j],eye[j])
            _,depth=camera.background(links,cams,'baked')
            tags,_,_=camera.visibility(links,cams,depth)
            views.append((native,tags[0]>=0,camera.shadow(links,None)))
        (prev,oldfg,oldshadow),(native,fg,shadow)=views
        keep=~any_tile(cv2.dilate((oldfg|fg|(shadow!=oldshadow)).astype('u1'),np.ones((17,17),'u1'))>0)
        m=keep.repeat(16,0).repeat(16,1)[...,None]
        blended=np.where(m,prev,native)
        mark=np.where(m,prev,0)
        error=heat(model(blended),model(native))
        panel=np.hstack([model(prev),model(native),model(mark),model(blended),error])
        name=f'twin-{seed}-{t}.png'
        Image.fromarray(panel).save(out/name)
        scenes.append(dict(file=name,seed=seed,step=t))
    print(json.dumps(scenes))


if __name__=='__main__':
    run(Path(sys.argv[1]))
