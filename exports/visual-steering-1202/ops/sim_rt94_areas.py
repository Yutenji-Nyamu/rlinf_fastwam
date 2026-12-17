"""Decompose Twin camera error using actual raster depths and table-ray projection."""
from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
from sim_bake86 import Camera,ROOT,packet,SEEDS,reference
from sim_cpu79 import save

def run(target):
    camera=Camera(False)
    y,x=np.mgrid[0:camera.height,0:camera.width]
    local=np.stack(((x+.5-camera.width/2)/camera.f,(camera.height/2-y-.5)/camera.f,-np.ones_like(x)),2)
    raw={}
    total=0
    for seed in SEEDS:
        with np.load(ROOT/f'loop86/{seed}.npz')as f:poses,eyes,times=[f[k]for k in ['body','eye','step']]
        with np.load(ROOT/f'bake86/{seed}.npz')as f:images=f['predicted']
        for j,t in enumerate(times):
            if not t:continue
            points,cams=camera.pose(poses[j],eyes[j])
            _,depth=camera.background(points,cams,'baked')
            ids,_,_=camera.visibility(points,cams,depth)
            actual=packet(reference(seed)/f'input-{t:04d}.npz')
            delta=np.abs(actual.astype(np.int32)-images[j]).sum(3)
            for k,tag in enumerate(['head','left','right']):
                result=raw.setdefault(tag,defaultdict(lambda:[0,0]))
                m=ids[k]
                surface=m<0
                ray=local@cams[k,:3,:3].T
                origin=cams[k,:3,3]
                u=(.74-origin[2])/np.where(ray[:,:,2]<-1e-5,ray[:,:,2],1.)
                wall=(.40-origin[1])/np.where(ray[:,:,1]>1e-5,ray[:,:,1],1.)
                wall[ray[:,:,1]<=1e-5]=100.
                u[ray[:,:,2]>=-1e-5]=100.
                tab=surface&(u<=wall)&(u>=.001)&(u<100.)
                pos=(origin+u[:,:,None]*ray)@camera.inv[:3,:3].T+camera.inv[:3,3]
                z=-pos[:,:,2]
                a=pos[:,:,0]*camera.f/z.clip(.01)+camera.width/2
                b=-pos[:,:,1]*camera.f/z.clip(.01)+camera.height/2
                valid=(z>.01)&(a>=0)&(a<camera.width)&(b>=0)&(b<camera.height)
                buckets={'arm':(m>=0)&(m<52),'drawer':(m>=52)&(m<56),'item':m==56,
                    'within':tab&valid,'outside':tab&~valid,'other':surface&~tab}
                assert np.all(sum(buckets.values(),np.zeros_like(m))==1)
                for key,area in buckets.items():
                    result[key][0]+=int(area.sum())
                    result[key][1]+=int(delta[k,area].sum())
            total+=1
    assert total==74
    print(total)
    save(target/'areas.json',raw)
if __name__=='__main__':run(Path(sys.argv[1]))
