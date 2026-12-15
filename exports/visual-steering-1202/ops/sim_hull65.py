"""Can one cached 3D hull replace per-view projection of every internal triangle?
Compare full correction, including the original mask rasterizer, on 52 head frames.
"""
from pathlib import Path
import json,time,sys
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from sim_ground64 import Table,cv2,transform
from sim_bottle65 import versions

class Outer(Table):
    def bake(self):
        self.bound=[]
        for x in self.xyz:
            if len(x)<80:
                self.bound.append(x)
                continue
            try:self.bound.append(x[ConvexHull(x).vertices])
            except QhullError:self.bound.append(x)
        self.cached=None

    def masks(self,pose):
        if not hasattr(self,'bound'):return super().masks(pose)
        stamp=pose.tobytes()
        if stamp==self.cached:return self.last
        original=self.xyz
        try:
            self.xyz=self.bound
            # A section cut by the near plane can have new vertices. Use
            # original geometry where the observation crosses that plane.
            for i,(x,p) in enumerate(zip(self.bound,pose)):
                if np.isfinite(p).all() and np.linalg.norm(p[3:])>.7:
                    dep=x @ (transform(p).T @ self.R[:,2]) + (p[:3]-self.camera)@self.R[:,2]
                    if len(dep) and dep.min()<-.03<=dep.max():
                        self.xyz=list(self.xyz)
                        self.xyz[i]=original[i]
            self.last=super().masks(pose)
            self.cached=stamp
            return self.last
        finally:self.xyz=original

def bench(root):
    cv2.setNumThreads(1)
    src=root.parent/'accel61/policy3/0/case/worker'
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    data=dict(np.load(src/'input0.npz'))
    out=[]
    for i in range(4,8):
        obj=Outer(src,i,data['main'][i],data['view'][i-4],data['physics'+str(i)],plate)
        items=[]
        def process(x,p):
            start=time.monotonic()
            corrected=versions(obj,obj.variants(x,p)['shadow'],p)['both']
            return corrected,1000*(time.monotonic()-start)
        for tick in range(50,700,50):
            x=np.load(src/f'candidate{tick}.npy')[i-4]
            with np.load(src/f'input{tick}.npz')as f:p=f[f'physics{i}']
            items.append((tick,x,p,*process(x,p)))
        start=time.monotonic()
        obj.bake()
        setup=time.monotonic()-start
        rows=[]
        for tick,x,p,ref,old in items:
            new,ms=process(x,p)
            err=np.abs(new.astype('f')-ref)
            rows.append(dict(step=tick,old=old,new=ms,mae=float(err.mean()),pixels=int((err.max(2)>0).sum())))
            with open(root/f'hull{i}-{tick}.npy','wb')as f:np.save(f,new)
        out.append(dict(layout=i-4,build_s=setup,raw=sum(map(len,obj.xyz)),outer=sum(map(len,obj.bound)),rows=rows))
        print(i,setup,np.median([r['old'] for r in rows]),np.median([r['new']for r in rows]),np.mean([r['mae']for r in rows]),flush=True)
        (root/'hull.json').write_text(json.dumps(out))
if __name__=='__main__':bench(Path(sys.argv[1]))
