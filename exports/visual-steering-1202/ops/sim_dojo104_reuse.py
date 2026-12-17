"""Do we need a high-resolution first frame for every scene? Fixed native anchor
from one other rollout, then only per-decision 320 heads. No episode scores used.
"""
import sys
from pathlib import Path
import time
import cv2
import numpy as np
from openpi import transforms
from PIL import Image
from sim_dojo104 import symmetric, read, save
from sim_panels81 import RUNS


def up(x):
    return cv2.resize(x,(640,480),interpolation=cv2.INTER_NEAREST)


class Cache:
    def __init__(self, start):
        self.low=symmetric(start)
        self.hi=start.astype(np.int16)-up(self.low)

    def predict(self, low):
        diff=(low.astype(np.float32)-self.low)**2
        area=(diff[:,:,0]+diff[:,:,1]+diff[:,:,2])/np.float32(3)
        power=cv2.blur(area,(3,3))
        w=up(64./(64.+power))[...,None]
        interp=np.asarray(Image.fromarray(low).resize((640,480),Image.Resampling.BILINEAR))
        hi=interp.astype(np.int16)-up(symmetric(interp))
        v=w*self.hi+(1.-w)*hi
        return np.clip(np.rint(up(low)+v),0,255).astype(np.uint8)


def test(s,d):
    cv2.setNumThreads(1)
    resize=transforms.ResizeImages(224,224)
    def model(x):
        return resize({'image':{'x':x}})['image']['x']

    root={n:s/'accel65'/n/'case/worker' for n in RUNS}
    first={}
    ids={}
    start=time.perf_counter()
    for name,p in root.items():
        with np.load(p/'input0.npz') as f:
            first[name]=[Cache(v) for v in f['main']]
        ids[name]=read(p/'reset-audit.json')['layout_ids']
    ms=(time.perf_counter()-start)*1000
    result=[]
    for lane, rows in enumerate([read(d/'inputs.json'),read(d/'holdout.json')]):
        prev=None
        for i,r in enumerate(rows):
            key,t,j=r['run'],r['step'],r['row']
            if (key,t)!=prev:
                with np.load(root[key]/f'input{t}.npz') as f:
                    heads=f['main']
                prev=(key,t)
            current=heads[j]
            target=model(current)
            low=symmetric(current)
            opposite=('recheck65' if key.startswith('live') else 'live65')+'/'+key[-1]
            assert ids[opposite][j]==r['layout']
            # use layout 0 of the other recording as a common anchor, even for layout 0.
            fixed=opposite.split('/')[0]+'/1'
            assert ids[fixed][0]==0
            rec=dict(index=i,lane=lane,mae={},ms={})
            for source,holder in [('own', first[key][j]),('matched', first[opposite][j]),
                                  ('one', first[fixed][0])][::(1 if i%2 else -1)]:
                tic=time.perf_counter_ns()
                image=model(holder.predict(low))
                rec['ms'][source]=(time.perf_counter_ns()-tic)/1e6
                rec['mae'][source]=float(np.abs(target.astype('i2')-image).mean())
                if source=='own' and lane==0:
                    assert np.array_equal(image,np.load(d/f'static-{i:03}.npy'))
            result.append(rec)
    save(d/'reuse.json',dict(batch_init_ms=ms,rows=result))
    print('init',ms)
    for lane in (0,1):
        rows=[r for r in result if r['lane']==lane]
        for k in ('own','matched','one'):
            print(lane,k,np.mean([r['mae'][k] for r in rows]),np.percentile([r['ms'][k] for r in rows],[50,95]))


if __name__=='__main__':
    s=Path(sys.argv[1])
    test(s,s/'accel79/dojo104c')
