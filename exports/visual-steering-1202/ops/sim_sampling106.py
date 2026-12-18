"""Sensitivity of RoboDojo 320-head candidate to the camera sampling footprint.
Use saved original-camera lanes only. Does not start Isaac Sim.
"""
from pathlib import Path
import sys, os
import cv2
import numpy as np
from openpi import transforms
from sim_panels81 import RUNS
from sim_dojo104 import symmetric, read, save
from sim_dojo104_static import fuse


def benchmark(out):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    root=out.parents[1]
    cv2.setNumThreads(1)
    resize=transforms.ResizeImages(224,224)
    def convert(frame):
        return resize({'image':{'x':frame}})['image']['x'].astype(np.int16)
    def err(a,b):
        return float(np.abs(a-b).mean())
    rows=[]
    for name in RUNS:
        d=root/'accel65'/name/'case/worker'
        ids=read(d/'reset-audit.json')['layout_ids']
        lengths=read(d/'progress.json')['counts']
        with np.load(d/'input0.npz') as a:
            first=a['main'][:4].copy()
        for step in range(50,700,50):
            if not (d/f'anchor{step}.npy').is_file():continue
            with np.load(d/f'input{step}.npz') as a:
                current=a['main'][:4]
            for lane,img in enumerate(current):
                if step>=lengths[lane]:continue
                orig=convert(img)
                ref=first[lane]
                record=dict(run=name,step=step,layout=int(ids[lane]))
                for k,low in [('avg',symmetric(img))]+[(f'p{r}{c}',img[r::2,c::2].copy()) for r in (0,1)for c in (0,1)]:
                    record[k]=[err(convert(low),orig),err(convert(fuse(ref,low)),orig)]
                rows.append(record)
    assert len(rows)==175
    result={}
    for k in ('avg','p00','p01','p10','p11'):
        errors=np.array([r[k] for r in rows])
        result[k]=dict(n=len(rows),mean=errors.mean(axis=0).tolist(),p95=np.quantile(errors,.95,axis=0).tolist(),wins=int((errors[:,1]<errors[:,0]).sum()))
    save(out/'sampling.json',result)
    print(result,flush=True)

if __name__=='__main__':benchmark(Path(sys.argv[1]))
