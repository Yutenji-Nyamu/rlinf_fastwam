"""Keep the untouched 0:4 native-control lanes separate from the 4:8 matched trials.
Use their own first image and approximate one small frame per policy decision.
"""
from pathlib import Path
from time import perf_counter_ns
import sys
import cv2
import numpy as np
from openpi import transforms
from sim_panels81 import RUNS
from sim_dojo104 import symmetric, read, save
from sim_dojo104_static import fuse


def benchmark(s, d):
    cv2.setNumThreads(1)
    resize = transforms.ResizeImages(224,224)
    def model(x):
        return resize({'image':{'x':x}})['image']['x']
    output=[]
    for name in RUNS:
        src=s/'accel65'/name/'case/worker'
        ids=read(src/'reset-audit.json')['layout_ids']
        ends=read(src/'progress.json')['counts']
        with np.load(src/'input0.npz') as f:
            first=f['main'][:4].copy()
        for t in range(50,700,50):
            if not (src/f'anchor{t}.npy').is_file():
                continue
            with np.load(src/f'input{t}.npz') as f:
                frames=f['main'][:4]
            for j in range(4):
                if t>=ends[j]:
                    continue
                orig=frames[j]
                low=symmetric(orig)
                tests={'original':lambda:model(orig),'direct':lambda:model(low),
                       'static':lambda:model(fuse(first[j],low))}
                views={}
                times={}
                for key in list(tests)[::(1 if len(output)%2 else -1)]:
                    before=perf_counter_ns()
                    views[key]=tests[key]()
                    times[key]=(perf_counter_ns()-before)/1e6
                mae={k:round(float(np.abs(v.astype('i2')-views['original']).mean()),6)
                     for k,v in views.items()if k!='original'}
                output.append(dict(run=name,step=t,row=j,layout=int(ids[j]),mae=mae,times=times))
    save(d/'holdout.json',output)
    print(len(output),sum(r['mae']['static']<r['mae']['direct'] for r in output))
    for k in tests:
        print(k, np.mean([r['mae'].get(k,0.) for r in output]),
              np.percentile([r['times'][k] for r in output],[50,95]))


if __name__=='__main__':
    s=Path(sys.argv[1])
    benchmark(s,s/'accel79/dojo104c')
