"""Single native 640 initial head + 320 subsequent anchors, CPU experiment only.
Choose between historical subpixel detail and current interpolated detail using
only two low-resolution images. Do not inspect the full current RGB or action.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from openpi import transforms
from sim_dojo104 import symmetric, read, save


def fuse(start, low):
    def up(x):
        return x.repeat(2,0).repeat(2,1)
    def edge(x):
        return x.astype(np.int16) - up(symmetric(x))
    drift = (low.astype('f')-symmetric(start))**2
    # Compare 3x3 low-res patches. The two sources have equal weight at
    # 8/255 RMS; use the same scale for every layout and time.
    power = cv2.blur(drift.mean(-1), (3,3))
    weight = up(64./(64.+power))[...,None]
    now = np.asarray(Image.fromarray(low).resize((640,480),Image.Resampling.BILINEAR))
    high = edge(start)*weight + edge(now)*(1.-weight)
    return np.clip(np.rint(up(low)+high),0,255).astype(np.uint8)


def prepare(s, d):
    cv2.setNumThreads(1)
    resize = transforms.ResizeImages(224,224)
    first = {}
    output = []
    for n,row in enumerate(read(d/'inputs.json')):
        p = s/'accel65'/row['run']/'case/worker'
        if p not in first:
            with np.load(p/'input0.npz') as f:
                first[p]=f['main'][4:]
        orig = first[p][row['row']-4]
        with np.load(d/f'pair-{n:03d}.npz') as f:
            low=symmetric(f['original'])
            full=fuse(orig,low)
            x=resize({'image':{'x':full}})['image']['x']
            np.save(d/f'static-{n:03d}.npy',x)
            diff=x.astype(np.int16)-f['ref']
        output.append(dict(index=n,mae=float(np.abs(diff).mean()),
                           bias=float(diff.mean()),exact=float((diff==0).all(-1).mean())))
    save(d/'static.json',output)
    print('static',len(output),np.mean([r['mae'] for r in output]))
    for k in ('round_detail','round_once','interpolated'):
        print(k,sum(r['mae']<q['mae'][k] for r,q in zip(output,read(d/'inputs.json'))))


if __name__=='__main__':
    root=Path(sys.argv[1])
    prepare(root,root/'accel79/dojo104c')
