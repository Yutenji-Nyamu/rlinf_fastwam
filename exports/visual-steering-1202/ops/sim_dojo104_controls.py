"""CPU controls for the spatial residual Dojo test, using the same archived captures.
No reselected frames, model state or score reuse.
"""
from pathlib import Path
import sys
import time
from PIL import Image
import numpy as np
from openpi import transforms
from sim_dojo104 import symmetric, half, save, read


def box_stages(x):
    x = x.astype('i2')
    rows = (x[:,::2] + x[:,1::2] + 1)//2
    return ((rows[::2]+rows[1::2]+1)//2).astype('u1')


def measure(s,d):
    resize = transforms.ResizeImages(224,224)
    def up(x):
        return x.repeat(2,0).repeat(2,1)

    def restore(small,detail):
        return np.clip(up(small).astype('i2')+detail.astype('i2')-up(symmetric(detail)),0,255).astype('u1')

    runs=read(d/'inputs.json')
    t0=time.perf_counter()
    output=[]
    for i,row in enumerate(runs):
        with np.load(d/f'pair-{i:03d}.npz') as f:
            full=f['original']
            target=f['ref']
        p=s/'accel65'/row['run']/'case/worker'
        synth=np.load(p/f"candidate{row['step']}.npy",mmap_mode='r')[row['row']-4].copy()
        small=symmetric(full)
        pil=half(full,False)
        assert np.array_equal(pil,box_stages(full))
        assert np.array_equal(half(synth,False),box_stages(synth))
        mean = full.reshape(240,2,320,2,3).mean((1,3))
        bias = dict(pil=float(np.mean(pil-mean)),even=float(np.mean(small-mean)))
        local=np.asarray(Image.fromarray(small).resize((640,480),Image.Resampling.BILINEAR))
        # Negative controls for resampling vs. actually aligned surface detail.
        images = dict(plain=up(small), spatial=restore(small,synth),
                      shifted=restore(small,np.roll(synth,16,axis=1)),
                      interpolated=restore(small,local), oracle=restore(small,full))
        inputs=resize({'image':images})['image']
        err={k:round(float(np.mean(np.abs(x.astype('i2')-target))),6) for k,x in inputs.items()}
        assert err['spatial']==row['mae']['round_detail'] and err['oracle']==0
        assert err['interpolated'] == row['mae']['interpolated']
        output.append(dict(index=i,bias=bias,mae=err))
    save(d/'controls.json',output)
    for name in ('mae','bias'):
        for k in output[0][name]:
            values=[r[name][k] for r in output]
            print(k, round(float(np.mean(values)),6),
                  sum(r['mae']['spatial'] < r['mae'][k] for r in output) if name=='mae' else '')
    print('finished',len(output),'wall',round(time.perf_counter()-t0,1),flush=True)


if __name__=='__main__':
    s=Path(sys.argv[1])
    measure(s,s/'accel79/dojo104c')
