"""Ablate the static high-resolution first frame already consumed by sim_live65.

Only the in-block residual varies. The footprint and low-frequency anchor are fixed.
Changes are tallied both globally and on the area where the archived synthetic
renderer actually changed the image (proxy for a redrawn area, not segmentation).
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from openpi import transforms
from sim_dojo104 import symmetric, save, read


def compare(s, d):
    def up(x):
        return x.repeat(2,0).repeat(2,1)

    resize = transforms.ResizeImages(224,224)
    first = {}
    output = []
    for n,row in enumerate(read(d/'inputs.json')):
        p = s/'accel65'/row['run']/'case/worker'
        if p not in first:
            first[p] = np.load(p/'candidate0.npy')
            with np.load(p/'input0.npz') as f:
                assert np.array_equal(first[p],f['main'][4:])
        img_orig = first[p][row['row']-4]
        img_live = np.load(p/f"candidate{row['step']}.npy")[row['row']-4]
        with np.load(d/f'pair-{n:03d}.npz') as f:
            full=f['original']
            actual=f['ref']
            candidate=f['round_detail']
            estimated=f['interpolated']
        base=up(symmetric(full)).astype('i2')
        def residual(x):
            return x.astype('i2')-up(symmetric(x))
        orig = np.clip(base+residual(img_orig),0,255).astype('u1')
        patch = (np.any(img_orig != img_live,axis=2).astype('u1')*255)
        result = resize({'image':{'orig':orig,'area':np.repeat(patch[...,None],3,axis=-1)}})['image']
        mask = result['area'][...,0] > 0
        data = dict(index=n,affected=float(mask.mean()))
        for code,arr in [('live',candidate),('orig',result['orig']),('interp',estimated)]:
            err=np.abs(actual.astype('i2')-arr).mean(-1)
            data[code]=[float(err.mean()),float(err[mask].mean()) if mask.any() else 0.,
                        float(err[~mask].mean()) if (~mask).any() else 0.]
        output.append(data)
    save(d/'anchor.json',output)
    print('area',np.mean([r['affected'] for r in output]))
    for k in ('live','orig','interp'):
        print(k,np.mean([r[k] for r in output],axis=0),[sum(r['live'][i]<r[k][i]for r in output)for i in (0,1,2)])


if __name__=='__main__':
    s=Path(sys.argv[1])
    compare(s,s/'accel79/dojo104c')
