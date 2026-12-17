"""Test exact static tile reuse at RoboTwin policy calls. No CUDA or simulation."""
import os,sys
from pathlib import Path

import cv2
import numpy as np
from openpi import transforms
from sim_bake86 import Camera, ROOT, SEEDS, reference, packet
from sim_cpu79 import save


def any_tile(mask,tile=16):
    h,w=mask.shape
    return mask.reshape(h//tile,tile,w//tile,tile).any((1,3))


def model(frame):
    return transforms.ResizeImages(224,224)({'image':{'head':frame}})['image']['head']


def main(folder):
    assert os.sched_getaffinity(0)<=set(range(32,64)) and os.getpriority(os.PRIO_PROCESS,0)==19
    camera=Camera(False)
    records=[]
    for seed in SEEDS:
        with np.load(ROOT/f'loop86/{seed}.npz') as f:
            poses,eye,times=[f[k] for k in ('body','eye','step')]
        last=None
        for j,t in enumerate(times):
            native=packet(reference(seed)/f'input-{t:04d}.npz')
            assert native.shape==(3,240,320,3)
            links,cams=camera.pose(poses[j],eye[j])
            _,depth=camera.background(links,cams,'baked')
            tags,_,_=camera.visibility(links,cams,depth)
            foreground=tags[0]>=0
            shadow=camera.shadow(links,None)
            if last is not None:
                previous,oldfg,oldshadow=last
                changed=(native!=previous).any(-1)
                ref=model(native[0])
                record=dict(seed=seed,step=int(t),
                    exact_tiles=[int((~any_tile(x)).sum()) for x in changed],
                    exact_pixels=[int((~x).sum()) for x in changed])
                geom=foreground|oldfg
                light=geom|(shadow!=oldshadow)
                for size in (8,16):
                    record[f'upper_{size}']=int((~any_tile(changed[0],size)).sum())
                for label,region in [('geometry',geom),('lighting',light),('margin',cv2.dilate(light.astype('u1'),np.ones((17,17),'u1'))>0)]:
                    fresh=any_tile(region)
                    mask=fresh.repeat(16,0).repeat(16,1)
                    blended=np.where(mask[...,None],native[0],previous[0])
                    err=np.abs(model(blended).astype('f')-ref)
                    difference=np.abs(previous[0].astype('i')-native[0]).max(-1)
                    altered={str(k):int((~fresh&any_tile(difference>k)).sum()) for k in (1,2,4,8,16)}
                    record[label]=dict(raw_above=altered,
                        model_above={str(k):int((err>k).any(-1).sum())for k in (1,2,4,8,16)},reused=int((~fresh).sum()),changed_tiles=int((~fresh&any_tile(changed[0])).sum()),
                        modified_model_pixels=int((err>0).any(-1).sum()),max_error=int(err.max()))
                records.append(record)
            last=(native,foreground,shadow)
    assert len(records)==74
    save(folder/'tile-audit.json',records)
    print('views',len(records),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
