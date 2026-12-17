"""Full matched cohort for the visible-bottle-only SpatialRT candidate.
Use original B8 grouping on all three shards. No current RGB guides the correction.
"""
from pathlib import Path
import sys
import numpy as np
from sim_table92 import bench,reset,labels


def visible_surface(out,key,synthetic):
    run,t,i,_=key
    src=out.parents[1]
    p=src/'accel65'/run/'case/worker'
    _,_,cam,_,_,geo=reset(src,p,i)
    with np.load(p/f'input{t}.npz')as f:
        pose=f[f'physics{i}']
        assert np.allclose(cam,f['view'][i-4])
    front,_=labels(geo,pose,cam)
    idx=f"{run.replace('/','-')}-{i}-{t}"
    changed=synthetic.copy()
    with np.load(out.parent/'surface83'/f'{idx}.npz')as z:
        flat=z['index']
        nearest=front.ravel()[flat]
        use=(nearest>=1)&(nearest<=4)
        changed.reshape(-1,3)[flat[use]]=z['color'][use]
    return dict(surface=changed),dict(updated=int(use.sum()),excluded=int((~use).sum()))


def run(out,shard):
    offset=(0,64,128,176)[shard]  # 3 also allows the final partial batch to be run alone
    origin=bench.paths
    def order(s):
        keys=list(origin(s))
        rows=keys[offset:]
        # Match the original unsharded runner's last partial batch.
        if offset>=128:
            rows=rows+[rows[-1]]*4
        return rows+keys[:180-len(rows)]
    bench.paths=order
    bench.main(out,min(64,180-offset),visible_surface)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
