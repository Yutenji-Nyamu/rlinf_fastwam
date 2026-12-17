"""Fixed B8 Dojo policy test. Distinguish a native 320-pixel anchor from adding SpatialRT high frequencies."""
import sys
from pathlib import Path
from PIL import Image
import numpy as np
import sim_regions82 as bench

def coarse(a):
    assert a.shape==(480,640,3) and a.dtype==np.uint8
    thumb=Image.fromarray(a).resize((320,240),Image.Resampling.BOX)
    return np.asarray(thumb.resize((640,480),Image.Resampling.BILINEAR))

def trial(out,key,synthetic):
    run,t,i,_=key
    p=out.parents[1]/'accel65'/run/'case/worker'
    with np.load(p/f'input{t}.npz')as f:head=f['main'][i]
    low=coarse(head)
    mixed=(low.astype(np.int16)+synthetic-coarse(synthetic)).clip(0,255).astype(np.uint8)
    return dict(low=low,mixed=mixed),{}

def run(out,rank):
    source=bench.paths
    def order(s):
        rows=list(source(s))
        k=rank*64
        return rows[k:]+([rows[-1]]*4+rows[:k-4] if rank==2 else rows[:k])
    bench.paths=order
    bench.main(out,min(64,180-rank*64),trial)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
