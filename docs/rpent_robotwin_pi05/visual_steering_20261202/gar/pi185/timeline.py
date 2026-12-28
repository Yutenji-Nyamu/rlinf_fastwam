"""Audit 0/40/80/120/160 labels by physical trajectory before any teacher computation."""
import numpy as np
import json
from pathlib import Path
H=Path(__file__).resolve().parents[2]/'handoff182'
X=H/'x185';D=H/'pi185'
def measure():
    lookup=np.load(X/'lookup.npy',mmap_mode='r')
    draw=np.load(D/'draws64.npy',mmap_mode='r')
    source,frame,_,key=lookup.T
    take=np.unique(draw)
    assert (source[take]>=0).all()
    # The compact index is per physical image. Text variants, speed flags and duplicate prompts share it.
    selected=np.flatnonzero(key>=0)
    _,first=np.unique(key[selected],return_index=True)
    keys=selected[first]
    assert (key[keys]==np.arange(599683)).all()
    assert np.array_equal(lookup[selected,:2],lookup[keys[key[selected]],:2])
    src=source[keys];ts=frame[keys]
    assert (np.diff(src)>=0).all() and np.all((np.diff(src)!=0)|(np.diff(ts)==1))
    ends=np.r_[np.flatnonzero(np.diff(src))+1,len(src)]
    assert len(ends)==2713
    remaining=ends[src]-np.arange(len(keys))-1
    left=remaining[key[take]]
    weights=np.bincount(draw,minlength=len(lookup))[take]
    offsets=np.arange(5)*40
    mask=left[:,None]>=offsets[None]
    w=.9**np.arange(5)*mask
    summary=dict(offsets=offsets.tolist(),rows=int(weights.sum()),eligible=(mask.T@weights).tolist(),
        mean_weight=((w/w.sum(1,keepdims=True)).T@weights/weights.sum()).tolist(),
        full_windows=int((weights*(left>=160)).sum()),unique_frames=len(keys),distinct=len(take),
        triples_BF16_2048_GiB=len(keys)*48*2048*2/2**30)
    np.save(D/'physical.npy',keys)
    np.save(D/'last.npy',remaining)
    (D/'timeline.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':measure()
