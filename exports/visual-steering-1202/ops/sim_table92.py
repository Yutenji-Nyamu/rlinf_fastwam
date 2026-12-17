"""Test on difficult observations and deterministic controls. Only use reset RGB,
an empty desk, cached surface colours and current poses in the rendering function."""
import sys,time,json
from pathlib import Path
import numpy as np
import sim_regions82 as bench
from sim_plate84 import reset,labels,expand


def render(out,key,synthetic):
    from sim_dojo75 import gbuffer
    run,t,i,layout=key
    src=out.parents[1]
    p=src/'accel65'/run/'case/worker'
    plate,first,cam,initial,old,geo=reset(src,p,i)
    with np.load(p/f'input{t}.npz')as f:
        pose=f[f'physics{i}']
        assert np.allclose(cam,f['view'][i-4])
    start=time.perf_counter()
    front,board=labels(geo,pose,cam)
    visible=board&(front<0)
    raw=gbuffer(geo,pose,cam,480,640)
    behind=(raw>=1)&(raw<=4)&visible
    exposed=visible&((old>=1)&(old<=4))
    # Restore only exposed/occluded desktop. Respect every dynamic foreground pixel.
    hidden=expand(behind,7)&visible
    uncovered=expand(exposed,8)&visible
    substitute=np.where((old<0)[...,None],first,plate)
    mask=hidden|uncovered
    t0=time.perf_counter()
    idx=f"{run.replace('/','-')}-{i}-{t}"
    tex=synthetic.copy()
    with np.load(out.parent/'surface83'/f'{idx}.npz')as z:
        tex.reshape(-1,3)[z['index']]=z['color']
    allowed=(front>=1)&(front<=4)
    tex=np.where(allowed[...,None],tex,synthetic)
    def apply(rgb,m):return np.where(m[...,None],substitute,rgb)
    views=dict(hidden=apply(synthetic,hidden),desk=apply(synthetic,mask),surface=tex,both=apply(tex,mask))
    for v in views.values():assert np.array_equal(v[~(allowed|mask)],synthetic[~(allowed|mask)])
    return views,dict(hidden=int(hidden.sum()),uncovered=int(uncovered.sum()),
        surface=int(np.any(tex!=synthetic,2).sum()),geometry_ms=round(1000*(t0-start),2))


def challenge(out):
    previous=[r for f in sorted((out.parent/'receiver87').glob('part-*.json'))for r in json.loads(f.read_bytes())]
    origin=bench.paths
    def ordered(s):
        keys=list(origin(s))
        assert keys==[(r['source'],r['step'],r['row'],r['layout'])for r in previous]
        change=[k for k,r in zip(keys,previous)if r['full']['rms']>10]
        other=[k for k in keys if k not in change]
        assert len(change)==13
        controls=[other[j]for j in np.linspace(0,len(other)-1,11,dtype=int)]
        return change+controls+[k for k in other if k not in controls]
    bench.paths=ordered
    bench.main(out,24,render)


if __name__=='__main__':challenge(Path(sys.argv[1]))
