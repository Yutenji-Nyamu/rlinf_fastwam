"""Isolate first-frame ghosting. Evaluate four empty plates without future observations."""
from pathlib import Path
import numpy as np
import json
from scipy.ndimage import gaussian_filter,maximum_filter,median_filter
import sim_trial_queue as s

def remove_ghosts(first, initial, current, plate, alt):
    # Changes to already-rendered geometry identify both the old footprint
    # and its destination. Use the reference only away from changed objects.
    changed=np.abs(initial.astype('i')-current).max(-1)>4
    def feather(r):
        return gaussian_filter(maximum_filter(changed.astype('f'),size=(1,2*r+1,2*r+1)),(0,3,3))[...,None]
    # Near background edges the empty plate can retain temporal history.
    blank=(current==plate).all(-1)[...,None]
    clean=np.where(blank,alt,current)
    def lerp(model,a):
        return np.rint(first*(1-a)+a*model).clip(0,255).astype('uint8')
    def fade(model,r):return lerp(model,feather(r))
    return dict(wide=fade(current,24),feather=fade(current,10),
                nohistory=clean,wideplate=fade(clean,24),nearplate=fade(clean,10))

def run(root):
    src=root/"round59/DE/spatial/worker"
    dest=root/"deghost/DE"
    w=dest/"spatial/worker"
    w.mkdir(parents=True,exist_ok=True)
    for name in ("measurement.json","observations.npz"):
        if not (w/name).exists():(w/name).symlink_to(src/name)
    z=np.load(src/"spatial-lod.npz")
    saved={k:z[k] for k in z.files if k.split('_')[1] in ('native','baked','raw','repeat','mixed','guard','fixed')}
    head=z["head_mixed"]
    first=z["head_native"][0]
    plate=z["head_plate"][0]
    # Diagnostic ceiling only: five *empty* native exposures from this scene.
    # No future exposure is used by the wide or feather variants.
    alt=np.median([np.load(src/f"usd/plate{t}.npz")["im0"] for t in (0,50,100,150,200)],axis=0).astype('uint8')
    variants=remove_ghosts(first,head[0],head,plate,alt)
    met={}
    for name,v in variants.items():
        saved["head_"+name]=v
        for side in ("left","right"):saved[side+"_"+name]=z[side+"_mixed"]
        delta=np.abs(v[1:].astype('f')-z["head_native"][1:])
        met[name]=dict(mae=float(delta.mean()),frame_mae=delta.mean((1,2,3)).tolist())
    (w/"metrics.json").write_text(json.dumps(met,indent=2))
    np.savez(w/"spatial-lod.npz",**saved)
    s.dojo_policy(5,dest,"refine")
