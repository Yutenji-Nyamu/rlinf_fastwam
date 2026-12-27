"""Freeze a clean-workcell camera calibration, not a per-seed object lookup."""
from pathlib import Path
import sys,json
import numpy as np
from observations177 import rail
from vision108 import ObjectRGB

def calibrate(history,out):
    samples=sorted((history/'rollouts').glob('*/formal/A/seed-*/input-0000.npz'))
    shots=[];names=[]
    for f in samples:
        if f.parent.name in names:continue
        if not shots:cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
        with np.load(f)as z:shots.append(z['head'])
        names.append(f.parent.name)
        if len(names)==32:break
    assert len(shots)==32
    bg=ObjectRGB.fit(shots)
    np.savez(out,background=bg.background,camera=json.dumps(cam),sources=names)

def locate(reset,calibration):
    with np.load(calibration)as f:
        finder=ObjectRGB(f['background']);camera=json.loads(f['camera'].item())
    xy=finder.locate(reset,camera)
    drawer=rail(reset,camera)
    handle=drawer+np.array([0.,-.082,.110])
    assert np.isfinite(xy).all() and np.isfinite(drawer).all()
    return dict(object=np.r_[xy,.741],handle=handle,drawer=drawer)
if __name__=='__main__':
    history,data=map(Path,sys.argv[1:3])
    cal=data/'workcell.npz'
    calibrate(history,cal)
    for f in sorted((data/'inputs').glob('*.npz')):
        head=np.load(f)['rgb'][0]
        info=locate(head,cal)
        # Accuracy audit only. Never copied into the calibration.
        gt=np.load(f.with_name(f.stem+'-diag.npy'))
        print(f.stem,np.round(info['object'],4),np.round(info['handle'],4),
              'errors (mm)',np.round(1000*(info['object']-gt[-8:-5]),1),np.round(1000*(info['drawer']-gt[-5:-2]),1))
