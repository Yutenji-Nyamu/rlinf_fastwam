"""Compare low approach and XY-offset gates with the original first chunk fall alerts.
q and l include the current state as row 0. The policy sees RGB-derived xy and FK;
the old decision label is only read as a reference in this script.
"""
from pathlib import Path
import json
import numpy as np
here=Path(__file__).resolve().parent
with np.load(here.parent/'round179/h100.npz')as data:
    tags=data['z']
    mask=(tags[:,1]=='0')&(tags[:,2]=='90000')
    q,l,xy,z=[data[k][mask]for k in ('q','l','xy','z')]
assert len(q)==768
close=q[:,:,6]<.8
t=np.argmax(close,axis=1)
dist=np.linalg.norm(l[np.arange(len(q)),t,:2]-xy,axis=1)*1000
height=l[:,:,2].min(1)
assert np.all(close.any(1))
y=np.isin(z[:,6],['prefix','regenerated'])&(z[:,5]=='fall')
rows=[dict(seed=int(z[i,0]),style=z[i,3],first_stop=int(z[i,7]),z_mm=round(float(height[i])*1000,3),
       horizontal_mm=round(float(dist[i]),3))for i in np.flatnonzero(y)]
def compare(trigger):
    return dict(fires=int(trigger.sum()),agrees_on_fall=int((trigger&y).sum()),other=int((trigger&~y).sum()))
out=dict(total=len(z),available_xy=int(np.isfinite(dist).sum()),fall=rows,
         z_lt_m={str(x):compare(height<x)for x in [.745,.751,.760]},
         offset_gt_mm={str(x):compare(dist>x)for x in [10,15,20,25]})
print(out)
(here/'vision181_entry.json').write_text(json.dumps(out,indent=1)+'\n')
