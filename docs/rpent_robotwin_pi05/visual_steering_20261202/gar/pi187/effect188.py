"""Finger-pad and gripper errors on actual edited drafts, never as policy observations."""
import json,sys,gzip
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
H=R.parents[1]/'handoff182'
A=H/'astra187'
sys.path.insert(0,str(A))
from pack187 import pose
from tools183 import link
from arm183 import angular
O=A/'v2/serial187/ten-mid-gar187-five-50000'
keys=json.loads((O/'keys.json').read_bytes())
data={}
for key in keys:
    d=O/key
    r=json.loads((d/'result.json').read_bytes())
    ans=[]
    for i,h in enumerate(r['history']):
        row=[]
        fr=np.load(d/f'frame-{i:03d}.npy')
        to=np.load(d/f'applied-{i:03d}.npy')
        mask={(v['slot'],v['offset'])for v in h['commit']['goals']}
        if h['answer']['decision']=='edit':
            for v in h['answer']['edits']:
                k=v['slot'];ix=int(v['arm']=='right');typ=v['target']
                off=ix*7+int(typ=='opening')*6
                value=np.asarray(v['values'])
                def dist(traj):
                    p,r,g=pose(ix,traj[k-1].reshape(2,7)[ix])
                    if typ=='xyz':return 1000*np.linalg.norm(value-p)
                    if typ=='opening':return abs(value[0]-np.clip(g,0,1))
                    return 180/np.pi*np.linalg.norm(angular(r@link(*value).T))
                row.append([int((k,off)in mask),round(float(dist(fr)),4),round(float(dist(to)),4)])
        ans.append(row)
    data[key]=ans
with gzip.open(R/'effect188.json.gz','wt')as f:json.dump(data,f,allow_nan=False)
print('keys',len(data),sum(len(x)for x in data.values()),sum(len(r)for x in data.values()for r in x))
