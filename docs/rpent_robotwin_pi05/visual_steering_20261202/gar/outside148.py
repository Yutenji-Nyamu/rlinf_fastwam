"""Reproject the original recorded action-space targets without clipping the image boundaries."""
from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
root=here.parent/'one-selection143'
labels={a['step']:a['label'] for a in json.loads((root/'candidates-all.json').read_bytes())if a['mode']=='reactive'}
out={}
for name in json.loads((here/'films148.json').read_bytes()):
    w,s=map(int,name.split('-'))
    folder=root/'rollouts'/labels[w*1000]/'formal/A'/f'seed-{s}'
    ini=json.loads((folder/'initial.json').read_bytes())
    cam=ini['camera']
    P=np.asarray(cam['intrinsic_K'])@np.asarray(cam['extrinsic_cv'])[:3]
    # The jaw cue refers to the measured TCP at the time it should open.
    with np.load(folder/'executed142.npz')as data:
        v=np.vstack((ini['tcp']['left'],data['left_tcp_xyz']))
        pts=np.c_[v,np.ones(len(v))]@P.T
        assert np.min(pts[:,2])>0
        xy=(pts[:,:2]/pts[:,2:]).round(3)
    out[name]=dict(projection=P.tolist(),outside_tcp={int(k):p.tolist()for k,p in enumerate(xy)if not(0<=p[0]<320 and 0<=p[1]<240)})
(here/'outside148.json').write_text(json.dumps(out))
print('outside',len(out),sum(len(r['outside_tcp'])for r in out.values()))
