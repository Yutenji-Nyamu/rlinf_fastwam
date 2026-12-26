"""Offline diagnosis. Use logged states up to t to estimate the value of observing a held object.
Never use simulator labels as policy inputs or assume a fixed TCP offset measures slip exactly.
"""
import os,json
from pathlib import Path
import numpy as np

def test(m):
    os.nice(10)
    h=m.parent/'handoff174/style-selection159'
    read=lambda f:json.loads(f.read_bytes())
    labels={(x['label'].split('-')[4],x['style']):x['label']for x in read(h/'matrix175.json')['records']}
    trials=read(m/'round180watch/watch180_score.json')['trials']
    rescued={(str(v['seed']),str(v['t']),v['style']) for v in trials if v['official'] and not v['direct']}
    with np.load(m/'round179/h100.npz')as data:q,l,o,z,w=(data[k]for k in ['q','l','o','z','w'])
    opened=q[:,:,6]>.2
    valid=(o[:,1]-o[:,4]>.110)&~opened[:,0]&opened.any(1)&np.isfinite(o).all(1)&(z[:,2]=='90000')
    out=[]
    for i in np.flatnonzero(valid):
        seed,start,ck,style=z[i,:4]
        t=int(start)
        assert t>=10
        root=h/'rollouts'/labels[ck,style]/'formal/A'/('seed-'+seed)
        with np.load(root/'executed142.npz')as a:
            xyz=a['object_xyz'][t-10:t];tcp=a['left_tcp_xyz'][t-10:t];gr=a['grip'][t-10:t,0]
        r=(xyz-tcp)*1000.
        row={'seed':int(seed),'style':style,'t':t,'rescued':(seed,start,style)in rescued,'reason':z[i,5]}
        ahead=l[i,1:np.argmax(opened[i])+1]
        row.update(gap=float(np.linalg.norm(r[-1])),drift=float(np.linalg.norm(r[-1]-r[0])),
            dz=float(r[-1,2]-r[0,2]),width=float(gr[-1]),edge=float(w[i,0]),
            release_offset=float(np.linalg.norm((ahead[-1,:2]-o[i,[0,4]])*1000+r[-1,:2])),
            xyz_delta_mm=r[-1].tolist())
        out.append(row)
    assert len(out)==641 and sum(v['rescued']for v in out)==17
    return out
if __name__=='__main__':
    print(json.dumps(test(Path(__file__).resolve().parent.parent)))
