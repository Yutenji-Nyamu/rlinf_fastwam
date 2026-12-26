"""Package replayable 3-camera teacher episodes and the order-specific guidance for the viewer."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
A=Path(__file__).resolve().parent
M=A.parent;F=M/'round181order';O=A/'gallery'
def read(p):return json.loads(p.read_bytes())
def pack(target):
    key=target['key'];folder=F/'frames'/key
    r=read(folder/'pass.json');out=O/(key+'.npz')
    assert r['success'] and r['stable'] and r['world_error']==0
    n=r['n']
    assert n==target['n']==r['stop']
    imgs=np.load(folder/'rgb.npy',mmap_mode='r')
    assert imgs.shape==(n,3,240,320,3)
    cam=json.loads(str(np.load(M/'round174/films/129-0.npz')['meta']))['head']
    meta=dict(judge=r,guide=target,camera=cam,model=False,teacher='RoboTwin re-timed demonstration',
              order=['head','left_wrist','right_wrist'],view='image i is before command i, measured state i, next state i+1',
              state=['object_xyz','drawer_xyz','left_tcp_xyz','right_tcp_xyz','left_open','right_open'])
    if not out.exists():
        with np.load(folder/'execution.npz') as d:
            assert len(d['full_state'])==len(d['full_q'])==n+1 and len(d['commands'])==n
            np.savez_compressed(out.with_suffix('.tmp.npz'),**d,rgb=imgs,meta=json.dumps(meta,ensure_ascii=False))
        out.with_suffix('.tmp.npz').replace(out)
    return dict(name=out.name,bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),n=n)
if __name__=='__main__':
    keys=[k for k in read(F/'plan181.json')['order']if k['seed'] in [0,8,97]]
    assert len(keys)==9
    O.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5)as batch:report=list(batch.map(pack,keys))
    (O/'bundles.json').write_text(json.dumps(report,indent=2));print(report)
