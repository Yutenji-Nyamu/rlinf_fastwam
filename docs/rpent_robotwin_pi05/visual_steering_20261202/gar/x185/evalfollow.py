"""Frozen 182 intervention protocols scored in physical TCP coordinates for X-GAR."""
from pathlib import Path
import json, os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation
from infer185 import X, BASE, sparse, decode
sys.path.insert(0,str(X.parent/'five182'))
from pairs182 import cases as pairs
from world182 import write

def cases(mode):
    """Keep the exact 182 iterator. X-VLA's venv ships Zstd via Arrow."""
    from importlib.util import find_spec
    if find_spec('zstandard'):
        yield from pairs(mode)
        return
    from types import SimpleNamespace
    from pyarrow import decompress
    class Pixels:
        def __init__(self,p):
            self.offset=np.load(p/'offsets.npy')
            self.path=p/'rgb.zst'
        def __getitem__(self,t):
            start,stop=self.offset[t:t+2]
            with self.path.open('rb',buffering=0) as f:
                data=os.pread(f.fileno(),int(stop-start),int(start))
            rgb=decompress(data,decompressed_size=3*240*320*3,codec='zstd')
            return np.frombuffer(rgb,np.uint8).reshape(3,240,320,3)
    previous=sys.modules.get('frames182')
    sys.modules['frames182']=SimpleNamespace(Pixels=Pixels)
    try:
        yield from pairs(mode)
    finally:
        if previous is None:sys.modules.pop('frames182',None)
        else:sys.modules['frames182']=previous

def pose(ee,hand):
    ee=ee.reshape(-1,2,8)[:,hand]
    # Physical convention is wxyz. The network's training codec has a separate convention.
    rot=Rotation.from_quat(np.roll(ee[:,3:7],-1,axis=1))
    return ee[:,:3]+.12*rot.as_matrix()[:,:,0],rot

def diff(a,b):
    return b[0]-a[0],(b[1]*a[1].inv()).as_rotvec()

def gain(x,y):
    x,y=x.ravel(),y.ravel()
    denom=float(y@y)
    return float(x@y/denom) if denom>1.e-12 else None

def metrics(ref,j,paths,pred):
    n=min(map(len,paths.values()))
    hand=ref['col']//7
    def response(k):
        true={u:pose(paths[u][:n],k) for u in (0,1)}
        got={u:pose(pred[u][:n],k) for u in (0,1)}
        d=diff(true[0],true[1])
        p=diff(got[0],got[1])
        other=np.arange(n)!=j
        r={}
        for i,(label,scale) in enumerate([('mm',1000.),('deg',180/np.pi)]):
            r[label]=dict(target_gap=float(np.linalg.norm(d[i][j])*scale),
                   predicted_gap=float(np.linalg.norm(p[i][j])*scale),
                   target_gain=gain(p[i][j],d[i][j]),other_gain=gain(p[i][other],d[i][other]),
                   mean_error=float(np.mean([np.linalg.norm(diff(true[u],got[u])[i][j]) for u in (0,1)])*scale))
        return r
    return dict(ref,valid=n,hand=response(hand),partner=response(1-hand))

def run(ckpt,folder,revision):
    import torch
    from xmodel import Engine,features
    from PIL import Image
    from xdata import FK
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    engine=Engine(BASE/'base',ckpt,device='cpu')
    fk=FK(BASE/'kinematics.npz')
    results=[];outputs={}
    noise=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    for ref,j,arm,rgb,state,paths in cases('joint'):
        n=len(paths)+1
        goals=[sparse(fk,[])]+[sparse(fk,[dict(slot=j+1,offset=arm.start,values=p[j,arm])]) for p in paths.values()]
        g,bits=map(np.stack,zip(*goals))
        with torch.inference_mode():
            batch=engine.proc([Image.fromarray(v) for v in rgb],ref['text'])
            assert batch['image_mask'].all()
            ctx=features(engine.base,batch['input_ids'],batch['image_input'])
            pred=engine.from_features(tuple(t.expand(n,-1,-1) for t in ctx),
                        np.repeat(fk.ee(state).reshape(1,16),n,0),np.repeat(noise,n,0),g,bits)
        assert pred.shape==(n,160,20) and np.isfinite(pred).all()
        decoded=decode(pred).reshape(n,160,16)
        assert np.isfinite(decoded).all()
        levels=['free',*paths]
        for k,v in zip(levels,pred):outputs[ref['name']+'-'+str(k)]=v.copy()
        rows=dict(zip(levels,decoded))
        results.append(metrics(ref,j,{k:fk.ee(q) for k,q in paths.items()},rows))
        if len(results)%20==1:print('follow',len(results),len(outputs),ref['name'],flush=True)
    assert len(outputs)==3215 and len(results)==778
    summary={}
    for key in sorted({'all',*(r['stage'] for r in results)}):
        rows=[r for r in results if key=='all' or r['stage']==key]
        summary[key]=dict(n=len(rows))
        for unit in ('mm','deg'):
            for field in ('target_gain','other_gain','mean_error'):
                values=[v['hand'][unit][field]for v in rows if v['hand'][unit][field] is not None]
                summary[key][unit+'_'+field]=dict(n=len(values),median=float(np.median(values))if values else None)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'raw.npz',**outputs)
    report=dict(revision=revision,groups=len(results),outputs=len(outputs),rows=results,summary=summary,
                horizon=160,noise_seed=143,space='TCP')
    json.dumps(report,allow_nan=False)
    write(folder/'report.json',report)
    write(folder/'done.json',dict(revision=revision,time=time.time(),groups=len(results),outputs=len(outputs)))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
