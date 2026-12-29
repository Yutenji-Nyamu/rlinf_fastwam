"""Check object and wrist dynamics of the admitted original motions, independently of X rounding tests."""
from recoverwide import H,D,read,save,digest
from pathlib import Path
import numpy as np
import os

def audit(r,source):
    t,s=r['t'],r['seed'];k=r['key'];cut=r['starts'][0];n=r['stop']
    f=D/'candidate'/(k+'.npz') if source=='new'else Path(r['folder'])/'execution.npz'
    if source=='new'and not f.is_file():f=D/'frames'/k/'execution.npz'
    with np.load(f,allow_pickle=False)as z:
        w=z['w'][cut:n+1]
        a=z['act'][cut:n]
        if source=='new':
            assert digest(z['act'])==r['control'] and digest(a)==r['suffix']
            assert z['after'].shape==w[-1].shape
            after=z['after']
        else:after=None
    assert len(w)==n-cut+1 and w.shape[1]>=4 and np.isfinite(w).all()
    obj=w[:,:-2,:];hands=w[:,-2:,:]
    move=1000*np.linalg.norm(np.diff(obj,axis=0),axis=2)
    tcp=1000*np.linalg.norm(np.diff(hands,axis=0),axis=2)
    op=a[:,[6,13]];clip=np.abs(op-np.clip(op,0.,1.))
    result=dict(t=t,seed=s,key=k,n=n,cut=cut,
                min_z_mm=float(np.min(obj[:,:,2])*1000),max_z_mm=float(np.max(obj[:,:,2])*1000),
                height_mm=np.round(1000*(obj[:,:,2].max(0)-obj[0,:,2])).astype(int).tolist(),
                obj_step=float(move.max()),obj_step_at=int(cut+move.max(1).argmax()),
                tcp_step=float(tcp.max()),tcp_step_at=int(cut+tcp.max(1).argmax()),
                normalized_change=int((clip>.01).sum()),max_goal_change=float(clip.max()))
    if after is not None:
        assert np.isfinite(after).all()
        result['settle_move_mm']=float(np.max(np.linalg.norm(after[:-2]-obj[-1],axis=1))*1000)
    return result,np.stack([move.max(1),tcp.max(1)],axis=1)
def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    doc={}
    for group,f in [('new',D/'frozen.json'),('old',H/'recovery185/pi185-candidate.json')]:
        pairs=[audit(r,group) for r in read(f)['items']]
        data=np.concatenate([v for _,v in pairs])
        doc[group]=dict(items=[r for r,_ in pairs],frames=len(data),
                        quantiles=[.5,.95,.99,.999,1.],object_tcp_mm=np.quantile(data,[.5,.95,.99,.999,1.],axis=0).tolist())
        print(group,doc[group]['object_tcp_mm'],flush=True)
    save(D/'motion.json',doc)
if __name__=='__main__':main()
