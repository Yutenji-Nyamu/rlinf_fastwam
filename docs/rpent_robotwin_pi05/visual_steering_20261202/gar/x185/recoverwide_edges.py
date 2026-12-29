"""Offline step-size comparison of issued 124 commands and the prior 86 physically accepted corrections."""
from recoverwide import D,H,load,read,save,digest
from recoverwide_check import encoder
from recoverwide_action import aligned
import xdata,arm183,os
from pathlib import Path
import numpy as np

def compare(r,group,fk,encode,low,high):
    k=r['key'];t=r['t'];s=r['seed'];cut=int(r['starts'][0]);n=int(r['stop'])
    if group=='new':
        f=D/'candidate'/(k+'.npz')
        if not f.exists():f=D/'frames'/k/'execution.npz'
        raw=load(f)
        q=raw['q'];a=raw['act']
        ob,goal=aligned(r,raw,fk,encode,'issued')
        u=read(D/'issued'/(k+'.json'))
        assert u['encoded']==digest(goal)and u['observed']==digest(ob)
    else:
        folder=Path(r['folder'])
        with np.load(folder/'execution.npz')as f:a=f['act']
        q=np.load(folder/'q.npy')
    assert a.shape[1]==q.shape[1]==14 and len(q)==len(a)+1 and len(a)>=n
    q=q[cut:n].astype(float);a=a[cut:n].astype(float)
    init=fk.ee(q).reshape(-1,2,8);goal=fk.ee(a).reshape(-1,2,8)
    delta=np.linalg.norm(goal[:,:,:3]-init[:,:,:3],axis=2)*1000
    rot=np.degrees(2*np.arccos(np.clip(abs(np.sum(goal[:,:,3:7]*init[:,:,3:7],axis=2)),0,1)))
    d=abs(a-q).reshape(-1,2,7)[:,:,:6]
    grip=a[:,[6,13]]
    projected=a.reshape(-1,2,7)[:,:,:6]
    excess=np.maximum(0,np.maximum(projected-high,low-projected))
    z=np.stack([delta,rot,d.max(2),excess.max(2)],axis=2)
    row=dict(t=t,seed=s,n=n,cut=cut,key=k)
    for col,name in enumerate(('translation_mm','rotation_deg','max_joint_rad','outside_rad')):
        idx=np.unravel_index(z[:,:,col].argmax(),z.shape[:2])
        row[name]=dict(max=float(z[:,:,col].max()),at=cut+int(idx[0]),hand=int(idx[1]),
                       start=float(z[0,:,col].max()),last=float(z[-1,:,col].max()))
    return row,z.max(1)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    fk=xdata.FK();encode=encoder();arms=arm183.load(xdata.KIN)
    bounds=[np.stack([getattr(a,b)for a in arms])for b in ('lo','hi')]
    totals={}
    for group,source in (('new',D/'frozen.json'),('old',H/'recovery185/pi185-candidate.json')):
        items=[];z=[]
        for r in read(source)['items']:
            row,val=compare(r,group,fk,encode,*bounds)
            items.append(row);z.append(val)
        a=np.concatenate(z)
        result=dict(frames=len(a),items=items)
        for col,name in enumerate(('translation_mm','rotation_deg','max_joint_rad','outside_rad')):
            v=a[:,col];result[name]=dict(zip(('p50','p95','p99','p999','peak'),np.quantile(v,[.5,.95,.99,.999,1]).tolist()))
        totals[group]=result
        print(group,len(items),len(a),*[result[key]for key in ('translation_mm','rotation_deg','max_joint_rad','outside_rad')],flush=True)
    assert totals['new']['frames']==22226 and totals['old']['frames']==18001
    save(D/'edges.json',totals)
if __name__=='__main__':main()
