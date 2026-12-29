"""Quantify registered vs command labels across the 124 new suffixes, by arm and by terminal step."""
from pathlib import Path
from recoverwide import D,H,load,save,digest,read
from recoverwide_action import aligned
from recoverwide_check import encoder
from scipy.spatial.transform import Rotation
from collections import Counter
import numpy as np
import os,xdata

def data(r,fk,encode):
    k=r['key'];cut,n=r['cut'],r['n'];src=D/'candidate'/(k+'.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz'
    raw=load(src);q=raw['q'];cmd=raw['act'];assert digest(cmd)==r['control']
    state,goal=aligned(r,raw,fk,encode)
    check,prev=aligned(r,raw,fk,encode,'registered')
    assert np.array_equal(state,check)and np.array_equal(state[1:],prev[:-1])
    a=cmd[cut:n];b=q[cut+1:n+1]
    row=dict(t=r['t'],seed=r['seed'],key=k,cut=cut,n=n,source=r['prefix_type'],control=r['control'],
             state=digest(state),issued=digest(goal),registered=digest(prev))
    result=[]
    for j,name in enumerate(('left','right')):
        ii=slice(7*j,7*j+6);finger=7*j+6;pose=slice(j*8,j*8+8)
        aa=fk.ee(a)[:,pose];bb=fk.ee(b)[:,pose]
        dev=abs(a[:,ii]-b[:,ii]).max(1)
        shift=abs(a[:,finger].clip(0,1)-b[:,finger].clip(0,1))
        distance=1000*np.linalg.norm(aa[:,:3]-bb[:,:3],axis=1)
        deg=np.degrees(2*np.arccos(np.clip(abs(np.sum(aa[:,3:7]*bb[:,3:7],axis=1)),0,1)))
        assert np.array_equal(goal[:,j*10:j*10+3],aa[:,:3].astype('f4'))
        assert np.array_equal(prev[:,j*10:j*10+3],bb[:,:3].astype('f4'))
        flip=(goal[:,10*j+9]>.7)!=(prev[:,10*j+9]>.7)
        # The first register in a slice is the observation, not a command.
        lag=abs(a[:,ii]-q[cut:n,ii]).max(1)
        result.append(np.stack([dev,shift,flip,distance,deg,lag],axis=1))
        row[name]=dict(joint_peak_at=int(cut+dev.argmax()),finger_peak_at=int(cut+shift.argmax()),
                    nonterminal_mm=float(distance[:-1].max()),terminal_mm=float(distance[-1]),
                    nonterminal_flip=int(flip[:-1].sum()),terminal_flip=bool(flip[-1]))
    return row,np.stack(result,axis=1)
def metrics(a):
    def summary(z):
        dev,g,f,p,d,lag=z.T
        return dict(joint_gt_1e_5=int((dev>1e-5).sum()),joint_gt_1e_3=int((dev>.001).sum()),joint_gt_1e_2=int((dev>.01).sum()),
            grip_gt_1e_5=int((g>1e-5).sum()),grip_gt_1e_2=int((g>.01).sum()),flip=int(f.sum()),
            pos_gt01mm=int((p>.1).sum()),pos_gt1mm=int((p>1).sum()),rot_gt05deg=int((d>.5).sum()),rot_gt1deg=int((d>1).sum()),
            max_mm=float(p.max()),max_deg=float(d.max()),med_mm=float(np.median(p)),p99_mm=float(np.quantile(p,.99)),
            q_after_closer=int((dev<lag-1e-5).sum()),q_before_closer=int((lag<dev-1e-5).sum()))
    return dict(n=len(a),left=summary(a[:,0]),right=summary(a[:,1]),either=summary(a.max(axis=1)))
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    fk=xdata.FK();encode=encoder();rows=read(D/'frozen.json')['items']
    values=[data(r,fk,encode) for r in rows]
    stats={}
    for group in ['all','original','recaptured','alternate_ik','controller_only',0,1,2,3,4]:
        seq=[a for r,a in values if group in ('all',r['source'],r['t'])]
        stats[group]=dict(n=len(seq),full=metrics(np.concatenate(seq)),terminal=metrics(np.stack([a[-1] for a in seq])),
                          body=metrics(np.concatenate([a[:-1]for a in seq])))
    assert stats['all']['full']['n']==22226 and stats['all']['body']['n']==22102
    save(D/'timing.json',dict(items=[r for r,_ in values],stats=stats))
    print(stats['all']['body']['either'],flush=True)
if __name__=='__main__':main()
