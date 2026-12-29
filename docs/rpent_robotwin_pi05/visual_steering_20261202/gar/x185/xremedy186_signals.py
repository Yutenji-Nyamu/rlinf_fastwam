"""Cross-check candidate preemption signals on fixed native X and pi-GAR 180k traces."""
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
import failuremap186 as fm

def flags(t,w,st):
    out=fm.diagnose(t,w,st)[0]['flags']
    out.pop('reject_early_test',None)
    z=w[:,:,2]-w[0,:,2]
    time=np.arange(len(w))
    closed=st[:,[6,13]]<.5
    def mark(name,condition):
        i=fm.first(condition)
        if i is not None:out[name]=i
    if t==0:
        pulled=np.abs(w[:,1,1]-w[0,1,1])>.10
        high=np.maximum.accumulate(z[:,0])>.05
        outside=np.max(np.abs(w[:,0,:2]-w[:,1,:2]),axis=1)>.05
        mark('released_outside',high & ~closed[:,0] & outside)
        mark('fell',z[:,0]<-.05)
        mark('still_low_after_open',pulled & (time>=230) & ~high)
    if t==1:
        up=np.maximum.accumulate(z[:,0])>.05
        mark('dropped_left',up & (w[:,0,0]<0) & (z[:,0]<.025))
        mark('unheld_at_swap',up & (z[:,0]>.05) & ~closed.any(1))
        mark('dropped_right',up & (w[:,0,0]>=0) & (z[:,0]<.025) &
             (np.linalg.norm(w[:,0,:2]-w[:,1,:2],axis=1)>.06))
    if t==2:
        near=np.abs(w[:,0]-w[:,1]).sum(1)<.15
        mark('separated_after_near',np.maximum.accumulate(near) & ~near & (z[:,1]>.02))
        high=np.maximum.accumulate(z[:,0])>.10
        mark('dropped_outside',high & ~near & (z[:,0]<.025))
    if t==3:
        for i in range(2):
            j=fm.first(closed[:,i])
            if j is not None:
                mark('failed_lift_'+str(i),(time==j+40)&(np.maximum.accumulate(z[:,i])<.05))
            high=np.maximum.accumulate(z[:,i])>.10
            far=np.linalg.norm(w[:,i,:2]-w[:,2,:2],axis=1)>.18
            mark('dropped_far_'+str(i),high & far & (z[:,i]<.025))
    if t==4:
        mark('missing_dual_grip',(time==160)& ~np.maximum.accumulate(closed.all(1)))
        both=(z[:,:2]>.033).all(1)
        mark('drop_after_both_up',np.maximum.accumulate(both)&(z[:,:2]<.015).any(1))
    return out

def summary(root):
    records=[]
    for t,name in enumerate(fm.TASKS):
        for d in sorted((root/'native186/scores'/str(t)/'5').glob('*/result.json')):
            s=int(d.parent.name)
            for model,folder in [('x',d.parent),('pi',root/'joint/scores/180000'/str(t)/'5'/str(s))]:
                meta,w,st=fm.tape(folder,name,s)
                hits=flags(t,w,st)
                for k,j in hits.items():
                    assert flags(t,w[:j+1],st[:j+1])[k]==j
                    assert j>0 and k not in flags(t,w[:j],st[:j])
                records.append(dict(t=t,seed=s,policy=model,ok=meta['success'],hits=hits))
    assert len(records)==480
    report=[]
    for t in range(5):
        for name in sorted({k for r in records if r['t']==t for k in r['hits']}):
            a=dict(t=t,signal=name)
            for model in ('x','pi'):
                group=[r for r in records if r['t']==t and r['policy']==model and name in r['hits']]
                a[model]=dict(fail=sum(not r['ok']for r in group),passed=sum(r['ok']for r in group),
                    median_step=float(np.median([r['hits'][name]for r in group])) if group else None)
            report.append(a)
    return dict(summary=report,records=records)

if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),separators=(',',':')))
