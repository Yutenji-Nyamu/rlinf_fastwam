"""Fair three-knot baselines for GAR. Compare the same 50 targets in every window."""
from pathlib import Path
import sys,json
import numpy as np
import pyarrow.parquet as pq

def interp(seq, at, source):
    i=np.arange(len(seq))[:,None]
    t=np.arange(1,51)[None]
    grid=np.column_stack([np.zeros(len(seq),int),at])
    pick=np.column_stack([np.zeros(len(seq),int),source])
    end=np.maximum((grid[:,:,None]<t).sum(1),1)
    a,b=grid[i,end-1],grid[i,end]
    r=((t-a)/(b-a))[...,None]
    return seq[i,pick[i,end-1]]*(1-r)+seq[i,pick[i,end]]*r

def report(z):
    rows=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    vals=[]
    for j,row in enumerate(rows):
        table=pq.read_table(Path(row['root'])/f'data/chunk-000/episode_{j:06d}.parquet',
                            columns=['observation.state','action'],use_threads=False)
        s,u=[np.stack(c.to_pylist()) for c in table.columns]
        starts=np.arange(len(u)-49)[:,None]
        seq=np.concatenate([s[:len(starts),None],u[starts+np.arange(50)]],axis=1)
        gr=seq[:,:,[6,13]]
        closing=np.any(np.diff((gr<=.5).astype(int),axis=1)!=0,axis=2)
        assert closing.sum(1).max()<=1
        hit=closing.any(1)
        transition=closing.argmax(1)+1
        fixed=np.tile([17,33,50],(len(seq),1))
        # Put one point on either side of the grip change. Keep the same budget.
        event=fixed.copy()
        event[hit,0]=np.clip(transition[hit]-5,1,48)
        event[hit,1]=np.clip(transition[hit]+5,2,49)
        assert np.all(np.diff(event,axis=1)>0)
        v=[hit]
        baseline=interp(seq,fixed,fixed)
        by_event=interp(seq,event,event)
        mixed=baseline.copy()
        mixed[:,:,[6,13]]=by_event[:,:,[6,13]]
        choices=[baseline,by_event,interp(seq,fixed,fixed-5),mixed]
        for lag in (-2,2):
            dates=event.copy()
            dates[:,0]=np.clip(transition+lag-5,1,48)
            dates[:,1]=np.clip(transition+lag+5,2,49)
            q=baseline.copy()
            g=interp(seq,dates,dates)
            for k in (6,13):
                q[hit,:,k]=g[hit,:,k]
            choices.append(q)
        for pred in choices:
            err=np.delete(pred-seq[:,1:],[6,13],axis=2)
            delta=pred[:,:,[6,13]]-gr[:,1:]
            v.extend([np.rad2deg(np.sqrt((err*err).mean((1,2)))),
                       np.abs(delta).max((1,2)),
                       (np.any((pred[:,:,[6,13]]<=.5)!=(gr[:,1:]<=.5),axis=2)).sum(1)])
        vals.append(np.stack(v,axis=-1))
    allval=np.concatenate(vals)
    result={}
    for desc,view in [('full',allval),('grip_transition',allval[allval[:,0]==1])]:
        result[desc]=dict(n=len(view))
        for n,k in enumerate(['uniform','grip_bracket','uniform_stale5','mix','mix_time_early2','mix_time_late2']):
            a,g,d=view[:,3*n+1:3*n+4].T
            result[desc][k]=dict(arm_rms_deg_median=np.median(a),max_grip_error_median=np.median(g),
                          wrong_grip_frames_mean=d.mean(),any_wrong_grip_frames=int((d>0).sum()))
    return result

if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1]))))
