"""Replay all 14 commanded dimensions of official demonstrations through qpos evaluation."""
from pathlib import Path
import sys, json, numpy as np, io, contextlib

def demos(z):
    import pyarrow.parquet as pq
    raw=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    seeds=set(json.loads((z.parents[1]/'public/cabinet-train-origin192-v1.json').read_bytes())['seeds'])
    for i,row in enumerate(raw):
        seed=json.loads((z/f'review-v2/episode_{i:06d}.json').read_bytes())['seed']
        if seed not in seeds: continue
        path=Path(row['root'])/f'data/chunk-000/episode_{i:06d}.parquet'
        actions=pq.read_table(path,columns=['action'],use_threads=False).column(0)
        yield int(seed),np.stack(actions.to_pylist())

def replay(api,seed,actions):
    ep=api['restore'](seed)
    contacts=api['touched'](ep.task,[ep.task.object,ep.task.cabinet])
    xyz0=api['points'](ep.task)
    bits=[False,False]
    lift=opening=0.
    for count,q in enumerate(actions,1):
        with contextlib.redirect_stdout(io.StringIO()):
            ep.task.take_action(q.astype(np.float64),action_type='qpos')
        if count%4==0 or ep.task.eval_success or count==len(actions):
            m=contacts()
            for k in (0,1):bits[k]|=bool(m[k,k]==3)
            xyz=api['points'](ep.task)
            opening=max(opening,xyz0[1,1]-xyz[1,1])
            lift=max(lift,xyz[0,2]-xyz0[0,2])
        if ep.task.eval_success:break
    return dict(seed=seed,success=bool(ep.task.eval_success),count=count,length=len(actions),
        contact_sampled=bits,lift_mm=round(1000*float(lift),2),travel_mm=round(1000*float(opening),2),
        end_xy_mm=np.round(1000*(xyz[0,:2]-xyz[1,:2]),2).tolist())

from nested import CHANNELS, ranks, interpolate

def compress(actions,k=12,h=50):
    """Offline teacher baseline, anchors per channel per block after action 1."""
    dense=np.array(actions,dtype=np.float64)
    output=dense.copy()
    for i in range(1,len(actions),h):
        orig=dense[None,i-1:i+h]
        for sl in CHANNELS:
            series=orig[:,:,sl]
            b=min(k,series.shape[1]-1)
            rr=ranks(series,b)[0]
            keep=np.zeros(series.shape[:2],bool)
            keep[:,0]=True
            keep[:,rr]=True
            output[i:i+h,sl]=interpolate(series,keep)[0,1:]
    return output

def preserve_events(actions):
    """Compare one fixed policy across every demonstration. Retain both arms during jaw transitions."""
    a=np.array(actions,dtype=float)
    out=compress(a,12)
    # Retain all controls within one jaw ramp on either side of a transition.
    change=np.max(np.abs(np.diff(a[:,[6,13]],axis=0)),axis=1)>1.e-5
    restored=np.zeros(len(a),bool)
    for t in np.flatnonzero(change)+1:
        restored[max(0,t-14):t+15]=True
    out[restored]=a[restored]
    return out,int(restored.sum())
