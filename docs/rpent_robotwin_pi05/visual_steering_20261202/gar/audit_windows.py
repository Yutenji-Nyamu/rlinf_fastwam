"""Read-only GAR feasibility audit: official drawer demos, not policy rollouts."""
import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq

def read(path):
    return json.loads(path.read_bytes())

def survey(z):
    raw=read(z/'regrasp-v1/clean-pools.json')['raw']
    assert len(raw)==50
    rows=[]
    runs=Counter()
    bridge=[]
    knots=[[50],[20,35,50],[10,20,25,30,35,40,50],list(range(5,51,5))]
    keep=np.array([j for j in range(1,51) if j%5!=0])
    first={}
    for i,x in enumerate(raw):
        v=read(z/f'review-v2/episode_{i:06d}.json')
        table=pq.read_table(Path(x['root'])/f'data/chunk-000/episode_{i:06d}.parquet',
                            columns=['observation.state','action'],use_threads=False)
        state,act=[np.stack(table.column(k).to_pylist()) for k in range(2)]
        n=len(act)
        assert state.shape==act.shape==(v['frames'],14)
        e={k['kind']:k['step']for k in v['events']}
        points=[e['object_grip'],e['handle_grip'],e['drawer_open'],v['lift'],v['release']]
        assert all(0<k<n for k in points)
        idx=np.array(points)-1
        marks=np.arange(n)
        # A[t] is the desired joint target for state t+1, not the previous state.
        event_count=((idx[:,None]>=marks)&(idx[:,None]<marks+50)).sum(0)
        runs.update(event_count.tolist())
        # Teacher references at known future offsets. Score on the SAME 40 hidden times.
        full=n-49
        horizon=np.concatenate([state[:full,None],act[np.arange(full)[:,None]+np.arange(50)]],axis=1)
        if i==0:
            # Observation at 150. The scheduled drawer-open endpoint is 30 actions away.
            snippet=horizon[150]
            first=dict(episode=i,seed=v['seed'],start=150,events_in_chunk=[int(k-150) for k in points if 150<k<=200],
                       state=snippet[0].tolist(),teacher=snippet[1:].tolist())
        for count,times in enumerate(knots):
            grid=np.array([0]+times)
            pos=np.searchsorted(grid,keep)
            l,r=grid[pos-1],grid[pos]
            t=((keep-l)/(r-l))[None,:,None]
            pred=horizon[:,l]*(1-t)+horizon[:,r]*t
            dif=pred-horizon[:,keep]
            err=np.rad2deg(np.sqrt(np.mean(np.delete(dif,[6,13],axis=2)**2,axis=(1,2))))
            gr=np.abs(dif[:,:,[6,13]]).max(axis=(1,2))
            if count==0:tmp=[]
            tmp.append(np.stack([err,gr],axis=-1))
        bridge.append(np.stack(tmp,axis=1))
        rows.append(dict(episode=i,seed=v['seed'],n=n,events=points,
                         max_alignment=float(abs(act[:-1]-state[1:]).max()),
                         empty=int((event_count==0).sum()),nfull=n-49))
    windows=sum(r['n']for r in rows)
    assert sum(runs.values())==windows
    return dict(episodes=rows,windows=windows,counts=dict(runs),full=sum(len(d) for d in bridge),
                knots=knots,bridge_q50_q90=np.percentile(np.concatenate(bridge),[50,90],axis=0).tolist(),sample=first,
                quantile_events=np.percentile([r['events']for r in rows],[0,50,100],axis=0).tolist(),
                worst_align=max(r['max_alignment']for r in rows))
if __name__=='__main__':print(json.dumps(survey(Path(sys.argv[1]))))
