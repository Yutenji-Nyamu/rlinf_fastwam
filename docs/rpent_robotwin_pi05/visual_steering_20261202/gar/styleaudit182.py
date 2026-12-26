"""Measure physical style changes against matched unmodified teacher replays, one row per trajectory."""
import os
from variant182 import tick,transfer,root,A,read
from select182 import trajectory
from collections import Counter
import numpy as np
import json
def median(x):
    vals=[float(z) for z in x if z is not None]
    return round(float(np.median(vals)),3) if vals else None
def dwell(w,end,hand,radius):
    if end<1 or end>=len(w):return None
    route=w[:end+1,hand-2]
    dist=np.linalg.norm(route-route[-1],axis=1)
    left=np.flatnonzero(dist>radius)
    # Count only the final contiguous approach, excluding the first closing command.
    begin=int(left[-1])+1 if len(left) else 0
    return end-begin
def speed(w,end,hand):
    if end<6 or end>=len(w):return None
    return np.linalg.norm(np.diff(w[end-6:end+1,hand-2],axis=0),axis=1).mean()*1000
def analyze(x):
    t=x['t'];d=root(t,x['i'])
    orig=read(d/'meta.json')
    with np.load(d/'base.npz')as z:w=z['w'];a=z['act']
    with np.load(trajectory(x))as z:v=z['w'];b=z['act']
    assert x['n']==len(v)-1==len(b)
    row=dict(task=t,seed=x['seed'],style=x['style'],key=x['key'],base=len(w)-1,variant=len(b),delta=len(b)-len(a))
    if x['style']!='lift_high':
        clock=tick(orig,x['mode'],x['scale'])
        deltas=[];speeds=[];shifts=[];contacts=[]
        for hand,events in enumerate(orig['runs']):
            first=next((int(i)for i,j,k in events if k==0),None)
            if first is None:continue
            u=first-1
            k=int(np.abs(clock-u).argmin())
            if min(u,k)<6 or u>=len(w)or k>=len(v):continue
            assert abs(clock[k]-u)<1e-5
            shift=np.linalg.norm(w[u,hand-2]-v[k,hand-2])*1e3
            delta=dwell(v,k,hand,.04)-dwell(w,u,hand,.04)
            ds=speed(v,k,hand)-speed(w,u,hand)
            deltas.append(delta);speeds.append(ds);shifts.append(shift)
            contacts.append(dict(hand=hand,original=u,changed=k,extra=delta,shift_mm=round(float(shift),3),d_speed_mm=round(float(ds),3)))
        assert deltas
        row.update(near=median(deltas),speed=median(speeds),pose=median(shifts),contacts=contacts)
    else:
        start,center,stop,hands=transfer(orig)
        assert center==x['goal'] and start<center-5<center+5<stop
        duration=min(len(v),len(w))
        objs=(0,1) if t==3 else (1,) if t==4 else (0,)
        diffs=1000*(v[:duration,objs,2]-w[:duration,objs,2])
        assert abs(diffs[center,0]-x['dz_mm'])<=.11
        tail=1000*(v[:duration,-2:]-w[:duration,-2:])
        row.update(middle=median(diffs[center-5:center+6].reshape(-1)),
                   by_object=[median(z)for z in diffs[center-5:center+6].T],
                   ratio=round(float(np.mean(np.min(diffs[start:stop],axis=1)>10)),3),
                   end_hand=median(np.linalg.norm(tail[stop,list(hands)],axis=-1)) if stop<duration else None,
                   end_item=median(diffs[stop])if stop<duration else None)
        if x.get('carry_span'):
            # The cans travel one after the other. Measure each at its own transfer.
            spans=x['carry_span']
            centers=[median(diffs[c-5:c+6,i])for i,(a,c,b)in enumerate(spans)]
            row.update(middle=median(centers),by_object=centers,
                       ratio=median([np.mean(diffs[a:b,i]>10)for i,(a,c,b)in enumerate(spans)]),
                       end_hand=median([np.linalg.norm(tail[b,i])for i,(a,c,b)in enumerate(spans)]),
                       end_item=median([diffs[b,i]for i,(a,c,b)in enumerate(spans)]))
    return row
def main():
    items=read(A/'study.json')['items']
    trials=[analyze(x)for x in items if x['style']in ('fast','careful','lift_high')]
    assert len(trials)==521
    records=[]
    for t in range(1,5):
        for k in ('fast','careful','lift_high'):
            group=[x for x in trials if x['task']==t and x['style']==k]
            assert len({x['seed']for x in group})==len(group)
            keys=['delta','middle','ratio','end_hand','end_item']if k=='lift_high'else ['delta','near','speed','pose']
            record=dict(t=t,mode=k,n=len(group),medians={c:median(x[c]for x in group)for c in keys})
            if k=='lift_high':
                record.update(all_lift=sum(min(x['by_object'])>10 for x in group),
                              returns=sum(x['end_hand'] is not None for x in group))
            else:
                record.update(hands=sum(len(r['contacts'])for r in group),same_time=sum(abs(r['near'])<=1 for r in group))
            records.append(record)
            print(t,k,len(group),*record['medians'].values(),record.get('all_lift',''),flush=True)
    target=A/'styleaudit182.json'
    target.write_text(json.dumps(dict(report=records,teacher_pairs=trials),allow_nan=False))
if __name__=='__main__':main()
