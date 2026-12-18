"""Audit observable precursors and actual routes from recorded drawer episodes."""
from pathlib import Path
import json
import sys
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def detect_push(h,c):
    disp=np.linalg.norm(h[:50,1:3]-h[0,1:3],axis=1)
    wide_push=None
    first=np.flatnonzero(disp[:50]>=.06)
    if len(first):
        idx=first[0]
        window=slice(max(0,idx-3),idx)
        if np.any((c[window,0]==3)&(h[window,13]>.8)):
            wide_push=int(idx+1)
    return wide_push


def episode(path):
    verdict=read(path/'result.json')
    with np.load(path/'scorer.npz') as f:
        h=f['step_xyz_tcp_grip_qpos']
    meta=read(path/'slot-events.json')
    c=np.array(meta['contacts'])
    seq=[json.loads(t) for t in (path/'chunks.jsonl').read_text().splitlines()]
    active=np.zeros(len(h),dtype=bool)
    for chunk in seq:
        if chunk['route'][0]=='task':
            active[chunk['start']:chunk['end']]=True
    step=np.arange(len(h))
    drawer=h[0,5]-h[:,5]
    obj=h[:,1:4]
    disp=np.linalg.norm(obj[:,:2]-obj[0,:2],axis=1)
    close=np.flatnonzero(h[:,14]<.1)
    right_grip=(c[:,1]==3)&(h[:,14]<.5)
    prev=np.maximum.accumulate(np.where(right_grip,step,-1))
    candidate=active&(h[:,13]<.5)&(h[:,14]<.5)&(drawer<.025)
    # Privileged check, wait until the right arm retreats without drawer travel.
    bare=(prev>=0)&(step-prev>=3)&(h[np.maximum(prev,0),11]-h[:,11]>.05)
    right=np.flatnonzero(candidate&bare&(c[:,0]==3))
    # No contact bits, just retracting from a closed right jaw with a closed drawer.
    simple=[]
    if close.size:
        i=close[0]
        simple=np.flatnonzero(candidate&(step>i)&(h[i,11]-h[:,11]>.05))
    wide_push=detect_push(h,c)
    handoff=[]
    for event in meta['events']:
        if event['kind']!='lifted':
            continue
        s=event['step']
        handoff.append(dict(start=s,lost=bool(np.any(c[s:s+5,0]!=3))))
    states=[]
    for check in meta['checks']:
        if check['kind']!='carry':
            continue
        s=check['start']
        chunk=next((r for r in seq if r['route'][0]=='task' and r['start']==s),None)
        if not chunk or chunk['end']<=s:
            continue
        pos=h[s-1:chunk['end']]
        d=np.linalg.norm(np.diff(pos[:,1:3]-pos[:,7:9],axis=0),axis=1)
        flags=np.flatnonzero((d>.06)&(pos[1:,21]<.2))
        states.append(dict(start=s,step=None if not len(flags) else int(s+1+flags[0])))
    return dict(seed=verdict['seed'],won=verdict['native_success'],events=[[a['step'],a['kind']]for a in meta['events']],
                wide_push=wide_push, max_initial_mm=round(float(disp[:50].max()*1000),1),
                right=None if not len(right)else int(right[0]+1),
                simple=None if not len(simple)else int(simple[0]+1),
                handoff=handoff,slip=states,steps=len(h))


def summarize(root):
    runs={}
    for v in sorted(root.glob('cabinet-joint93-*-cabinet-train-origin192-v1')):
        entries=[episode(p.parent) for p in (v/'formal/A').glob('seed-*/result.json')]
        entries.sort(key=lambda x:x['seed'])
        cases=[x for x in entries if x['seed'] in {70,819,877,892,964,940,281,1519,1954,1008,1176}]
        entry=dict(n=len(entries),success=sum(x['won']for x in entries),failed=[x['seed']for x in entries if not x['won']], cases=cases)
        for label,func in [('right',lambda x:x['right']),('simple',lambda x:x['simple']),
                           ('handoff',lambda x:any(y['lost'] for y in x['handoff'])),
                           ('slip',lambda x:any(y['step'] for y in x['slip'])),
                           ('wide',lambda x:x['wide_push']),
                           ('pushed_60',lambda x:x['max_initial_mm']>60),
                           ('pushed_350',lambda x:x['max_initial_mm']>350)]:
            entry[label]=dict(hits=[x['seed']for x in entries if func(x)], won=[x['seed']for x in entries if func(x) and x['won']])
        entry['handoffs']=sum(len(x['handoff'])for x in entries)
        entry['carry_blocks']=sum(len(x['slip'])for x in entries)
        runs[v.name.split('-')[2]]=entry
    return runs


def wide_history(root):
    # Reproduce the comparison with older batches from their own first 50 steps.
    groups=['fixed73-recenter-44500','placement75-early-36000','placement75-final-40000',
            'recenter-best','regrasp50k-best']
    result={}
    for group in groups:
        folder=root/f'cabinet-{group}-cabinet-train-origin192-v1'/'formal/A'
        tested, hits, won = 0, [], []
        for f in folder.glob('seed-*/result.json'):
            row=read(f)
            c=np.array(read(f.parent/'slot-events.json')['contacts'])[:50]
            with np.load(f.parent/'scorer.npz') as npz:
                h=npz['step_xyz_tcp_grip_qpos'][:50]
            if c.ndim!=2 or len(c)!=50:
                continue
            tested+=1
            if detect_push(h,c):
                hits.append(row['seed'])
                if row['native_success']:
                    won.append(row['seed'])
        result[group]=dict(n=tested,hits=sorted(hits),won=sorted(won))
    return result


if __name__=='__main__':
    report=wide_history if '--history' in sys.argv else summarize
    print(json.dumps(report(Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
