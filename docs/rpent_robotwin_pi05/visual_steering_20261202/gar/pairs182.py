"""Paired, single-goal evaluation. Same pixels, state, noise and task. No teacher actions in input."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,os,time,json,subprocess
import numpy as np
A=Path(__file__).resolve().parent;M=A.parent;G=M.parent;B=G.parents[2];W=G/'handoff182'
D=M/'dense158';O=M/'round181order/frames'
from guide182 import H,guided
from select182 import trajectory
from ordertext182 import paired
from world182 import read,write,tasks
def projection(delta,target):
    y=target.astype(float).ravel()
    return float(delta.ravel()@y/max(y@y,1.e-12))

def emit(stage,seed,group,slot,t,arm,instruction,rgb,state,paths,levels=None):
    assert 0<=slot<H and min(map(len,paths.values()))>slot
    assert tuple(rgb.shape)==(3,240,320,3) and state.shape==(14,),rgb.shape
    return dict(stage=stage,name=group,slot=int(slot)+1,seed=int(seed),clock=t,col=arm.start,text=instruction,
                branch_keys=levels or {str(k):str(k)for k in paths}),slot,arm,rgb,state,paths

def existing():
    sets=defaultdict(list)
    for row in read(D/'manifest.json'):
        if row['style']=='follow':sets[row['group']].append(row)
    assert len(sets)==93
    for name,rows in sets.items():
        ref=rows[0];goal=ref['goals'][0];arm=slice(ref['col'],ref['col']+6)
        for distance,offset in [('near',0),('far',50),('long',100)]:
            t=ref['anchor']-offset
            if t<ref['starts'][0]:continue
            paths={}
            for i,r in enumerate(rows):
                q=np.load(D/'state'/(r['key']+'.npy'))
                view=np.load(D/r['key']/'rgb.npy',mmap_mode='r')[t]
                if not i:state=q[t];rgb=view.copy()
                assert np.array_equal(view,rgb)and np.array_equal(state,q[t])
                paths[r['branch']]=q[t+1:min(t+1+H,r['stop']+1)]
            for u in (.25,.75):
                f=M/'interval157'/(name+'-'+str(u)+'.npy')
                if f.is_file():
                    result=read(f.with_suffix('.json'))
                    assert result['success'] and result['settled'] and result['same_state']
                    q=np.load(f)
                    assert np.array_equal(q[t],state)
                    paths[u]=q[t+1:t+1+H]
            assert 0 in paths and 1 in paths
            yield emit('0-'+distance+'-'+ref['stage'],ref['seed'],name+'-'+distance,goal-t-1,t,
                       arm,ref['text'],rgb,state,paths)
def order():
    sets=defaultdict(dict)
    for r in read(O/'manifest181.json'):sets[r['seed']][r['order'].split('_')[0]]=r
    assert len(sets)==34
    for seed,choices in sets.items():
        for order1,order2,tag in [('OGLP','GLOP','open-lift'),('GLOP','TOGETHER','lift-simultaneous')]:
            if order2 not in choices:continue
            a,b=choices[order1],choices[order2];p=O/a['key'];z=O/b['key']
            t=a['anchor'];c=a['col'];goal=a['goals'][0]
            q=np.load(p/'q.npy');r=np.load(z/'q.npy')
            assert np.allclose(q[:t+1],r[:t+1],rtol=0,atol=1e-5) and a['text']==b['text'],(seed,t)
            rgb=np.load(p/'rgb.npy',mmap_mode='r')[t].copy()
            paths={0:q[t+1:t+1+H],1:r[t+1:t+1+H]}
            yield emit('0-order-'+tag,seed,'macro-'+str(seed)+'-'+tag,goal-t-1,t,slice(c,c+6),
                       a['text'],rgb,q[t],paths,{'0':a['key'],'1':b['key']})
def additional(dry):
    from frames182 import Pixels
    dataset=read(A/'study.json')
    rows={r['key']:paired(r) for r in dataset['items']}
    for b in dataset['groups']:
        ref=rows[b['keys'][0]]
        c=ref['col'];goal=b['target'];idx=ref['t'];t=b['split']
        states=[];levels={}
        for i,key in enumerate(b['keys']):
            r=rows[key];assert (r['col'],r['goals'],r['text'])==(c,[goal],ref['text'])
            if dry:
                with np.load(trajectory(r))as data:q=data['q'].copy()
            else:q=np.load(A/'frames'/key/'q.npy')
            states.append(q[:r['stop']+1]);levels[i/(len(b['keys'])-1)]=key
        assert all(np.allclose(states[0][:t+1],q[:t+1],atol=1e-5,rtol=0)for q in states)
        # Use identical pixels for all branches, including when the simulator has denoiser jitter.
        source=A/'frames'/ref['key']
        images=np.load(A/'normal'/str(idx)/str(ref['i'])/'rgb.npy',mmap_mode='r')if dry else Pixels(source)
        for label,anchor in [('split',t),('long',max(0,goal-H))]:
            if label=='long' and (goal<101 or goal-t>=101):continue
            if dry:rgb=np.zeros(images.shape[1:],dtype=np.uint8)
            else:rgb=images[anchor].copy()
            paths={u:q[anchor+1:anchor+1+H]for u,q in zip(levels,states)}
            yield emit(str(idx)+'-'+label+'-'+b['mode'],ref['seed'],b['group']+'-'+label,goal-1-anchor,anchor,
                       slice(c,c+6),ref['text'],rgb,states[0][anchor],paths,{str(k):v for k,v in levels.items()})

def cases(mode,dry=False):
    yield from existing()
    yield from order()
    if mode=='joint':yield from additional(dry)

def check(mode,dry):
    stats=Counter();window=Counter();seen=set();gaps=defaultdict(list);actions=0
    for ref,j,arm,rgb,state,paths in cases(mode,dry):
        assert ref['name']not in seen and 0<=j<H
        seen.add(ref['name'])
        k=ref['stage'];stats[k]+=1;window[j//50]+=1;actions+=len(paths)+1
        gap=float(np.rad2deg(abs(paths[1][j,arm]-paths[0][j,arm]).max()))
        gaps[k].append(gap)
        assert gap>1.e-4,(ref,gap)
    assert sum(v for k,v in stats.items() if k.startswith('0-near-'))==93
    assert sum(v for k,v in stats.items() if k.startswith('0-far-'))==70
    assert sum(v for k,v in stats.items() if k.startswith('0-order-'))==44
    if mode=='joint':assert sum(v for k,v in stats.items() if '-split-'in k)==347
    return dict(stages=stats,groups=len(seen),outputs=actions,by50=window,median_gap_degrees={k:round(float(np.median(v)),3)for k,v in gaps.items()},min_deg={k:min(v)for k,v in gaps.items()})
