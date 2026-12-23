"""Independent views of the source data for discussion. No launch, cache or optimizer writes."""
from pathlib import Path
import hashlib,sys,statistics,json
from collections import Counter
import numpy as np
from switch155 import M,read,write
D=M/'follow-bank154'
F=M/'frames152'
A=M/'views157'
def windows(row,r,clocks,inc):
    name=r['name']; t=r['start']; j=r['offset']
    q=np.load(F/(r['key']+'-q.npy'),mmap_mode='r')
    frames=np.load(F/(r['key']+'-rgb.npy'),mmap_mode='r')
    with np.load(D/(name+'.npz'))as z:
        assert np.array_equal(q[t],z['state']) and np.array_equal(frames[row['starts'].index(t)],z['rgb'])
        qa,qb=[np.concatenate([q[:t+1],cmd])for cmd in z['actions']]
        a=z['commands_a'];b=z['commands_b']
    assert np.array_equal(a[:t],b[:t])
    traces={0.:qa,1.:qb}
    meta=None
    if inc:
        meta=read(M/'interval157'/(name+'-0.5.json'))
        if meta['success']and meta['settled']and meta['nearest_deg']>=1.:
            mid=np.load(M/'interval157'/(name+'-0.5.npy'))
            assert np.array_equal(mid[:t+1],qa[:t+1])
            traces[.5]=mid
    data=[]
    for s in clocks:
        if s>t: continue
        n=min(50,row['stop']-s,min(len(x)-1-s for x in traces.values()))
        targets=[t+e-s-1 for e in r['events']if 0<t+e-s<=n]
        assert targets and 0<=targets[0]<n and s in row['starts']
        im=frames[row['starts'].index(s)]
        assert im.shape==(3,240,320,3)
        delta=[x[s+1:s+n+1]for x in traces.values()]
        assert all(np.isfinite(y).all()for y in delta)
        def gap(a,b):return float(np.rad2deg(np.abs(a[targets[0],j:j+6]-b[targets[0],j:j+6])).max())
        assert gap(delta[0],delta[1])>0
        assert all(np.array_equal(v[s],q[s]) for v in traces.values())
        data.append(dict(start=s,n=n,mask=targets,frame=row['starts'].index(s),frame_sha=hashlib.sha256(im.tobytes()).hexdigest()))
    assert data and any(entry['start']==t for entry in data)
    A.mkdir(exist_ok=True)
    # Keep all valid next states so the different start views need no duplicate frames.
    np.savez_compressed(A/(name+('-mid' if inc else '')+'.npz'),**{str(k):v for k,v in traces.items()})
    return dict(key=name,source=r['key'],stage=r['stage'],col=j,views=data,options=sorted(traces),text=r['text'])
def run(inc):
    ref=read(M/'coverage157.json')['follow']
    old={r['key']:r for r in read(F/'manifest.json')}
    samples=[windows(old[r['key']],r,ref[r['name']]['existing'],inc)for r in read(D/'manifest.json')['pairs']]
    groups={};n=0
    for stage in ('grasp','handle','carry','place','retreat'):
        x=[item for item in samples if item['stage']==stage]
        views=sum(len(k['views'])for k in x)
        starts=sum(len(k['views'])*len(k['options'])for k in x)
        groups[stage]=dict(pairs=len(x),clocks=views,windows=starts,triple=sum(len(k['options'])==3 for k in x),
             prefix=min(v['n']for k in x for v in k['views']))
        n+=starts
    mode='mid'if inc else 'ends'
    write(A/(mode+'.json'),samples)
    print('records',n,groups,flush=True)
    write(M/f'views-{mode}157.json',dict(groups=groups,windows=n,unique_starts=24784+n,trial=True))
if __name__=='__main__':
    run((M/'interval157.json').is_file())
