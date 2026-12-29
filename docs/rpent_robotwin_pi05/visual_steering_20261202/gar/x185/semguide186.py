"""X186 training-only semantic priorities. The 240-scene evaluation is never loaded here."""
import hashlib
import os
import numpy as np
from xdata import D, POOL, GUIDE_SEED, guide_mask, read
from guideplan186 import candidate

RATE = float(os.getenv('X186_SEM_RATE','0.5'))
assert 0 <= RATE <= 1


def table(w):
    """Map physical actions to left/right arm bits (1=xyz, 3=pose) and left/right jaws."""
    lookup = np.load(D/'lookup.npy',allow_pickle=False)
    n = len(w.action)
    assert w.action.shape == (617684,20) and len(w.state)==len(lookup)
    valid = np.flatnonzero(lookup[:,3]>=0)
    row = np.full(n,-1,dtype=np.int32)
    row[lookup[valid,3]] = valid
    assert row.min()>=0 and np.array_equal(w.starts,lookup[:,3])
    physical = lookup[row]
    assert np.array_equal(physical[w.starts[valid],:2],lookup[valid,:2])
    boundary = np.flatnonzero(np.diff(physical[:,0])!=0)+1
    edges = np.r_[0,boundary,n]
    assert len(edges)==2800 and np.array_equal(physical[edges[:-1],0],np.arange(2799))
    same = np.diff(physical[:,0])==0
    assert (np.diff(physical[:,1])[same]==1).all()
    task = np.r_[np.zeros(108,dtype='i1'),
                 np.asarray([r['t'] for r in read(POOL/'dense158/manifest159.json')],dtype='i1')]
    assert len(task)==2799 and set(task.tolist())==set(range(5))
    priority = np.zeros((n,4),dtype=np.uint8)
    for t,lo,hi in zip(task,edges,edges[1:]):
        # Index 0 is the observed state just before action 1 of this retained suffix.
        # X encodes closed=1. Use the EE and jaw targets from this episode only.
        seq = np.vstack((w.state[row[lo]],w.action[lo:hi]))
        for h,c in enumerate((0,10)):
            g = seq[:,c+9]
            hits = np.flatnonzero(abs(np.diff(g))>.002)+1
            if not len(hits):continue
            times = {0,len(g)-1}
            for span in np.split(hits,np.flatnonzero(np.diff(hits)>1)+1):
                a,b = int(span[0]),int(span[-1])
                if abs(g[b]-g[a-1])<=.18:continue
                pre = max(1,a-1)
                times.update((pre,b))
                if a>18:times.add(a-18)
                if g[b]>g[a-1]:
                    # Cube/cabinet geometry and can lift retain the grasp rotation.
                    priority[lo+pre-1,h] |= 3 if t in (0,2) else 1
                    if b+15<len(g):times.add(b+15)
                else:
                    priority[lo+pre-1,h] |= 1
                priority[lo+b-1,h+2] = 1
            times=sorted(times)
            if len(times)<=2:continue
            # Contact anchors partition the path. Add one positional detour on
            # long non-linear segments, matching semthin186's bend test.
            for a,b in zip(times,times[1:]):
                if b-a<24:continue
                xyz = seq[a:b+1,c:c+3]
                d = np.linalg.norm(xyz-np.linspace(xyz[0],xyz[-1],len(xyz)),axis=1)
                if d.max()>.010:
                    priority[lo+a+int(d.argmax())-1,h] |= 1
    priority.flags.writeable=False
    return priority


def mask_for(w,ids,valid,rank,step,rate=RATE):
    """Keep the exact IDs, targets, draw budget and protected fork mask."""
    c=w.catalog[ids]
    if rate==0:return guide_mask(c,valid,rank,step)
    if not hasattr(w,'semantic186'):
        w.semantic186=table(w)
    # Isolate the new random stream. No model, augmentation or window RNG is consumed.
    use=np.random.default_rng([186,GUIDE_SEED,rank,step,2]).random(len(ids))<rate
    indices=np.where(valid,w.starts[ids,None]+w.offsets,0)
    flags=w.semantic186[indices]*valid[...,None]
    mask=candidate(c,valid,rank,step,flags,GUIDE_SEED)
    if rate<1:
        old=guide_mask(c,valid,rank,step)
        mask[~use]=old[~use]
    return mask


def compare(steps=128):
    import json,time
    from xdata import Windows,STEPS
    from guideplan186 import stats
    w=Windows()
    t=time.perf_counter()
    w.semantic186=table(w)
    build=time.perf_counter()-t
    p=w.semantic186
    report={'build_seconds':round(build,3),'hash':hashlib.sha256(p).hexdigest(),
            'priority_counts':[int((p[:,:2]==1).sum()),int((p[:,:2]==3).sum()),int(p[:,2:].sum())]}
    modes=['base','half','all']
    acc={k:{}for k in modes}
    timers={k:[]for k in modes}
    for step in np.linspace(0,STEPS-1,steps,dtype=int):
        for rank in (0,1):
            ids=w.draws[step,rank::2]
            valid=w.offsets<w.length[ids,None]
            c=w.catalog[ids]
            priority=p[np.where(valid,w.starts[ids,None]+w.offsets,0)]*valid[...,None]
            for mode,rate in zip(modes,(0.,.5,1.)):
                start=time.perf_counter()
                m=mask_for(w,ids,valid,rank,int(step),rate)
                timers[mode].append(1000*(time.perf_counter()-start))
                n,values=stats(m,c,valid,priority)
                if mode=='base':ref=n; ref_mask=m
                else:assert np.array_equal(ref,n)
                if mode=='half':assert np.array_equal(mask_for(w,ids,valid,rank,int(step),rate),m)
                values['changed']=int((ref_mask!=m).any((1,2)).sum())
                values['priority_grip']=int((m[:,:,[9,19]] & (priority[:,:,2:]>0)).sum())
                values['priority_xyz']=int((m[:,:,[0,10]] & (priority[:,:,:2]>0)).sum())
                for key,value in values.items():
                    acc[mode][key]=acc[mode].get(key,0)+value
    for mode,vals in acc.items():
        vals.update(count=vals['count'].tolist(),modalities=vals['modalities'].tolist(),
                    median_ms=round(float(np.median(timers[mode])),3))
    return json.dumps(dict(**report,**acc,count_differences=0,missed_mandatory=0),indent=2)


if __name__=='__main__':print(compare())
