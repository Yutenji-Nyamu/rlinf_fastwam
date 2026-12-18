"""GAR pilot. Draw one density per expert window. Keep per-channel time indices independent."""
import json
from pathlib import Path
import numpy as np
from nested import CHANNELS,interpolate
from index112 import mask
from guide_data111 import windows, condition
from semantic113 import phase_marks

def probabilities(decay=.55, cap=12, free=.1):
    if not 0 < decay <= 1 or not 1 <= cap <= 50 or not 0 <= free <= 1:
        raise ValueError('density')
    p=decay**np.arange(cap,dtype=float)
    return np.r_[free,(1-free)*p/p.sum()]

def event_order(current,commands,valid,geometric):
    """Reorder jaws only. Geometric ranks are one-based, with zero as the padding sentinel."""
    out=geometric.copy()
    for row,n in enumerate(valid.sum(1)):
        for side,coord in enumerate((6,13)):
            x=np.r_[current[row,coord],commands[row,:n,coord]].astype(float)
            priority=[]
            for i,j in phase_marks(x):
                d=np.abs(np.diff(x[i:j+1]))
                stop=j-int(len(d)>1 and d[-1]<.5*d.max())
                priority.extend(t for t in (stop,i,j) if t>0)
            if priority:
                dst=out[row,2+side,:n]
                dst[:]=list(dict.fromkeys(priority+dst.tolist()))
    return out

def draw(order,valid,rng,decay=.55,cap=12,free=.10):
    """k is a per-channel maximum. Leave at least one real timestep for prediction."""
    p=probabilities(decay,cap,free)
    requested=rng.choice(len(p),len(valid),p=p)
    budget=np.minimum(requested,valid.sum(1)-1)
    if (budget<0).any():
        raise ValueError('empty window')
    return requested,budget,mask(order,np.repeat(budget[:,None],4,axis=1))

def crossings(current,commands,valid,order,k):
    """Compare transitions under interpolation at all possible window offsets."""
    result=np.zeros(3,int)
    counts=np.full((len(current),4),k)
    known=mask(order,counts)
    for j in (6,13):
        series=np.column_stack((current[:,j],commands[:,:,j])).astype(float)
        keep=np.column_stack((np.ones(len(series),bool),known[:,:,j]))
        pred=interpolate(series[:,:,None],keep)[:,:,0]
        has_event=(np.diff(series>.5)&valid).any(1)
        errors=((pred[:,1:]>.5)!=(series[:,1:]>.5))&valid
        result+=[has_event.sum(),(has_event&~errors.any(1)).sum(),errors[has_event].sum()]
    return result

def audit(z):
    import pyarrow.parquet as pq
    from semantic113 import thin_events
    raw=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    assert len(raw)==50
    rng=np.random.default_rng(113)
    hist=np.zeros(13,int)
    applied=hist.copy()
    stats=dict(episodes=0,full=0,windows=0,known=0,unknown=0,shortened=0,point_checks=0)
    transitions={m+str(k):np.zeros(3,int) for m in ('old','edge') for k in (1,2,3)}
    for i,r in enumerate(raw):
        cols=pq.read_table(Path(r['root'])/f'data/chunk-000/episode_{i:06d}.parquet',
                           columns=['observation.state','action'],use_threads=False)
        s,a=[np.stack(c.to_pylist()) for c in cols.columns]
        assert np.array_equal(s[1:],a[:-1])
        current,commands,valid=windows(s,a)
        geo=np.load(z/f'gar-112-expert-timepoints-v1/ep_{i:02d}.npy',allow_pickle=False)
        order=event_order(current,commands,valid,geo)
        assert np.array_equal(np.sort(order,axis=-1),np.sort(geo,axis=-1))
        for m,rr in [('old',geo),('edge',order)]:
            for k in (1,2,3):
                transitions[m+str(k)]+=crossings(current,commands,valid,rr,k)
        req,budget,known=draw(order,valid,rng)
        noisy=np.zeros_like(commands)
        inputs,loss=condition(noisy,commands,known,valid)
        assert np.array_equal(inputs[known],commands[known])
        assert not inputs[~known].any() and not (known&loss).any()
        assert np.array_equal(loss|known,np.broadcast_to(valid[...,None],commands.shape))
        assert np.all(known.sum((1,2))==14*budget) and loss.any((1,2)).all()
        for j in np.arange(0,len(a),11):
            n=valid[j].sum()
            _,test=thin_events(s[j],commands[j,:n],np.repeat(budget[j],4))
            assert np.array_equal(test,known[j,:n])
            stats['point_checks']+=1
        hist+=np.bincount(req,minlength=13)
        applied+=np.bincount(budget,minlength=13)
        stats['episodes']+=1
        stats['windows']+=len(a)
        stats['full']+=int(valid.all(1).sum())
        stats['shortened']+=int((req!=budget).sum())
        stats['known']+=int(known.sum())
        stats['unknown']+=int(loss.sum())
    stats.update(requested=hist.tolist(),applied=applied.tolist(),seed=113,
                 distribution={str(d):probabilities(d).tolist() for d in (.4,.55,.7,1.)})
    stats['transition_windows_exact_wrongsteps']={m:v.tolist() for m,v in transitions.items()}
    return stats

if __name__=='__main__':
    import sys
    print(json.dumps(audit(Path(sys.argv[1]))))
