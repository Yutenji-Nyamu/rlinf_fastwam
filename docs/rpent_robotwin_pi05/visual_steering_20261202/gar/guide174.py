"""One count, one time axis. Keys name (time, actuator group), not individual joints."""
import numpy as np
H=100
COLUMNS=(0,7,6,13)
CHANNELS=tuple(slice(i,i+(1 if i in (6,13) else 6)) for i in COLUMNS)
DECAY=.68
PROB=DECAY**np.arange(8)
PROB=np.r_[.1,.9*PROB/PROB.sum()]

def catalog(rows,info,retry):
    from label114 import labels
    blocks=[];sizes=[]
    def add(times,end,events,repeat=1,goal=None,col=None):
        times=np.asarray(times)
        cells=np.zeros((len(times),H,4),np.uint8)
        for when,c in events:
            if when>end:continue
            t=when-times-1
            ok=np.flatnonzero((t>=0)&(t<H))
            cells[ok,t[ok],COLUMNS.index(c)]=1
        if goal is not None:
            t=np.asarray(goal)-times-1
            ok=np.flatnonzero((t>=0)&(t<H))
            cells[ok,t[ok],COLUMNS.index(col)]=2
        blocks.append(np.repeat(cells,repeat,axis=0))
        sizes.append(np.repeat(np.minimum(end-times,H),repeat))
    def points(events):
        if isinstance(events,dict):
            return [(when,c) for c,group in zip(COLUMNS,labels(events)) for when,_ in group]
        return [(a[-2],a[-1]) for a in events]
    for row in rows:
        (a,b),=row['spans']
        add(np.arange(a,b),b,points(row['events']))
    add(np.zeros(12,dtype=int),50,points(retry))
    blocks.extend(blocks[:50]);sizes.extend(sizes[:50])
    for r in info:
        follow=r['style']=='follow'
        add(r['starts'],r['stop'],points(r.get('events') or r.get('targets') or []),
            1 if r['style'] in ('follow','recovery') else 2,
            np.where(np.array(r['guide'])>0,r['guide'],r['goals'][0]) if follow else None,r.get('col'))
    cells,n=np.concatenate(blocks),np.concatenate(sizes)
    assert len(n)==156477 and n.min()>0 and n.max()==H
    return cells,n

def targets(table,keys,seed,rank,step):
    rng=np.random.default_rng([174,seed,rank,step])
    cells,n=table
    x=cells[keys]
    # A competing route always keeps the distinguishing measurement within K.
    k=rng.choice(9,len(keys),p=PROB)
    must=x.max((1,2))==2
    k=np.where(must,np.maximum(1,k),k)
    valid=np.arange(H)[None,:]<n[keys,None]
    # Pick events first, then a real intermediate arm pose when events run out.
    scores=x.astype(np.float32)+rng.random(x.shape,dtype=np.float32)
    scores[:,:,2:][x[:,:,2:]==0]=-1
    scores[~valid]=-1
    scores=scores.reshape(len(keys),-1)
    top=np.argpartition(-scores,7,axis=1)[:,:8]
    r=np.arange(len(keys))[:,None]
    top=top[r,np.argsort(-scores[r,top],axis=1)]
    mask=np.zeros_like(scores,bool)
    mask[r,top]=(np.arange(8)<k[:,None])&(scores[r,top]>=0)
    flags=mask.reshape(x.shape)
    return flags[:,:,[0]*6+[2]+[1]*6+[3]]

def weighted(errors,valid,mask,scale=4):
    w=valid[...,None].float()*(1+(scale-1)*mask.float())
    return ((errors[...,:14]*w).sum((1,2))/w.sum((1,2))).mean()

def guided(base,conditioned,strength):
    if strength==1:return conditioned
    if strength==0:return base
    return base+strength*(conditioned-base)
