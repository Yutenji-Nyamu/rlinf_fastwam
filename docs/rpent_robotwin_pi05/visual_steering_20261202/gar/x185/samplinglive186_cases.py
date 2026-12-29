"""Read the real X186 schedule and a handful of mask examples on CPU. Does not run a model."""
import os
from collections import Counter
import json
import numpy as np
from poolplus186 import read
from xdata import D,POOL,Windows,GUIDE_SEED
from semguide186 import table,RATE


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and RATE==.5
    w=Windows()
    w.semantic186=table(w)
    lookup=np.load(D/'lookup.npy',mmap_mode='r')
    rows=[None]*108+read(POOL/'dense158/manifest159.json')
    roles=[]
    for t in range(5):
        follow=[r for r in rows[108:]if r['t']==t and r['style']=='follow']
        types=Counter(r.get('stage') or r['tag'] for r in follow)
        sub=Counter((r.get('stage') or r.get('tag') or r.get('mode') or 'untyped')
                    for r in rows[108:]if r['t']==t and r['style']=='recovery')
        if not t:sub['legacy_parquet']=58
        roles.append(dict(task=t,follow=types,recovery=sub))
    selected={}
    for step in range(100):
        for rank in (0,1):
            ids,obs,tgt,m,valid=w.batch(step,rank)
            use=np.random.default_rng([186,GUIDE_SEED,rank,step,2]).random(len(ids))<RATE
            for i,num in enumerate(ids):
                j,start,lang,k=map(int,lookup[num])
                row=rows[j]
                if row is None:continue
                c=w.catalog[num]
                arm=m[i][:,(0,10)].astype('u1')+2*m[i][:,(3,13)]
                chosen=np.column_stack((arm,m[i][:,(9,19)]))
                pos=np.argwhere(chosen)
                special=row['key']=='xrecover186-0-53-smooth' and step==5
                if not 1<=len(pos)<=5 and not special:continue
                candidates=[]
                if len(pos)==2 and (c==2).any():candidates.append('forced_pair')
                if len(np.unique(pos[:,0]))<len(pos):candidates.append('same_time')
                if use[i] and j>=2799 and len(pos)<=3 and (arm==1).any() and chosen[:,2:].any():
                    candidates.append('recovery_'+str(row['t']))
                if 2 in arm and 1 in arm:candidates.append('mixed')
                if special:candidates.append('drawer_53')
                for group in candidates:
                    if group in selected:continue
                    events=[]
                    for u,cell in pos:
                        a=int(chosen[u,cell])
                        name=('','xyz','rot6d','pose')[a] if cell<2 else 'gripper'
                        left=10*(cell%2)
                        begin,end={1:(0,3),2:(3,9),3:(0,9)}[a]if cell<2 else(9,10)
                        vals=tgt[i,u,left+begin:left+end]
                        assert m[i,u,left+begin:left+end].all()
                        assert np.array_equal(vals,w.action[k+u,left+begin:left+end])
                        events.append(dict(offset=int(u)+1,side='LR'[cell%2],component=name,
                                  catalog=int(c[u,cell]),priority=int(w.semantic186[k+u,cell]),
                                  values=np.round(vals.astype(float),5).tolist()))
                    selected[group]=dict(task=row['t'],seed=row['seed'],type=row['style'],update=step+1,rank=rank,
                        row=i,draw_id=int(num),source_step=start,semantic_mode=bool(use[i]),events=events,
                        groups=len(pos),frames=len(np.unique(pos[:,0])),dimensions=int(m[i].sum()))
        if len(selected)==9:break
    print(json.dumps(dict(categories=roles,examples=selected),indent=2,sort_keys=True))


if __name__=='__main__':main()
