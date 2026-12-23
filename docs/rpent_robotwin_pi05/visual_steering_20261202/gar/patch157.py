"""Protect only the first route-defining arm target. Offline replay, no change to the live source."""
import sys,subprocess
from collections import Counter
from switch155 import M,G,write,read
stage=G/'preview155'
def retain_first(b):
    for f in b.follow:
        # In the existing target function priority <= requested, including requested == 0.
        first=b.priority[f]==1
        assert int(first.sum())==6
        b.priority[f][first]=0
def replay():
    sys.path.insert(0,str(stage))
    import train142 as tr, style_data152 as ds, numpy as np
    from gar_worker117 import targets
    _,cfg=tr.prepare('run')
    b=ds.metadata(cfg)
    before=b.priority.copy()
    retain_first(b)
    assert (before!=b.priority).sum()==186*6
    different=protected=0
    groups={};total=0
    for step in range(100000):
        for rank in range(2):
            ids=np.array([b.index(step*32+i)for i in range(rank,32,2)])
            after=targets(b.priority,ids,cfg.actor.seed,rank,step)
            orig=targets(before,ids,cfg.actor.seed,rank,step)
            change=(after!=orig).any(axis=(1,2))
            different+=int(change.sum())
            total+=len(ids)
            for i in np.where(ids>=b.follow[0])[0]:
                f=int(ids[i]);j,k,_=b.pairs[f-ds.NEW];r=b.info[j]
                assert r['style']=='follow'and np.all(after[i][before[f]==1])
                assert not change[i] or not orig[i].any() and after[i].sum()==6
                protected+=1
                groups.setdefault(r['key'],[]).append(int(step*32+rank+2*i))
        if (step+1)%20000==0:print(step+1,protected,flush=True)
    prior=read(M/'draw157.json')
    assert len(groups)==93 and protected==prior['count']['follow'] and different==prior['known_dimensions']['0']
    result=dict(draws=total,follow=protected,corrected=different,unaffected=total-different,non_follow_unchanged=total-protected)
    write(M/'views157'/'visits.json',groups)
    write(M/'patch157.json',result)
    print(result,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='draw':replay()
    else:
        from run152 import PY,env,B
        subprocess.run([PY,'-Bu',__file__,'draw'],env=dict(env(stage),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),cwd=B,check=True)
