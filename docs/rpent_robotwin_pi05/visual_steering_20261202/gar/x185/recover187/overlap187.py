"""Audit exact reuse of earlier state/action training pairs at matching task and seed."""
from cohort187 import *
import numpy as np
from collections import defaultdict
home=H/'pool187/test';base=home/'x186'
N=640086
def run():
    rows=read(home/'joint185/dense158/manifest159.json')
    lookup=np.load(base/'lookup.npy')
    n=lookup[:,3].max()+1
    ok=lookup[:,3]>=0
    index=np.full(n,-1)
    index[lookup[ok,3]]=np.flatnonzero(ok)
    assert (index>=0).all()
    ep=lookup[index,0]
    bounds=np.r_[0,np.flatnonzero(np.diff(ep)!=0)+1,n]
    table=defaultdict(list)
    for i,r in enumerate(rows,108):
        table[r['t'],r.get('seed')].append(i)
    s=np.load(base/'proprio.npy')[index];a=np.load(base/'actions.npy')
    pairs=np.hstack([s,a])
    def rows_at(k):return range(bounds[k],bounds[k+1])
    checks=[]
    for r in read(home/'admitted.json'):
        i=ep[r['physical']];new=rows_at(i)
        assert len(new)==r['starts']
        prior=[j for j in table[r['t'],r['seed']] if j<2923]
        cmds={a[b].tobytes()for j in prior for b in rows_at(j)}
        existing={pairs[b].tobytes()for j in prior for b in rows_at(j)}
        checks.append(dict(key=r['key'],starts=len(new),matches=len(prior),
                    controls=sum(a[b].tobytes()in cmds for b in new),pairs=sum(pairs[b].tobytes()in existing for b in new)))
    save(D/'overlap.json',dict(records=checks,episodes=len(checks),controls=sum(o['controls']for o in checks),
                               pairs=sum(o['pairs']for o in checks),full=sum(o['pairs']==o['starts']for o in checks)))
    print('controls,pairs,full',*[read(D/'overlap.json')[k]for k in ('controls','pairs','full')])
if __name__=='__main__':run()
