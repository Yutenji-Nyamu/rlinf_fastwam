"""Offline sampling experiment. First install the 170 worker environment. No optimizer or images.
Arguments like density172. Compare at the same draw indices, choose far rows inside their
current cache shard, use the same group and branch. No change in unrelated data sources.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np

NAMES = ['normal', 'recovery', 'fast', 'careful', 'lift_high', 'follow']


from collections import Counter


def replay(span):
    part,lo,hi = span
    totals=Counter()
    seen=set()
    before=set()
    for pos in range(lo,hi):
        f=bank.index(pos)
        if f<ds.NEW:
            continue
        j,k,hidden=bank.pairs[f-ds.NEW]
        r=info[j]
        if r['style']!='follow':
            continue
        assert not hidden
        t=r['starts'][k]
        totals['follow']+=1
        g=r['goals'][0]
        far=51<=g-t<=100
        at=r['stage']
        if far:
            totals['old_far']+=1
            before.add((j,t))
            totals[at+'_old_far']+=1
        # Replay the deployed decision coin without perturbing any other random stream.
        rng=np.random.default_rng([159,1000,pos])
        assert rng.integers(99)<20
        group=bank.route[int(rng.integers(len(bank.route)))]
        start,n,edge,size=group[int(rng.integers(len(group)))]
        assert f==start+k
        focused=rng.random()<ds.DECISION_RATE
        if focused:
            assert int(rng.integers(size))+edge==k
        choices=available[j,part]
        # Preserve every near decision. Move only otherwise ordinary starts.
        candidate=not focused and not far and not (r['focus'][0]<=t<=r['focus'][1])
        if not focused:
            delta=(part-bank.phase[start])%bank.parts
            assert k==(0 if delta>=n else delta+bank.parts*int(rng.integers(1+(n-1-delta)//bank.parts)))
        if candidate and len(choices) and rng.random()<.5:
            k=choices[int(rng.integers(len(choices)))]
            t=r['starts'][k]
            assert 51<=g-t<=100 and (t+r['seed'])%3==part
            assert bank.pairs[start+k-ds.NEW]==(j,k,0)
            totals['changed']+=1
        if 51<=g-t<=100:
            assert r['guide'][k+50]==g
            totals['new_far']+=1
            seen.add((j,t))
            totals[at+'_new_far']+=1
        if r['focus'][0]<=t<=r['focus'][1]:
            totals['still_near']+=1
    return totals,seen,before


def main(train,manifest,recipe):
    global ds,bank,info,available
    sys.path.insert(0,str(train))
    import train142
    import style_data152 as ds
    pools=json.loads((train/'mix143.json').read_bytes())
    info=json.loads(manifest.read_bytes())
    cfg=json.loads(recipe.read_bytes())
    assert cfg['batch']==32 and cfg['seed']==1000
    bank=ds.Render(pools,{r['root']:None for r in pools['all']},1000,0,100000,32,info=info)
    available={}
    for j,r in enumerate(info):
        if r['style']!='follow':continue
        for part in range(3):
            available[j,part]=[k for k,t in enumerate(r['starts'])
                               if 51<=r['goals'][0]-t<=100 and (t+r['seed'])%3==part]
    edges=np.array(ds.edges(32))*32
    with mp.get_context('fork').Pool(3) as pool:
        res=pool.map(replay,[(part,int(a),int(b))for part,(a,b)in enumerate(zip(edges[:-1],edges[1:]))])
    totals=sum((v[0]for v in res),Counter())
    assert totals['follow']==639504 and totals['still_near']==351413
    out=dict(total=totals,near_before=351413,phases=[v[0] for v in res],
             unique_before=len(set.union(*(v[2]for v in res))),
             unique_after=len(set.union(*(v[1]for v in res))))
    print('REPORT172',json.dumps(out))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
