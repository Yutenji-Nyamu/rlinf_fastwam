"""Read-only verification of all 108 trajectories, including masked tails and bank boundaries."""
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import pyarrow.parquet as pq
from train142 import prepare
from train142_data import metadata
from train142_cache import locate, groups
from mix141 import records
from openpi import transforms
from openpi.shared import normalize
from pool140_index import window
from label114 import draw_mask


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    job,cfg=prepare('check')
    _,norm=records(job.parent)
    normer=transforms.Normalize(normalize.load(Path(norm['norm_stats_path']).parent),use_quantiles=False)
    sample=metadata(cfg)
    stats={}
    i=0
    for row in sample.rows:
        (a,b),=row['spans']
        f=Path(row['root'])/f"data/chunk-000/episode_{row['episode']:06d}.parquet"
        ta=pq.read_table(f,columns=['observation.state','action'],use_threads=False)
        states,y=(np.asarray(ta[c].to_pylist(),dtype='f') for c in ta.column_names)
        assert np.isfinite(states).all() and np.isfinite(y).all() and 0<=a<b<=len(y)
        assert np.array_equal(states[a+1:b],y[a:b-1])
        targets=normer({'actions':y})['actions'].astype('f')
        starts=np.arange(a,b)
        keys=i+np.arange(b-a)
        i+=len(keys)
        for k,t in zip(keys,starts):
            pool,src,j,n=sample.at(k)
            assert src==row and j==t and n==min(50,b-t)
        grid=starts[:,None]+np.arange(50)
        truth=targets[np.minimum(grid,b-1)]
        raw=np.pad(truth,((0,0),(0,0),(0,18)))
        raw[grid>=b]=np.nan
        stat=stats.setdefault(row['pool'],Counter())
        stat.update(episodes=1,starts=len(keys),frames=len(y),tail=len(y)-b)
        for budget in range(5):
            x,m,v,g=sample.prepare(raw,keys,0,0,budget=budget)
            assert np.array_equal(v.numpy(),grid<b)
            assert np.array_equal(x.numpy()[...,:14],truth)
            assert torch.equal(g[m],x[...,:14][m]) and not m[~v].any() and not g[~m].any()
            if row['pool']=='raw':
                assert np.array_equal(draw_mask(row['events'],starts,budget),m.numpy())
            else:
                ref=dict(span=(a,b),targets=row['events'])
                for j,t in enumerate(starts):
                    goal,mask,valid=window(ref,targets,t,budget)
                    assert np.array_equal(goal,g[j].numpy()) and np.array_equal(mask,m[j].numpy())
            stat.update(checks=len(keys),known=int(m.sum()))
        stat.update(available=int(m.any((1,2)).sum()))
    total=sum(stats.values(),Counter())
    assert total['episodes']==108 and total['starts']==20068 and total['checks']==100340
    assert total['tail']==1729 and stats['recovery142']['available']==1231
    assert len({locate(i) for i in range(20068)})==20068
    ids=[18824,0,13460,18822,20067,18823,13459,18823]
    for bank,pos,frames in groups(ids):
        for p,j in zip(pos,frames):
            assert locate(ids[p])==(bank,j)
    print('AUDIT143',json.dumps(dict(pools=stats,total=total)),flush=True)


if __name__=='__main__':
    main()
