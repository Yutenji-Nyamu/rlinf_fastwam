"""Reproduce the training draw stream without images, model or optimizer."""
import json
import numpy as np
from train142 import prepare
from train142_data import metadata
from gar_worker117 import probabilities


def simulate(steps=50000):
    _,cfg=prepare('check')
    data=metadata(cfg)
    ends=data.ends
    assert (ends[49],ends[88],ends[-1])==(13460,18823,20068)
    episode=np.searchsorted(ends,np.arange(20068),side='right')
    support=(data.priority[:,:,[0,7,6,13]]<=4).sum((1,2))
    counts=np.zeros((108,5),dtype=int)
    per_start=np.zeros(20068,dtype=int)
    marks={}
    prob=probabilities()
    seed=int(cfg.actor.seed)
    for step in range(steps):
        keys=np.fromiter((data.index(step*32+j) for j in range(32)),int)
        np.add.at(per_start,keys,1)
        for rank in range(2):
            ids=keys[rank::2]
            req=np.random.default_rng([117,seed,rank,step]).choice(5,16,p=prob)
            np.add.at(counts,(episode[ids],np.minimum(req,support[ids])),1)
        if step+1 in (12,100,500,1000,2500,steps):
            marks[step+1]=dict(seen=int((per_start>0).sum()),
                               added_starts=int((per_start[18823:]>0).sum()),
                               added_episodes=int((counts[89:].sum(1)>0).sum()),
                               added_draws=int(counts[89:].sum()))
    assert counts.sum()==steps*32
    return dict(checkpoints=marks,minimum=int(per_start.min()),total=int(counts.sum()),
                groups={name:counts[s:e].sum(0).tolist() for name,s,e in
                        [('normal',0,50),('old',50,89),('added',89,108)]},
                added={r['scene']:row.tolist() for r,row in zip(data.rows[89:],counts[89:])})


if __name__=='__main__':
    print('COVERAGE143',json.dumps(simulate()),flush=True)
