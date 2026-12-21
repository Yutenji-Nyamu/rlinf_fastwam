"""Replay deterministic sample keys. No model, image decoding or GPU context."""
import json
from pathlib import Path
import numpy as np


def simulate(data, seed, prob, steps=50000):
    ends=data.ends
    assert ends[-1]==18823 and ends[49]==13460
    typ=sorted(set(r["pool"] for r in data.rows))
    by_group=np.array([typ.index(r["pool"]) for r in data.rows])
    groups=by_group[np.searchsorted(ends,np.arange(18823),side="right")]
    support=(data.priority[:,:,[0,7,6,13]]<=4).sum((1,2))
    counts=np.zeros((len(typ),5),dtype=int)
    seen=np.arange(len(support))<13460
    missing=np.zeros(steps,dtype=int)
    for step in range(steps):
        keys=np.fromiter((data.index(step*32+j) for j in range(32)),int)
        missing[step]=int((~seen[keys]).any())
        seen[keys]=True
        for r in range(2):
            ids=keys[r::2]
            req=np.random.default_rng([117,seed,r,step]).choice(5,16,p=prob)
            actual=np.minimum(req,support[ids])
            np.add.at(counts,(groups[ids],actual),1)
    assert int(counts.sum())==steps*32
    return dict(steps=steps,examples=int(counts.sum()),by_pool=dict(zip(typ,counts.tolist())),
                per_budget=counts.sum(0).tolist(),cold=int(missing.sum()),
                last_cold=int(np.flatnonzero(missing)[-1])+1,
                warm_rate=1-float(missing.mean()),seen=int(seen.sum()))


if __name__=='__main__':
    from train142 import prepare
    from train142_data import metadata
    from gar_worker117 import probabilities
    _,cfg=prepare('check')
    result=simulate(metadata(cfg),int(cfg.actor.seed),probabilities())
    print(json.dumps(result))
