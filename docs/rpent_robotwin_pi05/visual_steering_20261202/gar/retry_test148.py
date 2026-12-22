"""Count exact masks, inspect the old overlap effect, and exercise all new starts through OpenPI."""
import sys,json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from retry_data148 import configure,attach,metadata,OLD,changed_index
from gar_worker117 import probabilities
here=Path(__file__).resolve().parent
cfg=configure(OmegaConf.load(max(Path(sys.argv[1]).glob('launches/*/size_ranking.yaml'))),here)
sample=metadata(cfg)
ids=sample.focus
print('IDs',ids,flush=True)
rows=[]
for i in ids[:4]:
    k,r,t,n=sample.at(i)
    a,b=r['spans'][0]
    rows.append(dict(pool=k,start=int(i),scene=r['scene'],t=int(t),valid=int(n),
          windows=[int(min(50,t+j-a))for j in (1,12,24,40,50) if t+j<=b]))
print(rows,flush=True)
dataset=attach(cfg,here)
print('transformed',dataset[0].keys(),flush=True)
checks=[]
for i in range(12):
    z=dataset[i]
    f=OLD+i
    actions=np.asarray(z['actions'])
    assert actions.shape[0]==50 and np.isfinite(actions).all()
    assert np.isfinite(z['state']).all()
    assert all(np.asarray(x).shape==(224,224,3)for x in z['image'].values())
    for k in range(5):
        mask=sample.priority[f]<=k
        assert mask.sum()==[0,1,7,13,13][k]
    checks.append([i,list(actions.shape),int(sample.priority[f,11,6])])
print('all starts',len(checks),flush=True)
seed=int(cfg.actor.seed)
tally=np.zeros((len(ids),5),int);before=np.zeros((4,5),int)
sel={int(i):j for j,i in enumerate(ids)}
prob=probabilities()
for step in range(48000):
    for rank in (0,1):
        ks=np.random.default_rng([117,seed,rank,step]).choice(5,16,p=prob)
        for j,k in enumerate(ks):
            ix=step*32+j*2+rank
            old=int(np.random.default_rng([seed,ix]).integers(OLD))
            if old in sel:before[sel[old],k]+=1
            # Reproduces the two-rank schedule. Only the 1% path is nonuniform.
            if ix%100==0 or j==0 or ix//100!=block:
                block=ix//100
                draw=np.random.default_rng([148,seed,block])
                slot=int(draw.integers(100));extra=ids[int(draw.integers(len(ids)))]
            key=extra if ix%100==slot else old
            if key in sel:tally[sel[key],k]+=1
            if step<100 or ix%100==slot:assert key==sample.index(ix)
report=dict(old=rows,checks=checks,baseline=before.tolist(),boosted=tally.tolist(),
   orig=int(before[:,3:].sum()),new=int(tally[:,3:].sum()),fraction=.01,steps=48000)
print('counts',report['orig'],report['new'],flush=True)
assert report['orig']==73
(here/'draw148.json').write_text(json.dumps(report,indent=1)+'\n')
