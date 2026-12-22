"""Rebuild physical-rank draws, compare against the histogram actually emitted by each worker."""
from pathlib import Path
import numpy as np,json
from omegaconf import OmegaConf
from retry_data148 import metadata, OLD
from gar_worker117 import probabilities
h=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
jobs=Path(read(h.parent/'finished.json')['raw']).parents[2]
a=jobs/'gar149a-one'; old=jobs/'gar143-one'
cfg=OmegaConf.load(max(a.glob('launches/*/size_ranking.yaml')))
data=metadata(cfg)
seed=int(cfg.actor.seed)
def audit(job):return [read(job/f'train143-{r}.json')for r in (0,1)]
c=audit(a);d=audit(old)
print([i['step'] for i in c],seed,flush=True)
prob=probabilities()
assert len(prob)==5
n=50000
grid=np.empty((n,32),np.int32);k=np.empty_like(grid)
for t in range(n):
    for rank in (0,1):k[t,rank::2]=np.random.default_rng([117,seed,rank,t]).choice(5,16,p=prob)
    for j in range(32):grid[t,j]=np.random.default_rng([seed,32*t+j]).integers(OLD)
    if t%10000==0:print(t,flush=True)
new=grid.copy()
for block in range(n*32//100):
    r=np.random.default_rng([148,seed,block])
    entry=block*100+int(r.integers(100))
    key=int(data.focus[int(r.integers(16))]);new.flat[entry]=key
    assert data.index(entry)==key
p=data.priority
valid=np.array([data.at(i)[-1]for i in range(len(p))])
parts=p[:,:,[0,6,7,13]]
cap=np.sum(parts<=4,axis=(1,2))
assert cap.max()<=4
def hist(x):return np.bincount(x.ravel(),minlength=5).tolist()
def verify(arr,records):
    log=[]
    for rank,row in enumerate(records):
        count=row['step'];sel=arr[:count,rank::2];ks=k[:count,rank::2]
        obs=hist(np.minimum(ks,cap[sel]))
        print('check',count,rank,obs,row['hist'],flush=True)
        assert obs==row['hist'] and (sel<13460).sum()==row['raw'] and (sel>=18823).sum()==row['added']
        log.append(dict(step=count,rank=rank,hist=obs))
    return log
x=dict(seed=seed,prob=prob.tolist(),old=verify(grid,d),current=verify(new,c))
def stats(arr,steps):
    ids=arr[:steps].ravel();req=k[:steps].ravel();actual=np.minimum(req,cap[ids])
    z=dict(samples=len(ids),requested=hist(req),actual=hist(actual),capacity=hist(cap[ids]),zeros_unavailable=int(((actual==0)&(req>0)).sum()))
    for j,(lo,hi) in enumerate([(0,13460),(13460,18823),(18823,20068),(20068,20080)]):
        z['source'+str(j)]=hist(actual[(ids>=lo)&(ids<hi)])
    freq=np.bincount(ids*5+req,minlength=len(p)*5).reshape(-1,5)
    known=np.array([np.sum(p<=i,axis=(1,2)) for i in range(5)]).T
    z['known_fraction']=float(np.sum(freq*known/valid[:,None]/14)/len(ids))
    z['retry3']=int(freq[data.focus,3:].sum())
    z['retry1plus']=int(freq[data.focus,1:].sum())
    z['focus_windows']=int(freq[data.focus].sum())
    z['short']=int(freq[valid<50].sum())
    z['avg_points']=float(actual.mean())
    z['roles']={}
    for i,name in enumerate(('left_arm','left_gripper','right_arm','right_gripper')):
        z['roles'][name]=int(sum(np.sum(freq[:,t]*(parts[:,:,i]<=t).sum(1))for t in range(1,5)))
    picks=[]
    for j,row in enumerate(data.rows[:50]):
        end=row['events']['pick'][1]; idx=row['offset']+np.arange(end)
        rank=p[idx,end-1-np.arange(end),5]
        picks.append([int(freq[idx].sum()),int((freq[idx]*(rank[:,None]<=np.arange(5))).sum()),int(freq[idx[0],1:].sum())])
    z['pick']={'eligible_given_first_50':np.sum(picks,axis=0).tolist(),'opening_per_episode_range':[min(t[2]for t in picks),max(t[2]for t in picks)]}
    return z
for name,arr,steps in [('control48',grid,48000),('control50',grid,n),('currentA',new,min(r['step']for r in c)),('proposed48',new,48000),('proposed50',new,n)]:
    x[name]=stats(arr,steps)
    print(name,x[name]['actual'],x[name]['retry3'],x[name]['pick'])
assert x['control48']['retry3']==73 and x['proposed48']['retry3']==3287
lengths={'normal':[],'recovery':[]}
for j,row in enumerate(data.rows):
    l,r=row['spans'][0]
    lengths['normal' if j<50 else 'recovery'].append(r-l)
x['lengths']=lengths
x['horizons']={}
for span in (50,100,200):
    y={}
    for typ,lens in lengths.items():
        a0=np.concatenate([np.minimum(span,np.arange(1,l+1))for l in lens])
        y[typ]=dict(rows=len(lens),short=sum(int(l<span)for l in lens),full=int((a0==span).sum()),avg=float(a0.mean()),fraction=float(a0.mean()/span))
    x['horizons'][span]=y
x['alternatives']={}
for ratio in [.55,.75,1.]:
    pp=np.r_[.1,.9*ratio**np.arange(4)/sum(ratio**np.arange(4))]
    mass=np.array(x['proposed50']['capacity'])/n/32
    result=[float((pp[:,None]*mass[None,:])[np.minimum.outer(np.arange(5),np.arange(5))==j].sum())for j in range(5)]
    x['alternatives'][ratio]=result
(h/'sample151.json').write_text(json.dumps(x,indent=1))
print('OK',x['alternatives'])
