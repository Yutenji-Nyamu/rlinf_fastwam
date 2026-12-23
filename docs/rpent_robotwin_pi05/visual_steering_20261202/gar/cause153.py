"""CPU counterfactuals for first-chunk excursions. Reuse only logged, observation-matched proposals."""
from pathlib import Path
import sys,os,json,gc
H=Path(__file__).resolve().parent
# Run inside the established CPU replay environment with the evaluation package on PYTHONPATH.
import numpy as np
from cabinet_preview75 import api
sim=api()
S=H.parent/'style-selection152'
spec=json.loads((S/'runtime-global_step_44000/styles.json').read_bytes())
def loc(k,seed):return S/'rollouts'/spec[str(k)]['label']/'formal/A'/f'seed-{seed}'
def test(seed,a):
    ep=sim['restore'](seed)
    obj=[]
    for u in a:
        ep.task.take_action(u.astype('float64'),action_type='qpos')
        obj.append(sim['points'](ep.task)[0].copy())
    pos=np.array(obj)
    d=np.linalg.norm(pos[:,:2]-pos[0,:2],axis=-1)
    cross=np.flatnonzero(d>=.06)
    return pos,dict(max_mm=round(float(d.max()*1000),2),cross=None if not cross.size else int(cross[0])+1)
def probe(i):
    def initial(k):
        with np.load(loc(k,i)/'input-0000.npz') as z:return z['actions'][:,:14].copy()
    a,b,c=map(initial,[6,10,13])
    assert a.shape==b.shape==c.shape==(50,14)
    low_arm=c.copy();low_arm[:,:6]=a[:,:6]
    low_jaw=c.copy();low_jaw[:,6]=a[:,6]
    low_both=c.copy();low_both[:,:7]=a[:,:7]
    with np.load(loc(13,i)/'executed142.npz')as z:
        original=z['issued14'][:50];obj=z['object_xyz'][:50]
    pos,stats=test(i,original)
    out=dict(seed=i,prefix_error=float(np.abs(obj-pos).max()),executed=stats)
    for n,s in [('w1',a),('w15',b),('w175',.5*(b+c)),('w2',c),('arm1',low_arm),('jaw1',low_jaw),('left1',low_both)]:
        _,out[n]=test(i,s)
    return out
data=json.loads((H/'read153-44000.json').read_bytes())
raw=json.loads((H/'trace153.json').read_bytes())
focus=[i for i in data['complete'] if not data['rows']['13'][str(i)]['ok'] and str(i)in raw['checks']['6'] and raw['cases'][f'13-{i}']['over6'] is not None]
print('targets',focus,flush=True)
rows=[]
for i in focus:
    r=probe(i)
    print('test',i,r['prefix_error'],[r[k]['cross']for k in ('w1','w15','w175','w2','arm1','jaw1','left1')],flush=True)
    rows.append(r);gc.collect()
    (H/'cause153.json').write_text(json.dumps(rows,indent=1))
print('done153',len(rows),flush=True)
os._exit(0)
