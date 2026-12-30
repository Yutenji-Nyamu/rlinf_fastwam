"""Separate explicit edits, replanning and differences before an edit. Read only original rollouts."""
from cohort187 import *
import numpy as np, hashlib
def load_one(t,seed,mode):
    folder=F/mode/str(t)/'5'/str(seed)
    rec=read(folder/'result.json')
    assert rec['seed']==seed and rec['reactive']==(mode=='reactive') and not rec['errors']
    assert rec['complete'] and rec['space']=='ee' and rec['channel']==5
    with np.load(folder/'tape.npz',allow_pickle=False)as z:
        arrays={k:z[k] for k in ('commands','states','world','images','raw')}
    for k,v in arrays.items():assert hashlib.sha256(v.tobytes()).hexdigest()==rec['hashes'][k]
    assert len(arrays['commands'])==rec['steps']
    return rec,arrays

def compare(row):
    t,s=row['t'],row['seed']
    base,x=load_one(t,s,'autonomous')
    rx,y=load_one(t,s,'reactive')
    for k in ('checkpoint','task','seed','channel','text'):assert base[k]==rx[k]
    assert rx['success']==row['reactive'] and base['success']==row['autonomous']
    for v in (base,rx):
        assert v['calls'][0]['start']==0
    assert base['calls'][0]['decision']['noise_seed']==rx['calls'][0]['decision']['noise_seed']
    def diff(k):
        a,b=x[k],y[k]
        n=min(len(a),len(b));assert n>=1
        idx=np.flatnonzero((a[:n]!=b[:n]).reshape(n,-1).any(1))
        return int(idx[0]) if len(idx)else None
    calls=rx['calls']
    goals=[(c['start'],[g.get('role','other')for g in c['decision']['gar']['goals']])for c in calls if c['decision']['gar']['goals']]
    limited=[c['end'] for c in calls[:-1]if c['end']-c['start']!=160]
    return dict(t=t,seed=s,baseline=base['success'],reactive=rx['success'],steps=[base['steps'],rx['steps']],
                outside=row['outside_pool'],goals=goals,limited=limited,
                first={k:diff(k)for k in x},initial_frame_equal=bool(np.array_equal(x['images'][0],y['images'][0])),
                initial_model_equal=bool(np.array_equal(x['raw'][0],y['raw'][0])))
if __name__=='__main__':
    rows=[compare(r)for r in read(D/'cohort.json')['rows']]
    assert len(rows)==240
    save(D/'commands187.json',rows)
    print(Counter((bool(r['goals']),bool(r['limited']),int(r['reactive'])-int(r['baseline']))for r in rows))
