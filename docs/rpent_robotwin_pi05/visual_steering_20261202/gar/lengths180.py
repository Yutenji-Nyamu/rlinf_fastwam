"""Count supervised steps at fixed, actually sampled starts, without a new training run."""
import numpy as np,json
from pick177 import dataset,out,ds
def run():
    d=dataset()
    lengths=np.concatenate([np.arange(b-a,0,-1)for r in d.rows for a,b in r['spans']])
    n=np.concatenate([lengths,np.full(12,50),lengths[:ds.RAW]]+[
       np.repeat(r['stop']-np.array(r['starts']),1 if r['style']in ('follow','recovery')else 2)
       for r in d.info])
    assert np.array_equal(np.minimum(n,100),d.catalog[1])
    idx=np.concatenate([np.load(out/f'part{p}.npz')['actual']for p in range(3)])
    assert len(idx)==3200000
    rec=np.isin(ds.channel_index(d)[idx],[8,9])
    def profile(group):
        return {str(h):dict(avg=float(np.minimum(group,h).mean()),full=float((group>=h).mean()))for h in [50,100,128,150,160,175,200]}
    data={k:profile(n[ix])for k,ix in [('all',idx),('recovery',idx[rec]),('follow',idx[ds.channel_index(d)[idx]==10])]}
    import csv,sys
    with open(sys.argv[1],encoding='utf8') as f:
        sizes=[int(i['actions']) for i in csv.DictReader(f) if i['step']=='90000']
    assert len(sizes)==768
    data['fixed_steps_min_calls']={h:sum((n+int(h)-1)//int(h) for n in sizes) for h in data['all']}
    print(json.dumps(data,indent=2))
if __name__=='__main__':run()
