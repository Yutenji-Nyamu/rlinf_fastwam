"""Compare lookup by the former ordinal with the original follow observation, then audit isolated keys."""
from collections import Counter,defaultdict
import numpy as np
from switch155 import M,read,write
from mix155 import P,OLD,BANK

def review():
    old={r['key']:r for r in read(OLD/'manifest.json')}
    fresh={r['key']:r for r in read(P/'manifest.json')if r['style']!='follow'}
    counts=defaultdict(Counter)
    tests=[]
    for r in read(BANK/'manifest.json')['pairs']:
        name=r['key']
        x=old[name];y=fresh[name]
        k=x['starts'].index(r['start'])
        root=OLD if y['style']=='recovery' else P
        with np.load(BANK/(r['name']+'.npz'))as z:
            rgb=z['rgb'];q=z['state']
            assert np.array_equal(np.load(OLD/(name+'-rgb.npy'),mmap_mode='r')[k],rgb)
            assert np.array_equal(np.load(OLD/(name+'-q.npy'),mmap_mode='r')[r['start']],q)
            same_rgb=np.array_equal(np.load(root/(name+'-rgb.npy'),mmap_mode='r')[k],rgb)
            same_q=np.array_equal(np.load(root/(name+'-q.npy'),mmap_mode='r')[y['starts'][k]],q)
        record=dict(seed=r['seed'],stage=r['stage'],t=r['start'],new_t=y['starts'][k],
                    different_time=r['start']!=y['starts'][k],different_rgb=not same_rgb,
                    different_state=not same_q,different_input=not(same_rgb and same_q))
        tests.append(record)
        for label in ('all',r['stage']):
            counts[label].update(dict(pairs=1,**{k:int(v)for k,v in record.items()if k.startswith('different_')}))
    assert len(tests)==93
    write(M/'alias155.json',dict(counts=counts,rows=tests))
    print(dict(counts),flush=True)
if __name__=='__main__':review()
