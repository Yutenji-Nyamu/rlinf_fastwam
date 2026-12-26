"""Reader-side check of sealed ZIPs. Does not load the simulator, model, or source images."""
from pathlib import Path
from readfour182 import episodes,read_episode,window
import json,zipfile,os,sys,time,collections
import numpy as np

def verify(directory):
    numbers=collections.Counter()
    start=time.monotonic()
    summary=json.loads((directory/'complete182.json').read_bytes())
    seen=set()
    assert len(summary['volumes'])==122 and summary['episodes']==1909
    for i,(name,record) in enumerate(sorted(summary['volumes'].items())):
        assert Path(name).name==name and name.endswith('.zip')
        path=directory/name
        assert path.stat().st_size==record['nbytes']
        with zipfile.ZipFile(path) as z:
            keys=episodes(z);assert keys==record['keys']
            for k in keys:
                assert k not in seen
                seen.add(k)
                m,x,get=read_episode(z,k)
                a,b=int(m['cut']),int(m['stop'])
                assert 0<=a<b<=m['n'] and m['verified_stable'] and m['settle_steps']==200
                numbers['starts']+=b-a
                numbers['actions']+=m['n']
                for t in {a,(a+b)//2,b-1}:
                    y=window(m,x,get,t,160)
                    n=min(160,b-t)
                    assert y['rgb'].shape==(3,240,320,3) and y['q'].shape==(14,)
                    assert y['targets'].shape==(160,14)
                    assert np.array_equal(y['targets'][:n],x['q'][t+1:t+n+1])
                    assert np.array_equal(y['valid'],np.arange(160)<n)
                    assert all(t<e[1]<=t+n for e in y['events'])
                    if n<160:assert (y['targets'][n:]==x['q'][b]).all()
                    numbers['windows']+=1
                    numbers['padded']+=int(n<160)
                del get
        if i%15==0:print(i+1,len(seen),round(time.monotonic()-start,2),flush=True)
    assert len(seen)==1909 and numbers['actions']==443582 and numbers['starts']==409577
    return dict(volumes=122,episodes=len(seen),**numbers,seconds=round(time.monotonic()-start,2))

if __name__=='__main__':
    os.nice(14)
    print(json.dumps(verify(Path(sys.argv[1]))),flush=True)
