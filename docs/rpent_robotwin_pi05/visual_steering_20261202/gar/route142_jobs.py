"""Select all changed failures and immediate-release examples. One tape per scene for training."""
import json
from pathlib import Path
import sys

def load(f):
    return json.loads(f.read_bytes())

def jobs(work):
    history=load(Path(__file__).with_name("route141_all.json"))
    lookup=load(work/'route141_all.json')
    for name in ('cand','cand2'):
        lookup.update(load(work/f'route141_all_{name}.json'))
    ids=set(history['previous']['remaining'])
    ids.update(k for k,(ok,_) in history['events'].items()
               if not ok and lookup[k]['action']['route']=='release')
    assert len(ids)==38
    def rank(k):
        o=lookup[k]['action']
        return (k not in history['previous']['remaining'],o['cut'],k)
    records={}
    seen=set()
    for k in sorted(ids,key=rank):
        v=lookup[k]
        z=v['probes'][-1]
        assert z['success']
        seed=int(k.split('_')[-1])
        records[k]=dict(**v['action'],end=z['steps'],keep=seed not in seen)
        seen.add(seed)
    assert len(seen)==19
    return records

if __name__=='__main__':
    print(json.dumps(jobs(Path(sys.argv[1])),indent=1))
