"""Check CPU preview reuse on real drawer requests. Run from five182 beside firstcpu182.py."""
import firstcpu182 as probe
from pathlib import Path
import json
import numpy as np

def replay():
    folder=probe.G/'handoff182/mid182/scores/100000/0/5'
    items=[]
    for path in sorted(folder.glob('*/result.json')):
        row=json.loads(path.read_bytes())
        old=json.loads((path.parent/'reaction.jsonl').read_text().splitlines()[0])
        items.append((old['decision']['reason']=='clear',row['success'],row['seed']))
    seeds=[x[2]for x in sorted(items)[:4]+sorted(items)[-2:]]
    assert len(set(seeds))==6
    for i in seeds:
        with np.load(folder/str(i)/'tape.npz')as t:
            probe.requests[i]=json.dumps(dict(reset=True,seed=i,past=[],xyz=t['world'][0].ravel().tolist(),
                                             proposal=t['raw'][0].tolist()))
    old=[probe.series([s])[0]for s in seeds]
    new=probe.series(seeds)
    assert [(x[0],x[2:])for x in old]==[(x[0],x[2:])for x in new]
    return dict(separate=old,resident=new,seconds=[round(sum(x[1]for x in mode),3)for mode in (old,new)])
if __name__=='__main__':print(json.dumps(replay()))
