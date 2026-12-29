"""Replay opportunities for historical 177.5k four-style runs, same five 48-seed panels."""
from pathlib import Path
import numpy as np
import json,sys,collections,itertools

def counts(w):
    results=[]
    for t in range(5):
        files=list((w/'native186/scores'/str(t)/'5').glob('*/result.json'))
        assert len(files)==48
        c=collections.Counter()
        for f in files:
            base=w/'joint/scores/177500'/str(t)
            a=[]
            for ch in (5,6,7,8):
                d=base/str(ch)/f.parent.name
                obj=json.loads((d/'result.json').read_text())
                assert obj['seed']==int(f.parent.name) and obj['text']==json.loads(f.read_text())['text']
                with np.load(d/'tape.npz')as z:a.append((z['raw'][0],z['commands']))
                c['episodes']+=1
                c['executed_steps']+=obj['steps']
                if t:
                    c['replayed']+=obj['carried']['replayed']
                    c['runs_with_replay']+=int(obj['carried']['replayed']>0)
            for (u,x),(v,y) in itertools.combinations(a,2):
                c['pairs']+=1
                c['first_draft_identical']+=int(np.array_equal(u,v))
                c['first_command_identical']+=int(np.array_equal(x[0],y[0]))
                c['first_left_identical']+=int(np.array_equal(x[0][:6],y[0][:6]))
                c['first_right_identical']+=int(np.array_equal(x[0][7:13],y[0][7:13]))
        results.append(dict(task=t,**c))
    return results
if __name__=='__main__':print(json.dumps(counts(Path(sys.argv[1]))))
