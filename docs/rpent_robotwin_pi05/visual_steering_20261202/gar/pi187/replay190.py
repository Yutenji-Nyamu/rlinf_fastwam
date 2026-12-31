"""Re-run the actual converter, not merely the historical rejection label. No generation."""
from budget_breakdown189 import *
from collections import Counter
from short190 import reserve
from trial190 import short
def audit():
    for tag in ('matrix','adjust'):
        root=A/'v2/serial187'/('learn188-'+tag)
        b=Counter();fixed=[]
        for key in json.loads((root/'keys.json').read_bytes()):
            d=root/key
            with np.load(d/'executed.npz')as z:states=z['states']
            r=json.loads((d/'result.json').read_bytes())
            for j,h in enumerate(r['history']):
                req=h['asked']
                assert h['budget']==reserve(h['start'],[700,800,700,800,500][r['t']],j,h['version'])
                if req['decision']!='direct':continue
                before=short(states[h['start']],req['edits'])
                after=short(states[h['start']],req['edits'],True)
                if h.get('direct'):
                    assert np.array_equal(before[0],after[0])
                    b['kept']+=1
                elif before is not None:b['budget']+=1
                elif after is not None:
                    b['refined']+=1
                    fixed.append([key,j+1,after[-1]])
                else:b['ik']+=1
        print(tag,b,fixed,flush=True)
if __name__=='__main__':audit()
