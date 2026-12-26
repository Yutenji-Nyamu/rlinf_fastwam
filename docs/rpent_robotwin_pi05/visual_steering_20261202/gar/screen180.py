"""Apply release trigger only to the current observations and proposed trajectory."""
import numpy as np,json
from equiv179 import load,drawer
from pathlib import Path
def test():
    base=Path(__file__).resolve().parent
    q,l,xy,o,w,mass,z=load('h100')
    valid,gap,rad,dz=drawer(q,l,o)
    grip=q[:,:,6]
    mask=valid&(rad<.025)&(dz<.160)&(grip.max(1)>.55)&(grip.max(1)<=.80)
    rows=[]
    for i in np.flatnonzero(mask):
        first=int(np.flatnonzero(grip[i]>.55)[0])
        if first<1 or first+4>=len(grip[i]) or grip[i,first:first+4].min()<.5:continue
        rows.append(dict(seed=int(z[i,0]),start=int(z[i,1]),step=int(z[i,2]),style=str(z[i,3]),slot=first+4))
    selected=[[r['seed'],r['start']+r['slot']-1]for r in rows if r['step']==90000 and r['style']=='fast']
    truth=[[r['seed'],r['cut']]for r in json.loads((base/'round179/release179.json').read_bytes())]
    print('all',len(rows),'fast90',len(selected),'new',sorted(selected)==sorted(truth),[a for a in selected if a not in truth][:9])
    (base/'round180/screen180.json').write_text(json.dumps(rows))
if __name__=='__main__':test()
