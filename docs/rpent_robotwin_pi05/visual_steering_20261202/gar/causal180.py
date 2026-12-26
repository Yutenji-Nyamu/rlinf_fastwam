"""Compare a camera-only review request with the known paired effect of removing interventions.
The screen consumes observations and plans only. It never receives seed, score or preview labels."""
from equiv179 import load,drawer
from pathlib import Path
import json,numpy as np
M=Path(__file__).resolve().parent
def review(q,l,xy,o,w,mass,prev):
    valid,gap,rad,h=drawer(q,l,o)
    edge,texture,color=w.T
    shifted=np.isnan(prev)|(np.abs(edge-prev)>20)
    unstable=(edge<=90)|(edge>=180)|((texture<=60)&(color<=500)&(mass<=.60))
    geom=(gap<.060)|(rad>.025)|(h>.16)
    inspect=geom|unstable|shifted
    return valid,dict(geometry=geom,current=geom|unstable,history=inspect)
def main():
    q,l,xy,o,w,mass,z=load('h100')
    earlier=np.full(len(z),np.nan)
    last={}
    for i,(seed,t,ck,style,*_) in enumerate(z):
        key=(seed,ck,style)
        if int(t) and key in last and q[last[key],0,6]<.2:
            earlier[i]=w[last[key],0]
        last[key]=i
    valid,screens=review(q,l,xy,o,w,mass,earlier)
    v=json.loads((M/'round180watch/watch180_score.json').read_bytes())['trials']
    lost={(x['seed'],x['t'],x['style']) for x in v if x['official'] and not x['direct']}
    hit=np.array([ck=='90000' and (int(seed),int(t),style)in lost for seed,t,ck,style,*a in z])
    intervene=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    assert hit.sum()==24
    data={}
    for name,mask in screens.items():
        def row(a):
            return dict(total=int(a.sum()),requested=int((mask&a).sum()),acted=int((intervene&a).sum()),missed=int((intervene&a&~mask).sum()),lost=int((hit&a).sum()),missed_lost=int((hit&a&~mask).sum()))
        data[name]=dict(all=row(valid),at90=row(valid&(z[:,2]=='90000')))
    data['uncovered']=[dict(seed=int(z[i,0]),step=int(z[i,1]),style=z[i,3],reason=z[i,5])for i in np.flatnonzero(hit&~(valid&screens['history']))]
    print(data['history'])
    (M/'round180/causal180.json').write_text(json.dumps(data,indent=1))
if __name__=='__main__':main()
