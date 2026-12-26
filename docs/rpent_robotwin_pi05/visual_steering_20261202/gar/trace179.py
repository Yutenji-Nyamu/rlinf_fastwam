"""Release diagnostics. Simulation state is scored after decisions, never passed into the gate."""
from equiv179 import *
from collect179 import H
from decision179 import drawer
from collections import Counter

def summarize():
    q,l,xy,o,w,mass,z=load('h100')
    e,t,c=w.T
    valid,gap,rad,h=drawer(q,l,o)
    y=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    geo=(gap<.060)|(rad>.025)|(h>.16)
    uncertain=(e<=90)|(e>=180)|((t<=60)&(c<=500)&(mass<=.60))
    diagnostics={}
    result={'release':diagnostics}
    for label,mask in [('geometry',geo),('wrist',uncertain),('both',uncertain|geo)]:
        b=mask&valid
        diagnostics[label]=[int(b.sum()),int((y&b).sum()),int((y&valid&~b).sum())]
    prev={};idx=0;history=np.full(len(y),np.nan)
    dist=np.full(len(y),np.nan); offset=np.full((len(y),2),np.nan)
    for step,ch,f in rows():
        previous=None
        for r in proposals(f):
            i=idx;idx+=1
            assert z[i,:4].tolist()==[str(r['seed']),str(r['start']),step,ch]
            if previous is not None and q[previous,0,6]<.2:history[i]=abs(e[i]-e[previous])
            previous=i
            if valid[i] and r['start']>0:
                with np.load(f.parent/'executed142.npz')as a:
                    j=r['start']-1
                    offset[i]=a['object_xyz'][j,:2]-a['left_tcp_xyz'][j,:2]
                    dist[i]=np.linalg.norm(offset[i])*1000
    assert idx==len(y)
    # Compare a simple visible jaw-width change against the simulation displacement at observation time.
    extra=(history>20)&~uncertain
    diagnostics['with_change']=[int((valid&(uncertain|geo|extra)).sum()),int((valid&y&(uncertain|geo|extra)).sum()),int((valid&y&~(uncertain|geo|extra)).sum())]
    def summary(mask):
        return dict(n=int(mask.sum()),tcp_at_open_mm=pcts(rad[mask]*1000),
            current_object_vs_tcp_mm=pcts(dist[mask]),wrist_edge_px=pcts(e[mask]),edge_change_px=pcts(history[mask]))
    result['intervention']=summary(valid&y)
    result['unchanged']=summary(valid&~y)
    result['missed']=summary(valid&y&~geo&~uncertain)
    result['examples']=[dict(seed=int(z[i,0]),model=z[i,2],style=z[i,3],issue=z[i,5],
        offset_mm=round(dist[i],2),end_mm=round(rad[i]*1000,2),jaw_edge_px=int(e[i]),
        geometry=bool(geo[i]),uncertain=bool(uncertain[i])) for i in np.where(valid&y)[0]]
    data=json.loads((H/'runtime175-global_step_90000/measured152.json').read_bytes())['episodes']
    good=[seed for seed,a in data['6'].items()if a['ok'] and data['5'][seed]['ok']]
    def compare(keys):
        trials={}
        for seed in keys:
            a,b=[data[k][seed] for k in ('5','6')]
            change=y&(z[:,0]==seed)&(z[:,3]=='fast')&(z[:,2]=='90000')
            trials[seed]=dict(delta=b['steps']-a['steps'],normal=a['steps'],fast=b['steps'],
                approach=b['approach_steps']-a['approach_steps'] if None not in (a['approach_steps'],b['approach_steps'])else None,
                reasons=z[change,5].tolist())
        return trials
    slower=compare([s for s in good if data['6'][s]['steps']>=data['5'][s]['steps']])
    result['slower']=slower
    result['fast_compare']={key:{'n':len(bucket),'intervened':sum(bool(x['reasons'])for x in bucket.values()),
                    'approach_delta':float(np.median([x['approach']for x in bucket.values() if x['approach']!=None]))}
                    for key,bucket in [('slower',slower),('faster',compare([s for s in good if s not in slower]))]}
    (Z/'trace179.json').write_text(json.dumps(result,allow_nan=False))
    print('done',diagnostics,result['fast_compare'])
if __name__=='__main__':
    os.nice(14)
    summarize()
