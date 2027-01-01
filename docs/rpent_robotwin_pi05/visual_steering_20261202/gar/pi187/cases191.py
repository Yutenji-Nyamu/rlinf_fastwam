"""Audit the 100k panel by physical outcome and the first observable point of failure.
Only for retrospective scoring. Never expose privileged state to either policy.
"""
from pathlib import Path
import numpy as np,json,sys,collections
import budget191 as b
sys.path.insert(1,str(b.W.parent/'work187'))
from failuremap186 import diagnose
read=b.read
def inspect(r):
    t,s=r['t'],r['s']
    folder=b.V/'ten-mid-gar187-five-100000'/f'{t}-{s}-pi'
    hist=read(folder/'result.json')['history']
    with np.load(folder/'executed.npz')as data:
        a,q,w=data['commands'],data['states'],data['world']
    assert len(w)==len(q)==len(a)+1==r['end']+1
    cutoff=r['end']-r['tail']
    assert cutoff==hist[-1]['start']+hist[-1]['executed']
    with np.load(b.T/f"mid100/autonomous/{t}/5/{s}/tape.npz")as live:
        n=min(len(live['commands']),len(a))
        diff=np.max(np.abs(live['commands'][:n]-a[:n]),axis=1)
        first=np.flatnonzero(diff>1e-5)
        assert np.allclose(w[0],live['world'][0],atol=1e-5)
        base_error=float(np.max(abs(live['proposal'][0]-np.load(folder/'frame-000.npy'))))
    dz=(w[:,:,2]-w[0,:,2])*1000
    info,stage=diagnose(t,w,q)
    affected=2 if t>=3 else 1
    low=dz[:,:affected].min(axis=1)
    fallen=np.flatnonzero(low < -100)
    drop=int(fallen[0])if fallen.size else None
    after=sum(z['start']>=drop for z in hist)if drop else 0
    if r['a']:stage='pass'
    elif low[-1]<-100:stage='below_table'
    mode=('rescued' if not r['p'] else 'held') if r['a'] else ('lost' if r['p'] else 'rules' if r['f'] else 'unresolved')
    last_motion=int(np.max(np.linalg.norm(w[cutoff,:affected,:3]-w[max(cutoff-25,0),:affected,:3],axis=1))*1000)
    return dict(**r,base_error=base_error,mode=mode,stage=stage,first=int(first[0]+1)if first.size else None,
                cut=cutoff,drop=drop,post=after,mm=last_motion,cut_low=round(float(low[cutoff]),1),
                z0=round(float(dz[cutoff,0]),1),z1=round(float(dz[cutoff,1]),1),maxz=info['peak_mm'][:2])
def run():
    rows=[inspect(r)for r in b.panel(100)if 'a'in r]
    cap=[r for r in rows if r['n']==10]
    print('n, first proposal exact',len(rows),sum(not r['base_error']for r in rows))
    for t in range(5):
        rr=[r for r in rows if r['t']==t]
        print('task',t,dict(collections.Counter(r['mode']for r in rr)),dict(collections.Counter(r['stage']for r in rr if not r['a'])))
    for k,group in [('under', [r for r in cap if r['cut_low']<-100]),
                     ('others', [r for r in cap if r['cut_low']>=-100]),
                     ('no_prog',[r for r in cap if r['mm']<5]),
                     ('still moving',[r for r in cap if r['mm']>=5 and r['cut_low']>=-100])]:
        print(k,b.tally(group),sum(r['tail']for r in group))
    print('below table (all) and calls after',sum(bool(r['drop'])for r in rows),sum(r['post']for r in rows))
    (b.W/'priority191'/'physics-audit.json').write_text(json.dumps(rows))
if __name__=='__main__':run()
