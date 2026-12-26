"""No-rollout timing audit. Only plan, FK and cameras below the observation boundary.
Run from review146/round180watch after collect179.py, optionally watch180_replay.py.
A timely check does not imply that danger was visible or that recovery worked.
"""
from collections import Counter,defaultdict
from pathlib import Path
import os,json
import numpy as np
from watch180_replay import H,read,key,HERE

def calendar(q,left,pickup,rail,wrist,mass):
    # At issue time. Index 0 is the current state. No sensor from later steps is used.
    x=left[:,:2]
    closed=q[0,6]<.2
    grip=q[:,6]
    motion=np.linalg.norm(x-x[0],axis=1)
    moving=motion.max()>.03
    released=grip.max()>.2
    drawer=rail[1]-rail[4]
    edge,texture,color=wrist
    seen=90<edge<180 and (texture>60 or color>500 or mass>.6)
    # Ask for a check of the intended transfer before starting it.
    due=closed and (released or (moving and (drawer>.05 or not seen)))
    # Close-range intervals: approach to first grasp, lift and transfer. Anchor
    # is the reset camera estimate only; abstain from spatial gating if invalid.
    near=(left[:,2]<.84)&(grip>.2)
    if np.isfinite(pickup).all():
        near&=np.linalg.norm(x-pickup,axis=1)<.12
    transit=(grip<.8)&(np.r_[0.,np.linalg.norm(np.diff(x,axis=0),axis=1)]>.002)
    active=near|transit
    # One sample before the approach, then every five steps in contact or transit.
    windows={i for i in range(5,len(q),5) if active[i-1:i+2].any()}
    if near.any() and near.argmax()>1: windows.add(int(near.argmax()-1))
    # Low-cost alternative: same issue-time decisions, fewer repeated views.
    snapshots=set()
    if near.any() and not closed:
        n=int(near.argmax())
        snapshots.update(t for t in (n-1,n+5,n+10,n+15) if 0<t<len(q))
    if due:
        snapshots.update(t for t in range(10,len(q),10) if transit[t-1:t+2].any())
    return {'events':snapshots,'20':set(range(20,len(grip),20)),
            '5':set(range(5,len(grip),5)),
            'contact':windows},bool(due)

def analyze():
    blocks=defaultdict(Counter)
    reasons=defaultdict(Counter)
    trials=[]
    evidence={f.stem:read(f)for f in (HERE/'evidence').glob('*.json')}
    with np.load(HERE.parent/'round179/h100.npz')as x:
        q,l,xy,o,w,mass,z=(x[k]for k in ('q','l','xy','o','w','mass','z'))
    def add(model,**counts):
        for b in ('all',str(model)):blocks[b].update(counts)
    current=0
    for r in read(H/'matrix175.json')['records']:
        label=r['label'];model=int(label.split('-')[4])
        for path in sorted((H/'rollouts'/label/'formal/A').glob('seed-*/reaction.jsonl')):
            final=read(path.parent/'result.json')
            won=bool(final['native_success'])
            add(model,episodes=1,official=won)
            with np.load(path.parent/'executed142.npz')as x:tape=x['issued14']
            assert len(tape)==final['steps']
            changed=False;until=0
            for row in map(json.loads,path.read_text().splitlines()):
                if row['attempts'] and row['attempts'][0]['mode']=='fresh' or row['decision']['route']=='reacquire':
                    assert changed
                    continue
                i=current;current+=1
                if changed:continue
                at=row['start'];seed=row['seed']
                assert list(z[i,:4])==list(map(str,[seed,at,model,r['style']]))
                times,now=calendar(q[i],l[i],xy[i],o[i],w[i],mass[i])
                # Below this line only: score the already fixed calendar against archived outcomes.
                mode=row['outcome']
                changed=mode in ('prefix','regenerated')
                deadline=(row['stop'] or at)-at if changed else min(len(tape)-at,len(q[i])-1)
                assert at==until and np.array_equal(q[i,1:1+deadline],tape[at:at+deadline]),(i,at,until,deadline)
                until=at+deadline
                add(model,proposals=1,extra_start_checks=now)
                for name,ts in times.items():
                    add(model,**{'extra_'+name:sum(0<t<100 and t<=deadline and at+t<len(tape)for t in ts)})
                if not changed:continue
                reason=row['decision']['reason']
                group='immediate' if deadline==0 else 'boundary' if deadline==100 else 'mid'
                add(model,**{group:1,group+'_won':won,group+'_due':now})
                reco=dict(model=model,seed=seed,style=r['style'],t=at,cut=deadline,why=reason,official=won,review_at_start=now)
                if group=='mid':
                    for name,ts in times.items():
                        last=max([t for t in ts if 0<t<=deadline],default=None)
                        gap=None if last is None else deadline-last
                        reco['gap_'+name]=gap
                        add(model,**{'miss_'+name:gap is None,'within5_'+name:gap is not None and gap<=5})
                if key(reco) in evidence:
                    d=evidence[key(reco)]
                    assert d['t']==at and d['stop']==until and d['reason']==reason
                    reco.update({k:d[k]for k in ('first_success','settled','drop','move60','rise50','max_error')})
                    add(model,replayed=1,replay_pass=d['first_success'] is not None,
                        replay_stable=d['first_success'] is not None and d['settled'],
                        official_only=won and d['first_success'] is None,
                        drop=d['drop'] is not None,drop_official_won=d['drop'] is not None and won)
                trials.append(reco)
                reasons[group].update([reason])
            if not changed:
                assert until==len(tape)
                add(model,unchanged=1,unchanged_won=won)
    assert current==len(q)==7680 and len(trials)==133
    result=dict(groups=blocks,by_reason=reasons,trials=trials)
    (HERE/'watch180.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(blocks))
if __name__=='__main__':
    os.nice(14)
    analyze()
