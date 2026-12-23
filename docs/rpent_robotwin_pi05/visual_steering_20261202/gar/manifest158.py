"""Construct dense keys and divide storage eligibility from route selection."""
from plan158 import D,F,M,read,write
import numpy as np
import itertools,collections,sys,os,time
def build():
    items=read(D/'plan.json')
    recovery=[r for r in read(M/'frames152/manifest.json') if r['style']=='recovery']
    grouped=collections.defaultdict(list)
    for r in items:
        r.setdefault('stop',r['n'])
        r['starts']=list(range(r.get('cut',0),r['stop']))
        if r['style']=='follow':grouped[r['group']].append(r)
    assert len(grouped)==93
    counts={}
    for name,group in grouped.items():
        a=group[0];j=a['col']
        states=[np.load(D/'state'/(r['key']+'.npy')) for r in group]
        short=min(r['stop']for r in group)
        # Infer the shared state history directly from measured controls.
        first=a['common']
        assert all(np.array_equal(s[:first+1],states[0][:first+1])for s in states)
        score=np.minimum.reduce([abs(x[:short+1,j:j+6]-y[:short+1,j:j+6]).max(axis=1) for x,y in itertools.combinations(states,2)])
        goals=a['goals']
        assert all(r['goals']==goals for r in group)
        left=max(a['cut'],goals[0]-50)
        assert left<=first<goals[0]<=short
        assert score[goals[0]]>0
        cat=counts.setdefault(a['stage'],collections.Counter())
        cat['groups']+=1;cat['joint_starts']+=first-left+1
        for r,q in zip(group,states):
            cat['routes']+=1;cat['physical']+=r['n'];cat['available']+=len(r['starts'])
            r['focus']=[left,first]
            cat['joint_windows']+=first-left+1
            r['guide']=[]
            for t in r['starts']:
                end=min(t+50,short)
                # Keep the semantic point first. If it is outside this window but the
                # actions already differ, use the best separated in-window target.
                g=next((e for e in goals if t<e<=end and score[e]>0),0)
                if g:cat['semantic']+=1
                elif t<end and score[t+1:end+1].max()>0:
                    g=int(t+1+np.argmax(score[t+1:end+1]))
                    cat['local']+=1
                else:cat['common_or_after']+=1
                if left<=t<=first:assert g==goals[0]
                r['guide'].append(g)
            assert len(q)==r['n']+1
    report=dict(stages=counts,styles={},raw=13460,recovery=7244)
    for kind in ['fast','careful','lift_high']:
        part=[r for r in items if r['style']==kind]
        report['styles'][kind]=sum(len(x['starts']) for x in part)
        assert all(e[k][0]-1 in r['starts'] for r in part for e in [r['events']] for k in ['close','grab','release'])
    report['physical']=sum(r['n'] for r in items)
    report['total']=13460+7244+sum(len(r['starts'])for r in items)
    report['follow']=sum(x['available'] for x in counts.values())
    report['decision']=sum(x['joint_windows']for x in counts.values())
    report['keys']=report['total']+13460+sum(report['styles'].values())
    report['replayed']=len(grouped)
    write(D/'manifest.json',items+recovery)
    write(M/'coverage158.json',report);print(report,flush=True)
if __name__=='__main__':
    for _ in range(400):
        if (M/'states158.json').exists():break
        time.sleep(2)
    build()
