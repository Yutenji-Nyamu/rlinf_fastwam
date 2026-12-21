"""Causal plan checks against one-prefix and full-array estimates."""
from collections import Counter
from pathlib import Path
import sys, json
import numpy as np
import route140 as R


def run(p):
    g=Path(__file__).parent
    z=np.load(p/'track137.npz')
    meta=json.loads(str(z['meta']))
    co=json.loads((p/'contacts139.json').read_bytes())
    te=np.load(p/'teacher139.npz')
    raw=np.load(p/'raw139.npz')
    labels=json.loads((g/'label114.json').read_bytes())['events']
    seed={r['episode']:r['seed'] for r in json.loads((g/'paired136.json').read_bytes())['rows']}
    refs={}
    for i in sorted(te.files,key=int):
        ss=te[i].astype(float)
        refs[seed[int(i)]]=(z['e'+i][:len(ss)].astype(float),ss,labels[int(i)]['spans'])
    def rows(k):
        q,w=R.observations(meta[k],z[k],co[k])
        q[1:,6]=raw[k][:len(q)-1]
        return q,w
    def clock(k):
        return R.Clock([rec for ix,rec in refs.items()if ix!=int(k.split('_')[0])])
    def dummy(name):
        return np.zeros(6)
    keys=('0_4','553_4','514_4','1519_0','1873_4','223_4','61_0','1030_0')
    each=0
    for k in keys:
        q,w=rows(k)
        c=clock(k)
        pct,d=c.estimate(R.signature(q,w),start=0)
        assert pct[0]==0
        for t in range(len(w)):
            pr,delta=c.current(q[:t+1],w[:t+1])
            assert pr==pct[t] and np.array_equal(delta,d[t,:len(R.ROLES)]),(k,t)
            each+=1
    c=R.Clock(list(refs.values()))
    old=json.loads((g/'route140_retry.json').read_bytes())
    stats=Counter()
    phase=Counter()
    examples={}
    for k in co:
        q,w=rows(k)
        s=R.facts(w)
        opened=np.maximum.accumulate(s['travel'])>=.125
        lost=((np.convolve(s['held'].astype(int),np.ones(4,dtype=int))[:len(w)]==0)
              &(s['goal']>.05)&(np.linalg.norm(s['offset'],axis=1)>.10)&opened)
        for t in range(0,len(w),50):
            a=R.plan(c,q[:t+1],w[:t+1],4,dummy)
            goals=a['goals']
            if not t:
                assert a['progress_pct']==0
            assert all(1<=j['slot']<=50 for j in goals)
            assert len({(j['slot'],j['offset']) for j in goals})==len(goals)
            if lost[t]:
                stats['already_lost']+=1
                assert a['phase']=='reacquire'
            if w[t,12]>.05:
                assert not ({'release_start','place'} & {r['role'] for r in goals}) or a['phase']=='realign'
            if a['phase']!='continue':
                phase[f"{a['phase']}_{t}"]+=1
                stats['alert_on_success']+=int(meta[k]['win'])
            if k in keys and (not t or t>=200):
                examples[f'{k}@{t}']=[a['phase'],[[j['role'],j['slot']] for j in goals]]
            stats['decisions']+=1
    for trial in old['yaw'].values():
        for budget in range(5):
            a=R.pack('grasp',budget,trial['events'])
            assert len(a['goals'])==budget
            stats['retry_masks']+=1
    # Start at frame 45. Slot one must correspond exactly to expert command 46.
    spans=labels[0]['spans']
    data=R.marks(spans)
    for t in range(0,int(data.max())):
        sel=R.pack('continue',4,[(tick-t,r,R.JAWS.get(r,dummy(r))) for tick,r in zip(data,R.ROLES)])
        expected=[(r,int(frame-t)) for r,frame in zip(R.ROLES,data) if t<frame<=t+50][:4]
        assert [(j['role'],j['slot'])for j in sel['goals']]==expected
        stats['reference_windows']+=1
    return dict(prefix_cases=keys,prefix_states=each,counts=stats,phase_counts=phase,examples=examples)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=1))
