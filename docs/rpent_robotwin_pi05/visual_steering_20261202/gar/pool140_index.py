"""Build GAR recovery annotations and paired scores from CPU replays, no training data tensors.

Pass "MODE=path" arguments produced by pool140.py; multiple shards per mode are supported.
The handle variant changes only episodes with a recorded 'handle' stage.
"""
from pathlib import Path
from collections import Counter
import json
import sys

BASE=Path(__file__).parent
MODES=('base','dense','control','fine','sparse','handle')
JAW={6,13}


def read_files(paths):
    bank={k:{} for k in MODES}
    for term in paths:
        name,path=term.split('=',1)
        data=Path(path).read_text(encoding='utf8')
        if data.lstrip().startswith('['):
            rows=json.loads(data)
        else:
            rows=[json.loads(line[5:]) for line in data.splitlines() if line.startswith('P140 ')]
        for row in rows:
            mode=row.pop('mode',name)
            key=row['k'],row['i']
            if key in bank[mode]:
                assert row==bank[mode][key]
            bank[mode][key]=row
    return bank


def labels(parts,a):
    # A segment starting after s uses target command e. The start is current state
    # or a held previous goal, so the interpolator requires only the end command.
    targets=[]
    for role,s,e,col in parts:
        targets.append((role,e,col))
        # Explicit opening/closing onset is useful in partial 50-step windows.
        if col in JAW and s>a:
            targets.append((role+'_start',s,col))
    assert len({(t,j) for _,t,j in targets})==len(targets)
    return sorted(targets,key=lambda x:x[1:])


def select(events,start,b,budget):
    """One-based times; start counts already completed steps (zero-based index)."""
    def rank(goal):
        role,t,col=goal
        if role in ('pick','handle','lift','pull','center','place','lower'):p=0
        elif col in JAW and not role.endswith('_start'):p=1
        elif role.endswith('_start'):p=3
        else:p=2
        return p,t,col
    available=[e for e in events if start<e[1]<=min(start+50,b)]
    return sorted(available,key=rank)[:budget]


def window(row,actions,start,budget):
    """One episode, full action array. Never supervise the failed prefix or the optional tail."""
    import numpy as np
    a,b=row['span']
    assert a<=start<b<=len(actions) and 0<=budget<=4
    n=min(b-start,50)
    values=np.zeros((50,14),np.float32)
    mask=np.zeros_like(values,bool)
    for name,t,col in select(row['targets'],start,b,budget):
        sl=slice(col,col+(1 if col in JAW else 6))
        mask[t-start-1,sl]=True
        values[t-start-1,sl]=actions[t-1,sl]
    return values,mask,np.arange(50)<n


def verify(entries,raw):
    """Pair a full result index with the JSONL stream from pool140_extract.py."""
    import numpy as np
    rows={(r['pool'],r['episode']):r for r in entries}
    count=active=0
    for k,i,m,a,b,c,q in raw:
        row=rows.pop((k,i))
        assert (m['seed'],[a,b])==(row['seed'],row['span'])
        y=np.asarray(c,dtype=np.float32)
        for start in range(a,b):
            last=None
            for budget in range(5):
                guide,mask,valid=window(row,y,start,budget)
                n=int(valid.sum())
                assert n==min(b-start,50)
                assert not mask[n:].any() and not guide[~mask].any()
                assert np.array_equal(guide[:n][mask[:n]],y[start:start+n][mask[:n]])
                assert last is None or not (last & ~mask).any()
                last=mask
                count+=1
                active+=int(mask.any())
    assert not rows
    return dict(windows_checked=count,windows_with_condition=active)


def build(bank):
    info=json.loads((BASE/'pools139.json').read_text(encoding='utf8'))['episodes']
    rows=[];groups={};hist=Counter()
    for k,episodes in info.items():
        g=groups[k]=Counter()
        for i,meta in enumerate(episodes):
            a,b=meta['span']
            r={name:entry[k,i] for name,entry in bank.items() if (k,i) in entry}
            r.setdefault('handle',r['sparse'])
            assert len(r)==len(MODES) and all(t['seed']==meta['seed'] for t in r.values())
            for key in ['control','fine','sparse','handle']:
                assert r[key]['handoff_error']<1e-5
            parts=r['handle']['parts']
            for name,s,e,j in parts:
                assert a<=s<e<=b and j in (0,6,7,13)
            targets=labels(parts,a)
            stats=Counter(len(select(targets,start,b,999)) for start in range(a,b))
            hist.update(stats)
            for start in range(a,b):
                big=select(targets,start,b,4)
                assert all(select(targets,start,b,n)==big[:n] for n in range(5))
            g.update(trajectories=1,starts=b-a,windows=b-a-stats[0],
                     arm=sum(j not in JAW for _,_,_,j in parts),
                     jaw=sum(j in JAW for _,_,_,j in parts),
                     fine_knots=len(r['fine']['labels']),labels=len(targets))
            g.update({key:int(t['success']) for key,t in r.items()})
            row=dict(pool=k,episode=i,seed=meta['seed'],span=[a,b],parts=parts,
                     targets=targets,window_counts=dict(stats),
                     scores={name:{key:v for key,v in t.items() if key not in ('labels','parts','seed','k','i')}
                             for name,t in r.items()},
                     fine_knots=len(r['fine']['labels']))
            if r['sparse']['parts']!=parts:
                row['old_approach']=next(e for role,s,e,j in r['sparse']['parts'] if role=='approach_handle')
            rows.append(row)
    return dict(summary=groups,total=sum(groups.values(),Counter()),
                window_counts=dict(sorted(hist.items())),episodes=rows)


if __name__=='__main__':
    data=build(read_files(sys.argv[1:]))
    print(json.dumps(data,ensure_ascii=False,separators=(',',':')))
