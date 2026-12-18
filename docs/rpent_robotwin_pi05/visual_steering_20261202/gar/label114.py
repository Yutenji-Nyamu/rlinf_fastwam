"""Offline labels from official actions only, one-based indices following the initial command."""
from pathlib import Path
import json, sys
import numpy as np
from nested import CHANNELS
from guide_data111 import windows, condition


def spans(commands, channel, eps):
    d = np.abs(np.diff(commands[:, channel], axis=0)).max(axis=1)
    change = np.flatnonzero(d > eps) + 1
    # These demonstrations have 1-command pulses near prolonged stops.
    return [(int(r[0]),int(r[-1])) for r in np.split(change, np.where(np.diff(change)>1)[0]+1)
            if len(r) >= 3]


def identify(commands, eps=1e-5):
    left, right, jaw, handle = (spans(commands, sl, eps) for sl in CHANNELS)
    approach, pick, lift, across, place = left
    front, align, *pull = right
    close, release = jaw
    grab, = handle
    assert pick[1] < close[0] <= close[1] < front[0] <= align[1] < grab[0]
    assert grab[1] < pull[0][0] <= pull[-1][1] < lift[0] <= place[1] < release[0]
    return dict(approach=approach, pick=pick, close=close, front=front, align=align,
                grab=grab, pull=(pull[0][0],pull[-1][1]), lift=lift, across=across,
                place=place, release=release)


def labels(events):
    # Keep 'across' as a diagnostic in the segmentation. Direct lift-to-place
    # interpolation succeeded on all 34 matched reset scenes without this anchor.
    # First priority is the interaction, then the physical prerequisite.
    # Each entry is a distinct goal. Durations are retained separately in events.
    arms = [[(events[key][1],key) for key in keys] for keys in
            (('pick','place','lift','approach'), ('align','pull','front'))]
    jaws = [[edge for key in keys for edge in
             ((events[key][1],key+'_end'),(events[key][0]-1,key+'_start'))]
            for keys in (('close','release'),('grab',))]
    return arms+jaws


def draw_mask(events, starts, budgets, horizon=50):
    # Intersect with the observation window *before* limiting point count.
    mask=np.zeros((len(starts),horizon,14),bool)
    priority=('pick','align','place','grab_end','close_end','release_end',
              'lift','pull','approach','front','grab_start','close_start','release_start')
    used=np.zeros(len(starts),int)
    goals=sorted([(t,role,sl) for sl,group in zip(CHANNELS,labels(events))
                  for t,role in group],key=lambda x:priority.index(x[1]))
    for t,role,sl in goals:
        pos=t-starts-1
        use=(pos>=0)&(pos<horizon)&(used<budgets)
        mask[use,pos[use],sl]=True
        used+=use
    return mask


def pilot(demos, decay=.55, free=.1, seed=114):
    # Count each pose or aperture timestamp once. Share the total across all channels.
    rng=np.random.default_rng(seed)
    p=decay**np.arange(4)
    prob=np.r_[free,(1-free)*p/p.sum()]
    rec=[]; totals=[]; actual=[]; drawn=[]; jaw_checks=0
    for i,(a,s) in enumerate(demos):
        assert np.array_equal(s[1:], a[:-1])
        cmd=np.vstack((s[0],a))
        v=identify(cmd)
        assert v==identify(cmd,1e-6)
        for gap,jaw,closing in [('close',6,True),('grab',13,True),('release',6,False)]:
            b,e=v[gap]
            ramp=np.minimum(1.,15*np.arange(1,15)/199)
            assert np.array_equal(cmd[b:e+1,jaw],np.asarray(1-ramp if closing else ramp,np.float32))
            jaw_checks+=1
        rec.append(dict(episode=i,spans=v))
        _,plan,valid=windows(s,a)
        start=np.arange(len(a))
        req=rng.choice(5,len(a),p=prob)
        maximum=draw_mask(v,start,4)
        known=draw_mask(v,start,req)
        assert not np.any(known&~maximum)
        given,loss=condition(np.zeros_like(plan),plan,known,valid)
        assert np.array_equal(given[known],plan[known])
        assert not np.any(known&loss) and loss.any((1,2)).all()
        counts=lambda x:x[:,:,[0,7,6,13]].sum(1)
        assert np.array_equal(counts(known).sum(1),np.minimum(counts(maximum).sum(1),req))
        prev=draw_mask(v,start,0)
        for k in range(1,5):
            nxt=draw_mask(v,start,k)
            assert not (prev&~nxt).any()
            prev=nxt
        assert not np.any(maximum^draw_mask(v,start,100))
        totals.append(counts(maximum)); actual.append(counts(known)); drawn.append(req)
    n,m,k=map(np.concatenate,(totals,actual,drawn))
    hist=lambda a:np.bincount(a).tolist()
    return dict(episodes=len(rec),windows=len(k),jaw_checks=jaw_checks,per_channel_limit=n.max(0).tolist(),
                per_channel_empty=(n==0).sum(0).tolist(),all_four=int((n>0).all(1).sum()),
                available=hist(n.sum(1)),request=hist(k),applied_total=hist(m.sum(1)),
                max_in_one_channel=hist(m.max(1)),seed=seed,probability=prob.tolist(),events=rec)


def raw(root):
    import pyarrow.parquet as pq
    for i in range(50):
        table=pq.read_table(Path(root)/f'data/chunk-000/episode_{i:06d}.parquet',
                            columns=['action','observation.state'],use_threads=False)
        yield tuple(np.asarray(c.to_pylist(),np.float32) for c in table.columns)


if __name__=='__main__':
    print(json.dumps(pilot(raw(sys.argv[1]))))
