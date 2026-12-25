"""GAR 170 B32 paired horizon experiment using deployed sampler metadata. No model, frames or queue changes.

Use the same Python path as the 170 worker. Pass the train170-32-12
directory, dense158/manifest159.json and gar170-one/recipe.json.
Print aggregate counts to stdout. Candidate schedules are expectations, not training runs.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np

NAMES = ['normal', 'recovery', 'fast', 'careful', 'lift_high', 'follow']


def replay(span):
    lo, hi = span
    n = len(bank.priority)
    ids = np.fromiter((bank.index(i) for i in range(lo, hi)), np.int64, hi-lo)
    return np.bincount(ids, minlength=n)


def main(train, manifest, recipe):
    global bank
    sys.path.insert(0, str(train))
    import train142  # worker import adds the shared label/loader directories
    import style_data152 as ds
    pools = json.loads((train/'mix143.json').read_bytes())
    info = json.loads(manifest.read_bytes())
    cfg = json.loads(recipe.read_bytes())
    assert cfg['batch'] == 32 and cfg['seed'] == 1000
    bank = ds.Render(pools, {r['root']: None for r in pools['all']},
                     cfg['seed'], 0, 100000, 32, info=info)
    n = len(bank.priority)
    lens = np.zeros(n, dtype=np.int32)
    focus = np.zeros(n, dtype=bool)
    unique = np.zeros(n, dtype=bool)
    goal = np.zeros(n, dtype=np.int32)
    # Each old span ends at its control handoff, even if that tape has a suffix.
    for lo, end in bank.blocks[:108]:
        lens[lo:end] = np.arange(end-lo, 0, -1)
    # The 12 single-start aliases still expose at most 50 actions through this code path.
    lens[20068:20080] = 50
    unique[:ds.BASE] = True
    lens[ds.BASE:ds.NEW] = lens[:ds.RAW]
    for i, (j, k, dropped) in enumerate(bank.pairs, ds.NEW):
        row = info[j]
        t = row['starts'][k]
        lens[i] = row['stop'] - t
        unique[i] = not dropped
        if row['style'] == 'follow':
            goal[i] = row['goals'][0] - t
            focus[i] = row['focus'][0] <= t <= row['focus'][1]
    cats = np.array([0,0,2,2,3,3,4,4,1,1,5])[ds.channel_index(bank)]
    assert lens.min() > 0 and focus.sum() == 6503
    assert np.array_equal(bank.lengths, np.minimum(lens[ds.BASE:], 50))
    assert np.bincount(cats[unique]).tolist() == [13460,8336,7489,10283,9166,67345]
    changes = np.array(ds.edges(32)) * 32
    with mp.get_context('fork').Pool(3) as pool:
        segments = pool.map(replay, zip(changes[:-1], changes[1:]))
    draws = sum(segments)
    assert draws.sum() == 3200000 and draws[focus].sum() == 351413
    # Reconstruct half B on the SAME tape. A dropped-style row is followed
    # by the next dropped-style row, not its tagged duplicate.
    offset = np.full(n, 50, dtype=int)
    offset[np.isin(cats, [2,3,4])] = 100
    idx = np.arange(n)
    more = lens > 50
    second = np.where(more, idx+offset, 0)
    assert np.array_equal(lens[second[more]],lens[more]-50)
    assert np.array_equal(cats[second[more]],cats[more])
    for i in np.flatnonzero(more & (idx>=ds.NEW)):
        j,k,d = bank.pairs[i-ds.NEW]
        assert bank.pairs[second[i]-ds.NEW] == (j,k+50,d)
        assert info[j]['starts'][k+50] == info[j]['starts'][k]+50
    # One 6-joint arm target or one gripper target counts as one point.
    table = bank.priority[:, :, [0,6,7,13]]
    counts = np.stack([(table<=k).sum((1,2)) for k in range(5)],1)
    counts2 = counts[second] * more[:,None]
    def probs(k):
        a = .55**np.arange(k)
        return np.r_[.1, .9*a/a.sum()]
    p=probs(4)
    a=counts@p
    b=counts2@p
    c=(counts+counts2)[:,4]
    forced=counts[:,0]+counts2[:,0]
    def global_mean(limit):
        v = np.arange(limit+1)
        return np.minimum(c[:,None],np.maximum(forced[:,None],v))@probs(limit)
    one4=global_mean(4)
    one8=global_mean(8)
    # A second 50-step slice can expose a distinguishing goal, even when
    # none exists in the first. Compute what is visible vs how often drawn.
    out = {'draws':{},'unique':{}, 'anchors':{}}
    for key,weights in [('draws', draws), ('unique', unique.astype(np.int64))]:
        for i, family in enumerate(NAMES+['all','fork']):
            keep = (cats==i) if i<6 else ((lens>0) if i==6 else focus)
            w=weights*keep
            def mean(x):return round(float(w@x/w.sum()),5)
            out[key][family]=dict(n=int(w.sum()), valid50=mean(np.minimum(lens,50)),
                valid100=mean(np.minimum(lens,100)), full100=mean(lens>=100),
                no_second=mean(~more), split=mean(a+b), now=mean(a), global4=mean(one4),
                global8=mean(one8), available=mean(c), above4=mean(c>4), second_only=int(w[(counts[:,0]==0)&(counts2[:,0]>0)].sum()),
                mandatory2=int(w[forced>1].sum()),valid2_no_goals=mean(more&(counts2[:,4]==0)))
    for i,(j,k,hidden) in enumerate(bank.pairs,ds.NEW):
        r=info[j]
        if r['style']!='follow':continue
        d=out['anchors'].setdefault(r['stage'],dict(seen=0,mandatory=0,anchors=0,matched=0,anchor_draws=0,all_draws=0,focus_draws=0))
        t=r['starts'][k]
        d['seen']+=int(focus[i])
        d['all_draws']+=int(draws[i])
        d['focus_draws']+=int(draws[i])*int(focus[i])
        d['mandatory']+=int(focus[i] and counts[i,0]>0)
        if r['anchor']==t:
            d['anchors']+=1
            d['anchor_draws']+=int(draws[i])
            d['matched']+=int(np.all(bank.priority[i,r['goals'][0]-t-1,r['col']:r['col']+6]==0))
    out['max_points']=[int(counts[:,k].max())for k in range(5)]
    print('REPORT172',json.dumps(out))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
