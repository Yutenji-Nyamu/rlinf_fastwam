"""GAR 170 B32 replay using deployed sampler metadata. No model, frames or queue changes.

Use the same Python path as the 170 worker. Pass the train170-32-12
directory, dense158/manifest159.json and gar170-one/recipe.json.
Print aggregate counts to stdout. The largest horizon is a measurement only.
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
    out = dict(steps=100000, batch=32, seed=1000,
               focus_starts=[int((a[focus]>0).sum()) for a in segments],
               focus_draws=[int(a[focus].sum()) for a in segments])
    for name, weights in [('unique', unique.astype(np.int64)), ('draws', draws)]:
        out[name] = {}
        for i, family in enumerate(NAMES + ['all', 'fork']):
            keep = (cats == i) if i < 6 else ((lens > 0) if i == 6 else focus)
            w = weights * keep
            cnt = int(w.sum())
            tab = {'count': cnt}
            for h in (50,100,200):
                steps = int(w @ np.minimum(lens, h))
                v = dict(actions=steps, valid_pct=round(100*steps/(h*cnt),3),
                         full=int(w[lens>=h].sum()))
                if family == 'follow':
                    v['first_goal_in_range'] = int(w[(0<goal)&(goal<=h)].sum())
                tab[str(h)] = v
            out[name][family] = tab
    print('HORIZON171', json.dumps(out, separators=(',',':')))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
