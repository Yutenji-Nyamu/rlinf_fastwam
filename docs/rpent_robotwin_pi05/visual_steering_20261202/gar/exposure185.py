"""Read-only GAR 182 exposure audit. Pass the joint registry root. Only NumPy is required."""
import hashlib, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

def audit(base):
    meta = json.loads((base/'draws32.json').read_bytes())
    draws = np.load(base/'draws32.npy', mmap_mode='r')
    assert meta['batch']==32 and len(draws)==6400000
    assert hashlib.sha256(draws.tobytes()).hexdigest()==meta['draw_sha256']
    manifest = json.loads((base/'dense158/manifest159.json').read_bytes())
    flags = np.load(base/'catalog.npy', mmap_mode='r')
    counts = np.stack([np.bincount(half, minlength=len(flags)) for half in np.split(draws, 2)])
    pos = 20080 + 13460
    summary = defaultdict(lambda:np.zeros((2,6), dtype=np.int64))
    check = []
    # Only count coincident rows with same original stage, group and clock.
    track = {}
    for r in manifest:
        ts = np.asarray(r['starts'])
        width = len(ts)*(1+int(r['style'] not in ('follow','recovery')))
        ix = pos + np.arange(len(ts))
        pos += width
        if r['t'] or r['style']!='follow' or 'stage' not in r or r['stage'] not in ('grasp','carry','handle','place','retreat'):
            continue
        end = r['goals'][0]
        near = (ts>=r['focus'][0]) & (ts<=r['focus'][1])
        exact = ts==r['anchor']
        delta = end-ts
        visible = (delta>0)&(delta<=160)
        assert np.all(visible[near]) and exact.sum()==1 and near[exact][0]
        col = (0,7,6,13).index(r['col'])
        assert np.all(flags[ix[visible],delta[visible]-1,col]==2)
        masks = [near,exact,visible,ts==r['anchor']-50,ts==r['anchor']-100,ts<=r['anchor']]
        row = np.stack([counts[:,ix[mask]].sum(axis=1) for mask in masks],axis=-1)
        summary[r['stage']] += row
        for key,clock in zip(ix[near],ts[near]):
            track[int(key)]=(r['stage'],r['group'],int(clock),str(r['branch']),bool(clock==r['anchor']))
        check.append([r['stage'],r['seed'],int(near.sum()),row.tolist()])
    assert pos==len(flags) and len(check)==268 and sum(r[2]for r in check)==6503, (pos,len(flags),len(check),sum(r[2]for r in check))
    phases = []
    from guide182 import targets, COLUMNS
    table = (flags, np.load(base/'lengths.npy'))
    candidates = np.flatnonzero(np.isin(draws, list(track)))
    for phase in (0,1):
        report = defaultdict(lambda:dict(focus=0,anchor=0,anchor_1=0,focus_1=0,paired_group_clocks=0,paired_anchor=0))
        pairs = defaultdict(set)
        for loc in candidates[(candidates//3200000)==phase]:
            stage,name,t,b,anchor = track[int(draws[loc])]
            step,rank = int(loc//32),int(loc%2)
            pairs[step,name,t,stage,anchor].add(b)
            q=report[stage]
            q['focus']+=1
            q['anchor']+=int(anchor)
            batch=draws[32*step+rank:32*(step+1):2]
            n=targets(table,batch,1000,rank,step)[int(loc%32)//2][:,list(COLUMNS)].sum()
            q['focus_1']+=int(n==1)
            q['anchor_1']+=int(n==1 and anchor)
        for (_,_,_,stage,anchor), branches in pairs.items():
            if len(branches)>1:
                report[stage]['paired_updates']+=1
                report[stage]['paired_anchor']+=int(anchor)
        phases.append(dict(report))
    return dict(halves=phases,hash=meta['draw_sha256'],rows=len(check),columns=['legacy_focus','anchor','goal_in160','anchor_minus50','anchor_minus100','through_anchor'],
                counts={k:v.tolist() for k,v in summary.items()},handle104=[c[3]for c in check if c[0]=='handle'and c[1]==104])

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
