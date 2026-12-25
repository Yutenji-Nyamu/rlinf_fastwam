"""Confirm which branches have time-aligned far targets in the same source episodes.
Input directory contains manifest159.json and each episode's q.npy and rgb.npy.
Read-only, CPU only. No worker-side sampling changes.
"""
import sys, json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np


def measure(path):
    groups=defaultdict(list)
    for r in json.loads((path/'manifest159.json').read_bytes()):
        if r['style']=='follow':
            groups[r['group']].append(r)
    out=defaultdict(Counter)
    for name,rr in groups.items():
        row=rr[0]
        g=row['goals'][0]
        a,b=row['focus']
        col=row['col']
        d=out[row['stage']]
        d['groups']+=1
        assert all((r['focus'],r['goals'][0],r['col'],r['text'])==
                   (row['focus'],g,col,row['text']) for r in rr)
        q=[np.load(path/r['key']/'q.npy',mmap_mode='r') for r in rr]
        rgb=[np.load(path/r['key']/'rgb.npy',mmap_mode='r') for r in rr]
        assert len(set(v[g,col:col+6].tobytes()for v in q))==len(rr)
        first=max(r['starts'][0]for r in rr)
        d['branches']+=len(rr)
        d['current']+=len(rr)*(b-a+1)
        used=False
        for t in range(max(first,g-100),min(b,g-51)+1):
            assert 51<=g-t<=100
            d['eligible_times']+=1
            if not all(np.array_equal(v[t],q[0][t])for v in q[1:]):
                d['state_diff']+=1
                continue
            if not all(np.array_equal(v[t],rgb[0][t])for v in rgb[1:]):
                d['pixel_diff']+=1
                continue
            d['same_times']+=1
            d['far_starts']+=len(rr)
            used=True
            if all(r['guide'][t+50-r['starts'][0]]==g for r in rr):
                d['kept_starts']+=len(rr)
        d['with_far']+=int(used)
    assert len(groups)==93
    return out


if __name__=='__main__':
    print('REPORT172',json.dumps(measure(Path(sys.argv[1]))))
