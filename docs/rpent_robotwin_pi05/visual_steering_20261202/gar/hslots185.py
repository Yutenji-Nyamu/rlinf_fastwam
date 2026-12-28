"""Horizon audit, CPU-only. Inputs: joint pool root, follow checkpoint report.
Use unmodified GAR training data and the run's own manifest. No model calls.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import json,sys

def measure(home, report):
    episodes=json.loads((home/'dense158/manifest159.json').read_bytes())
    folder={x['key']:Path(x['folder']) for x in episodes}
    orig={(x['group'],float(x['branch'])):x['key'] for x in episodes if x.get('stage') in ('handle','place','carry','retreat','grasp') and x.get('style')=='follow' and x['t']==0}
    rows=json.loads(report.read_bytes())['rows']
    stops={x['key']:x['stop'] for x in episodes}
    schemes={'24':[24], '40':[40], '80':[80], '160':[160], 'quarters':[40,80,120,160], 'centers':[20,60,100,140], 'slot':[], 'before':[]}
    out=defaultdict(lambda:defaultdict(lambda:[0,0,0.,0]))
    for r in rows:
        label=r['stage']
        legacy=label.startswith('0-') and '-order-' not in label
        if legacy:
            name=r['name'].rsplit('-',1)[0]
            left,right=[orig[name,float(k)] for k in (0,1)]
        else:
            d={float(key):val for key,val in r['branch_keys'].items()}
            left,right=d[0.],d[1.]
        asof=r['clock']
        goal=r['slot']
        col=r['col']
        end=min(stops[left],stops[right])-asof
        a,b=[np.load(folder[k]/'q.npy',mmap_mode='r')[asof:asof+161,col:col+6]for k in [left,right]]
        for tag,ds in schemes.items():
            ds=ds or [goal if tag=='slot' else max(1,goal-4)]
            ds=[d for d in ds if d<min(end,len(a),len(b))]
            if not ds: continue
            sep=np.rad2deg(np.abs(a[ds]-b[ds]).max(axis=1))
            for bucket in ('all',label[:1], 'handle' if label.endswith('-handle') else 'other'):
                z=out[bucket][tag]
                z[0]+=1
                z[1]+=int(np.any(sep>1))
                z[2]+=float((sep>1).mean())
                z[3]+=int(np.any(sep>3))
    print(json.dumps(dict(groups=len(rows),fields=['pairs_with_frame','any_gt1','sum_probability_one_draw_gt1','any_gt3'],results=out)))
if __name__=='__main__':measure(Path(sys.argv[1]),Path(sys.argv[2]))
