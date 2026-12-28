"""Horizon audit, CPU-only. Inputs: joint pool root, follow checkpoint report.
Use unmodified GAR training data and the run's own manifest. No model calls.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import json,sys,hashlib

def measure(home, report):
    episodes=json.loads((home/'dense158/manifest159.json').read_bytes())
    folder={x['key']:Path(x['folder']) for x in episodes}
    orig={(x['group'],float(x['branch'])):x['key'] for x in episodes if x.get('stage') in ('handle','place','carry','retreat','grasp') and x.get('style')=='follow' and x['t']==0}
    rows=json.loads(report.read_bytes())['rows']
    draws=np.load(home/'draws32.npy',mmap_mode='r')
    assert hashlib.sha256(draws.tobytes()).hexdigest()==json.loads((home/'draws32.json').read_bytes())['draw_sha256']
    remaining=np.load(home/'lengths.npy')[draws]
    times=[1,8,16,24,32,40,48,64,80,120,160]
    out={'n':len(draws),'action_steps_ge':{str(t):int((remaining>=t).sum())for t in times},
         'strict_more_steps':{str(t):int((remaining>t).sum())for t in times if t<160}}
    groups=defaultdict(list)
    images={}
    valid_pairs=defaultdict(int)
    stops={x['key']:x['stop'] for x in episodes}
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
        for tag,delta in [('goal',goal),('four_before',max(1,goal-4)),('three_quarters',max(1,round(goal*.75)))]:
            if asof+delta<min(stops[left],stops[right]):valid_pairs[tag]+=1
        col=r['col']
        a,b=[np.load(folder[k]/'q.npy',mmap_mode='r')[asof:asof+161,col:col+6]for k in [left,right]]
        n=min(len(a),len(b))
        assert n>goal and np.max(np.abs(a[0]-b[0]))<=1.01e-5
        degrees=np.rad2deg(np.abs(a[:n]-b[:n]).max(axis=1))
        assert abs(degrees[goal]-r['goal_gap_deg'])<.0002
        for k in ['all','slot_1_50' if goal<=50 else 'slot_51_100' if goal<=100 else 'slot_101_160',label]:
            groups[k].append((degrees,goal))
        if label=='0-near-handle':
            views=[np.load(folder[k]/'rgb.npy',mmap_mode='r')for k in (left,right)]
            info={}
            for t in sorted(set([0,8,16,24,32,40,47,48,64,80,160,goal])):
                if t>=n or asof+t>=min(len(m)for m in views):continue
                z=np.abs(views[0][asof+t].astype('int16')-views[1][asof+t].astype('int16'))
                info[str(t)]=[round(float(degrees[t]),4)]+[round(float(i),5) for i in z.mean(axis=(1,2,3))]
            images[str(r['seed'])]=dict(goal=goal,clock=asof,trace=info)
    def tab(data):
        m={}
        for k in times+['goal','four_before','three_quarters']:
            step=lambda goal:{'goal':goal,'four_before':max(1,goal-4),'three_quarters':max(1,round(goal*.75))}.get(k,k)
            d=np.array([v[step(goal)] for v,goal in data if step(goal)<len(v)])
            m[str(k)]=[len(d),int((d>1).sum()),int((d>3).sum()),round(float(np.median(d)),3) if len(d) else None]
        return m
    assert len(rows)==778 and len(images)==18
    out.update(rgb_in_range=dict(valid_pairs),table_fields=['valid','max_gt1deg','max_gt3deg','median_deg'],tables={k:tab(v)for k,v in groups.items()},
               trace_fields=['max_deg','head_RGB_MAE','left_RGB_MAE','right_RGB_MAE'],near_handles=images)
    return out

if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1]),Path(sys.argv[2]))))
