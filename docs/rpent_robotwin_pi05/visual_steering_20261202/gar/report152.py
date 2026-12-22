"""Snapshot the physical results, target timing and camera agreement without exporting machine paths."""
from pathlib import Path
from collections import Counter
import json,numpy as np,sys
from capture152 import recipes,H,OUT,read
def describe(folder):
    with np.load(folder)as z:
        p=z['xyz'][:,2];e=json.loads(str(z['events']));q=z['commands']
        return dict(peak=round(1000*float(p.max()),2),
            sustained=round(1000*float(np.sort(p)[-10]),2),
            stages={k:b-a+1 for k,(a,b) in e.items()},max_control_delta=round(float(abs(np.diff(q[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max()),6))
def report():
    items=recipes();rows={}
    for tag in ('normal','fast','careful','lift_high'):
        rows[tag]=[]
        for r in items:
            seed=r['seed']
            if tag=='normal'and r['style']=='fast':
                mode='normal'
                stats=read(H/f'variants152/{seed}.json')[mode]
                path=H/f'variants152/{seed}-normal.npz'
            elif r['style']==tag:
                mode=r['tag']
                stats=r
                path=H/r['path']
            else:continue
            rows[tag].append(dict(seed=seed,episode=r['episode'],mode=mode,steps=stats['n'],natural=stats['win'],
                    stable=stats['ok'],transfer_mm=stats['objz'],**describe(path)))
        v=rows[tag]
        assert len(v)==34 and all(t['natural']for t in v)
        if tag!='normal':assert all(t['stable']for t in v)
        print(tag,Counter(r['mode']for r in v),np.median([u['steps'] for u in v]))
        for k in ('transfer_mm','peak','sustained','max_control_delta'):
            dif=np.array([u[k]-b[k] for u,b in zip(v,rows['normal'])])
            print(k,np.percentile(dif,(0,50,100)).round(3))
    rows['recoveries']=sorted([dict(seed=r['seed'],kind=r['tag'],end=r['n'],start=r['cut'],phases=r['stages'])for r in items if r['style']=='recovery'],key=lambda r:r['seed'])
    rows['reacquire']=sorted([read(f) for f in H.glob('test152-*.json')],key=lambda r:r['seed'])
    assert len(rows['reacquire'])==5 and all(r['both_fingers'] and max(r['goals_max_error'])<1e-5 for r in rows['reacquire'])
    (H/'design152.json').write_text(json.dumps(rows,separators=(',',':')))
    print('done',len(rows['recoveries']))
if __name__=='__main__':report()
