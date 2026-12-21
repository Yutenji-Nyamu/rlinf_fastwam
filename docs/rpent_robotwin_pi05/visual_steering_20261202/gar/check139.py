"""Geometry-only diagnostic across all 15 groups. No synthetic finger contacts."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from cabinet_judge75 import carry_risk

def detect(w,origin,jaw):
    travel=origin[1,1]-w[:,5]
    height=w[:,3]-origin[0,2]
    error=np.max(abs(w[:,1:3]-w[:,4:6]),axis=1)
    out=set()
    if np.linalg.norm(w[99,1:3]-w[99,7:9])>.05:out.add('far')
    i=np.flatnonzero(jaw[200:]>.05)
    if len(i) and error[199+i[0]]>.06:out.add('wide')
    # Retrospective geometry screening, evaluated separately from actual contact checks.
    for start in [200,250]:
        s=start-1
        if s>=len(w)-1 or travel[s]<.125 or height[s]<=.08 or w[s,13]>=.5: continue
        sl=slice(start,start+50)
        before=out.copy()
        if (travel[sl]<.075).any():out.add('reclosed')
        if np.any((height[s]-height[sl]>.06)&(w[sl,13]<.2)):out.add('dropped')
        if w[s,13]>.02:
            xyz=w[s:start+50,1:7].reshape(-1,2,3)
            alert=carry_risk(xyz,0,jaw[sl],False)
            if alert==['release',0]:out.add('escape')
        if (out-before)&{'reclosed','escape','dropped'} and error[sl][-1]>.05:out.add('persist')
    return out

def check(root):
    d=root/'guided-selection'
    totals={}; misses=[]; flagged=[]
    for spec in json.loads((d/'candidates.json').read_bytes()):
        key='pilot' if spec['step']==44000 and spec['budget'] in (0,4) else 'other13'
        folder=d/'rollouts'/spec['label']/'formal/A'
        rows=sorted(folder.glob('seed-*'))
        assert len(rows)==192
        for a in rows:
            origin=np.asarray(json.loads((a/'initial.json').read_bytes())['xyz'])
            w=np.load(a/'scorer.npz')['step_xyz_tcp_grip_qpos'][:300]
            jaw=np.zeros(len(w))
            for t in (200,250):
                if t<len(w):
                    with np.load(a/f'input-{t:04}.npz') as f:
                        jaw[t:t+50]=f['actions'][:min(50,len(w)-t),6]
            tags=detect(w,origin,jaw)
            label='successful' if json.loads((a/'result.json').read_bytes())['native_success'] else 'failed'
            # Opportunities and costs of changing every geometry-compatible first release.
            ix=np.flatnonzero(jaw[200:]>.05)
            geo=end_miss=False
            if len(ix):
                t=199+int(ix[0])
                v=w[t]
                geo=bool(np.max(abs(v[1:3]-v[4:6]))<=.025 and .007<v[3]-v[6]<.12)
                block_end=min(((t+1)//50+1)*50,len(w))-1
                end_miss=geo and np.max(abs(w[block_end,1:3]-w[block_end,4:6]))>.05

            if end_miss:
                flagged.append([spec['step'],spec['budget'],int(a.name[5:]),label,t+1,block_end+1])
            if not tags and label=='failed':
                n=np.flatnonzero(jaw[200:]>.05)
                at=199+int(n[0]) if len(n) else len(w)-1
                def measure(t):
                    v=w[t]
                    return [int(t+1),round(1000*np.max(abs(v[1:3]-v[4:6]))),round(1000*(v[3]-v[6])),
                            round(1000*(origin[1,1]-v[5])),round(1000*np.linalg.norm(v[1:3]-v[7:9])),round(v[13].item(),2)]
                misses.append([spec['step'],spec['budget'],int(a.name[5:]),measure(at),measure(len(w)-1)])
            for group in (key,'all'):
                r=totals.setdefault(group,{}).setdefault(label,Counter())
                r['total']+=1
                r['geometry_ready']+=int(geo)
                r['wide_by_block_end']+=int(end_miss)
                r.update(tags)
                r['two']+=int(bool(tags&{'far','wide'}))
                r['union']+=int(bool(tags))
                r['strict_union']+=int(bool(tags&{'far','wide','persist'}))
                r['with_release']+=int(end_miss or bool(tags&{'far','wide','persist'}))
    totals['misses_columns']='step budget seed at_release end: frame xy_mm height_mm drawer_mm hand_mm jaw'
    totals['release_check']=flagged
    totals['misses']=misses
    return totals

if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1]))))
