"""Score pi182 and X186 predictions with identical target pairs, TCP definitions and thresholds."""
import json,sys
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np
L=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(L))
from evalfollow import cases,metrics,BASE
from xdata import FK

def summarize(rows):
    def count(unit,cut):
        subset=[a for a in rows if a[1]['hand'][unit]['target_gap']>=cut]
        result=dict(n=len(subset))
        if not subset:return result
        for i,k in enumerate(('pi180','x50')):
            v=[a[i]['hand'][unit]for a in subset]
            result[k]=dict(half=sum(r['target_gain']>=.5 for r in v),
                approximate=sum(.9<=r['target_gain']<=1.1 for r in v),
                median_response=median(r['predicted_gap']for r in v),
                median_gain=median(r['target_gain']for r in v))
        return result
    return {'mm':count('mm',10),'deg':count('deg',5)}
def main():
    folder=L.parents[1]/'handoff182/joint/follow'
    fk=FK(BASE/'kinematics.npz')
    old={r['name']:r for r in json.loads((folder/'180000.json').read_bytes())['rows']}
    new={r['name']:r for r in json.loads((BASE/'eval/step-050000/follow/report.json').read_bytes())['rows']}
    assert set(old)==set(new) and len(old)==778
    rows=defaultdict(list)
    with np.load(folder/'180000.npz')as archive:
        for ref,j,arm,rgb,state,paths in cases('joint'):
            name=ref['name']
            assert all(old[name][k]==new[name][k]==ref[k]for k in ('slot','seed','stage','name','col','clock'))
            def at(level):
                key=next(k for k in paths if k==level)
                return fk.ee(archive[name+'-'+str(key)])
            result=metrics(ref,j,{k:fk.ee(paths[k])for k in [0,1]},dict(enumerate([at(0),at(1)])))
            pair=result,new[name]
            for dim in ['mm','deg']:
                assert abs(result['hand'][dim]['target_gap']-new[name]['hand'][dim]['target_gap'])<1e-5
            for key in ['all',ref['stage'][0],ref['stage']]:rows[key].append(pair)
    assert len(rows['all'])==778
    return {k:summarize(a) for k,a in sorted(rows.items())}
if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False))
