"""Offline geometric contrast between the two successful paths. Units degrees, no model loss."""
from pathlib import Path
import numpy as np
import json,sys

def measure(base,report):
    rows=json.loads(report.read_bytes())['rows']
    pool={(r['group'],float(r['branch'])):r for r in json.loads((base/'manifest.json').read_bytes()) if r['style']=='follow'}
    result={}
    for item in rows:
        if not item['stage'].startswith('0-near-'):continue
        group=item['name'].rsplit('-',1)[0]
        arms=slice(item['col'],item['col']+6)
        r=[pool[group,k] for k in (0,1)]
        start=item['clock']+1
        end=min(start+160,*(row['stop']+1 for row in r))
        a,b=[np.load(base/'state'/(v['key']+'.npy'))[start:end,arms] for v in r]
        d=np.rad2deg(a.astype(float)-b)
        j=item['slot']-1
        assert abs(abs(d[j]).max()-item['goal_gap_deg'])<.001
        def calculate(width,weighted):
            error=(d[:width]/2)**2
            n=len(error)
            weight=np.ones(n)
            if weighted=='point':weight[j]+=3
            elif weighted:
                weight+=np.interp(abs(np.arange(n)-j),[0,1,2,3],[1,.75,.25,0])
            return float((error*weight[:,None]).sum()/(14*n+6*(weight-1).sum()))
        result[group]={'stage':item['stage'],'n':len(d),'gt1':int((abs(d).max(1)>1).sum()),'after50_gt1':int((abs(d[50:]).max(1)>1).sum()),'n50_flat':calculate(50,False),'n100_point':calculate(100,'point'),'n160_point':calculate(160,'point'),'n160_flat':calculate(160,False),'n160_cos':calculate(160,True)}
    assert len(result)==93
    return result
if __name__=='__main__':
    print(json.dumps(measure(*map(Path,sys.argv[1:]))))
