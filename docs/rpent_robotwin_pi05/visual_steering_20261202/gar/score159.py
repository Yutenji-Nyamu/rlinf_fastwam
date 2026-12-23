"""Pair the response metric with actual angles. One scene and one camera input per group."""
from switch155 import G,M,read,write
from response159 import cases
from pathlib import Path
import numpy as np,sys,time
def summary(f):
    data=read(f)
    rows={r['name']:r for r in data['rows']}
    out=[]
    with np.load(f.with_suffix('.npz'))as z:
        for k,ref,t,arm,_,_,paths in cases():
            x,y=paths[0][t,arm],paths[1][t,arm]
            i=int(abs(y-x).argmax())
            vals={}
            for a in sorted(paths):
                labels=[k+'-'+str(a),k+'-'+str(float(a))]
                key=next(l for l in labels if l in z.files)
                use=z[key][t,arm]
                vals[str(a)]=[round(float(np.rad2deg(b[i])),3)for b in (paths[a][t,arm],use)]
            r=rows[k]
            out.append(dict(group=k,seed=ref['seed'],stage=r['stage'],arm='left'if ref['col']==0 else 'right',
                      joint=i+1,at=ref['anchor'],ahead=t+1,angles=vals,
                      gain=round(r['gain'],5),other_steps=round(r['outside'],5),target_rmse=round(r['rmse_deg'],4)))
    assert len(out)==93 and sum(len(v['angles'])for v in out)==data['probes']
    return dict(model=data['model'],step=data['step'],groups=93,inputs=data['probes'],quarter_holdouts=data['quarter_holdouts'],
                aggregate=data['summary'],units='degrees',columns=['teacher','output'],cases=out)
if __name__=='__main__':
    f=G/'handoff159/gar152-one-global_step_44000-follow.json'
    for _ in range(180):
        if f.exists():break
        time.sleep(2)
    y=summary(f)
    write(M/'baseline159.json',y)
    print(y['aggregate'])
