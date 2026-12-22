"""Count all available milestones before imposing the K budget. Includes the 12 one-window examples."""
from pathlib import Path
import json,numpy as np
from label114 import draw_mask
from retry_data148 import metadata,EVENTS
from omegaconf import OmegaConf
h=Path(__file__).resolve().parent
job=Path(json.loads((h.parent/'finished.json').read_bytes())['raw']).parents[2]/'gar149a-one'
data=metadata(OmegaConf.load(max(job.glob('launches/*/size_ranking.yaml'))))
result={}
for horizon in (50,100,200):
    lens=[];capacity=[]
    for row in data.rows:
        a,b=row['spans'][0];t=np.arange(a,b);lens.extend(np.minimum(horizon,b-t))
        if row['pool']=='raw':
            mask=draw_mask(row['events'],t,99,horizon=horizon)
            capacity.extend(mask[:,:,[0,6,7,13]].sum((1,2)))
        else:
            steps=np.array([step for role,step,col in row['events']])
            assert np.all(steps<=b)
            capacity.extend(((t[:,None]<steps)&(steps<=t[:,None]+horizon)).sum(1))
    cap=np.r_[capacity,[len(EVENTS)]*12]; lens=np.r_[lens,[50]*12]
    if horizon==50:
        assert np.array_equal(np.minimum(cap,4),(data.priority[:,:,[0,6,7,13]]<=4).sum((1,2)))
    assert len(cap)==20080
    def summarize(rows):
        c=cap[rows];n=lens[rows]
        return dict(starts=len(c),hist=np.bincount(c).tolist(),mean=float(c.mean()),
                    above4=int((c>4).sum()),full=int((n==horizon).sum()),
                    useful=float(n.mean()/horizon))
    result[horizon]=dict(normal=summarize(slice(13460)),recovery=summarize(slice(13460,20068)),
                         isolated=summarize(slice(20068,None)),all=summarize(slice(None)))
print(result,flush=True)
(h/'window151.json').write_text(json.dumps(result,indent=1))
