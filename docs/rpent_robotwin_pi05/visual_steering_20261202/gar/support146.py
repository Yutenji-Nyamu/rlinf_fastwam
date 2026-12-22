"""Which training segments actually supervise the regrasp shape? No model or GPU needed."""
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
import pyarrow.parquet as pq
from train142_data import metadata
from omegaconf import OmegaConf

def main(file,out):
    cfg=OmegaConf.create(dict(actor=dict(mix142=str(file),seed=1000),runner=dict(max_steps=50000)))
    data=metadata(cfg)
    triplet=np.full((50,4),False)
    triplet[11,1]=True
    triplet[[23,39],0]=True
    cols=data.priority[:,:,[0,6,7,13]]
    exact=np.flatnonzero(np.logical_or.reduce([np.all((cols<=k)==triplet[None],axis=(1,2))for k in range(1,5)]))
    assert len(exact)==4
    results=[]
    totals=Counter()
    for i in range(len(cols)):
        if cols[i,11,1]>4 and i not in exact:continue
        pool,row,t,n=data.at(i)
        if pool=='raw':continue
        from pool140_index import select
        evt=select(row['events'],t,t+n,4)
        name=next((s for s,when,col in evt if when==t+12 and col==6),'?')
        totals[name]+=1
        if i not in exact:continue
        f=Path(row['root'])/f"data/chunk-000/episode_{row['episode']:06d}.parquet"
        arr=pq.read_table(f,columns=['action'])['action']
        values=[round(float(arr[t+j-1].as_py()[6]),5) for j in (1,12,24,40)]
        results.append(dict(pool=pool,episode=row['episode'],start=t,index=i,events=evt,open=values))
    out.write_text(json.dumps(dict(exact=exact.tolist(),recovery=results,slot12=totals),indent=1))
    print(out.read_text()[:1300])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
