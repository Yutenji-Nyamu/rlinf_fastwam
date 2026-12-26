"""Compare actual 150k and 200k draws, including repeated observations and cache cost."""
from pool182 import *
from locality182 import reorder,report
from budget182 import JOINT
import tempfile

def probe(home):
    info=build(home,'joint',None)
    for r in read(A/'study.json')['items']:
        info.append(dict(paired(r),source='replayed',starts=list(range(r['cut'],r['stop']))))
    stats=read(home/'population.json')
    stats['expanded']=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info)
    stats['starts']=BASE+sum(len(r['starts'])for r in info)
    write(home/'population.json',stats)
    event_catalog(home,info)
    valid=np.load(home/'lengths.npy')
    report_all={}
    for n in (JOINT,150000):
        draw=drawing(home,info,32,'joint',True,probe_steps=n)
        src=draw[0]
        assert len(src)==32*n and len(np.unique(np.bincount(draw[1])))==1
        row=dict(steps=n,total=len(src),tasks=np.bincount(draw[1]).tolist(),unique=len(np.unique(src)),
                 mean_valid=round(float(valid[src].mean()),4),valid_total=int(valid[src].sum(dtype=np.int64)),cases={})
        report_all[str(n)]=row
        print(n,row,flush=True)
        for parts,passes in ([(14,1),(16,1),(18,1),(24,1),(24,2),(28,2),(30,2),(32,2)] if n==JOINT else [(16,1),(18,1),(24,2)]):
            z,edges=reorder(draw,32,parts,passes)
            plan=report(draw,32,z,edges,valid)
            visits=[np.unique(z[a*32:b*32])for a,b in zip(edges,edges[1:])]
            start=np.zeros(len(valid),dtype='i2')
            for i,v in enumerate(visits):start[v]+=1
            plan.update(mean_parts=round(float(start[src].mean()),3),step_budget=n,
                        min_slots=min(map(len,visits)),max_slots=max(map(len,visits)),
                        reused=int((start>1).sum()),first_half=len(np.unique(z[:len(src)//2])))
            row['cases'][f'{parts}-{passes}']=plan
            print(n,parts,passes,plan['slots'],plan['max_gib'],plan['duplicate_pct'],plan['first_half'],flush=True)
            write(A/'budget-dry182.json',report_all)
    return report_all

if __name__=='__main__':
    import os
    os.nice(12)
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    with tempfile.TemporaryDirectory(dir=A)as dst:probe(Path(dst))
