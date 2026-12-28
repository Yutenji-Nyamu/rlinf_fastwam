"""Run with the released and derived decks available. Compare real data and transfer costs."""
import importlib.util
import json,sys
from pathlib import Path
import numpy as np

def load_from(folder):
    spec=importlib.util.spec_from_file_location(folder.name,folder/'xdata.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    base=Path(__file__).resolve().parent
    other=base.with_name('x185b128')
    sys.path[:0]=[str(base),str(base.parent/'five182')]
    a,b=map(load_from,(base,other))
    assert (a.BATCH,b.BATCH)==(64,128)
    assert a.D!=b.D and (a.D/'draws.npy').samefile(b.D/'draws.npy')
    assert a.STEPS==2*b.STEPS==120000
    u,v=a.Windows(),b.Windows()
    assert np.array_equal(u.draws,v.draws)
    probes=[0,1,498,499,500,999,1000,1999,2000,10937,31415,53999,54000,59999]
    result=dict(equal_ids=int(u.draws.size),steps_checked=probes,window_count=len(probes)*128,ranks=[])
    for rank in (0,1):
        for step in probes:
            parts=[u.batch(i,rank) for i in (step*2,step*2+1)]
            cur=v.batch(step,rank)
            assert len(cur)==len(parts[0])==5
            for new,old in zip(cur,zip(*parts)):
                assert np.array_equal(new,np.concatenate(old))
        ids=u.draws[:,rank].reshape(-1)
        count=np.sort(np.bincount(ids))[::-1]
        result['ranks'].append(dict(rank=rank,samples=len(ids),distinct=int(sum(count>0)),
            best_case_gpu_coverage={str(n):round(float(count[:n].sum()/len(ids)),6)for n in (32768,65536,98304)}))
    print(json.dumps(result))
if __name__=='__main__':main()
