"""CPU-only GAR 185 full schedule check, using the actual training and target maps."""
import os,sys,hashlib,time,json
from pathlib import Path
import numpy as np
from joint_deck185 import M,D,W,J,LABELS,read
from physical185 import build
import durable185
from build182 import JOBS

def main():
    assert not os.getenv('CUDA_VISIBLE_DEVICES') and __debug__
    a=read(J/'audit185.json')
    schedule=read(J/'draws64.json')
    assert a['episodes']==2799 and a['added']==18001 and a['physical_starts']==617684
    assert schedule['steps']==125000 and schedule['batch']==64 and schedule['draws']==8000000
    assert schedule['draw_sha256']==a['draw_sha256']
    assert read(D/'active159.json')['map']==str(J/'active/64-0/slots.npy')
    assert durable185.saved(JOBS/'gar185-five')==0
    assert (D/'storage159.py').read_text().count('selected = [125000, other, 112500, 100000]')==1
    assert all(hashlib.sha256((D/k).read_bytes()).hexdigest()==v
               for k,v in read(D/'joint185-code.json').items())
    edges=schedule['edges']
    seq=np.load(J/'draws64.npy',mmap_mode='r').reshape(-1)
    assert len(seq)==8000000 and len(edges)==31 and edges[0]==0 and edges[-1]==125000
    mapping=build(W)
    avail=np.zeros(5,dtype='int64')
    ext=0
    slots=[]
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        f=J/'active'/f'64-{i}'
        meta=read(f/'map.json')
        assert (meta['lo'],meta['hi'],meta['part'],meta['batch'])==(lo,hi,i,64)
        assert lo<hi and not lo%500 and not hi%500 and meta['gib']<=1000
        active=np.load(f/'slots.npy',mmap_mode='r')
        ids=np.load(f/'order.npy')
        assert np.array_equal(active[ids],np.arange(meta['slots']))
        take=seq[64*lo:64*hi]
        assert np.all(active[take]>=0) and np.all(active[take]<len(ids))
        slots.append(int(len(ids)))
        labels=mapping.keys(take)
        assert np.all(labels[:,0]>=0)
        avail+=(labels>=0).sum(axis=0)
        ext+=int((labels[:,0]>=599683).sum())
    assert ext==a['new_samples']
    result=dict(steps=edges[-1],batch=64,windows=len(seq),segments=len(slots),all_cache_entries=sum(slots),
                added_draws=ext,valid=avail.tolist(),draw_sha256=a['draw_sha256'],max_gib=schedule['max_gib'])
    if '--labels' in sys.argv:
        # build182 prepends the historical root, which also contains fk185.py.
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from labels185 import Reader
        import torch
        torch.set_num_threads(1)
        assert read(W/'pi185/labels185.json')['keys']==617684
        r=Reader(W,LABELS)
        wall=[]
        for p in edges[:-1]:
            st=time.monotonic()
            x=r(seq[p*64:p*64+16])
            wall.append(time.monotonic()-st)
            assert x['visible'][:,0].all() and torch.isfinite(x['features']).all()
        result.update(read_windows=16*len(wall),median_cpu_ms=round(1000*float(np.median(wall)),3))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
