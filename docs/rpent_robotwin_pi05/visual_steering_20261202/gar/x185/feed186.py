"""CPU timing on the real 128 windows of one rank, no CUDA or weight writes."""
from concurrent.futures import ThreadPoolExecutor
import time,json,os
import torch,numpy as np
from xdata import D,H,WEIGHTS,Windows
from xmodel import load
from prefix186 import _attach,_plan
import joint186 as j


def main():
    torch.set_num_threads(2)
    proc,model=load(WEIGHTS)
    del model
    old,k,_=_attach(proc)
    keys=np.unique(np.load(D/'draws.npy',mmap_mode='r'))
    src,dst,new=_plan(keys,k)
    slots=np.full(keys[-1]+1,-1,dtype=np.int64)
    slots[keys[dst]]=src
    data=Windows()
    source=j.reader(0)
    def collect(i,parallel):
        before=time.perf_counter()
        ids,*rows=data.batch(i,0)
        first=time.perf_counter()
        index=slots[ids]
        if parallel:
            aux=pool.submit(j.labels_cpu,source,ids)
        else:
            labels=j.labels_cpu(source,ids)
        start=time.perf_counter()
        block=old.index_select(0,torch.from_numpy(index[index>=0]))
        if parallel:
            labels=aux.result()
        end=time.perf_counter()
        return [first-before,start-first,end-start,end-before],(*rows,*labels,block.view(torch.int16).numpy())
    saved=[[],[]]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(13):
            order=i%2
            for z in (order,1-order):
                elapsed,packet=collect(i,z)
                if i:saved[z].append(elapsed)
                if z==order:
                    previous=packet
                else:
                    assert all(np.array_equal(a,b) for a,b in zip(packet,previous))
            del packet,previous
    print(json.dumps(dict(checks=12,per_rank=128,prefix_matches=len(src),missing=len(new),
          milliseconds_median=np.round(1000*np.median(saved,axis=1),2).tolist())))


if __name__=='__main__':main()
