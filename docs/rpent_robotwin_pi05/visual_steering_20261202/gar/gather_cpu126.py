"""Reference CPU-only measurement. Run with GAR training on PYTHONPATH and CUDA disabled.
The original host used logical cores 80-87. Lift one 272 MiB batch per rank from pageable memory.
"""

import torch, json, time, random, statistics, os, threading
from types import SimpleNamespace
from gar_prefix125 import LazyPrefix
torch.set_num_threads(1)
results=[{},{}]
sync=threading.Barrier(2,timeout=75)
def bench(rank):
 os.sched_setaffinity(0,list(range(80+4*rank,84+4*rank)))
 cfg={'gar_parallel_gather126':False}
 obj=object.__new__(LazyPrefix)
 obj.worker=SimpleNamespace(cfg=SimpleNamespace(actor=cfg))
 obj.pool=None
 # Scatter 512 rows per worker in pageable RAM (8.51 GiB). Only the destination is pinned in training.
 shape=(18,2,1,968,256)
 obj.bank={}
 for i in range(512):
  obj.bank[i]=torch.full(shape, i%251,dtype=torch.bfloat16)
 obj.stage=torch.empty((16,*shape),dtype=torch.bfloat16)
 src=random.Random(126+rank)
 for i in range(110):
  keys=src.sample(range(512),16)
  for flag in ([False,True] if i%2 else [True,False]):
   cfg['gar_parallel_gather126']=flag
   sync.wait()
   begin=time.perf_counter()
   obj._gather(keys)
   ms=(time.perf_counter()-begin)*1000
   if i>=10:results[rank].setdefault(str(flag),[]).append(round(ms,4))
   if i in (0,9,19,49,79,109):
    assert all(torch.equal(x,obj.bank[k]) for x,k in zip(obj.stage,keys))
 obj.pool.shutdown()
ts=[threading.Thread(target=bench,args=(r,)) for r in range(2)]
for t in ts:t.start()
for t in ts:t.join()
for k in ('False','True'):
 vals=sorted(max(a,b)for a,b in zip(results[0][k],results[1][k]))
 assert len(vals)==100
 print(k,statistics.median(vals),statistics.mean(vals),vals[94],max(vals))
print('METRICS126='+json.dumps(results))
