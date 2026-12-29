"""Paired prefetch/64 MiB DDP bucket comparison. Invoke with train185.py's
probe supervisor. Reuse the one encoded table; reload all weights each time.
"""
import gc,inspect,linecache,time,os,sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

def run(t, mode,rank,fd,micro):
    import numpy as np, torch
    import torch.distributed as dist
    from xdata import D,BATCH,STEPS,WEIGHTS,Windows,read,write
    import loader185 as ld
    from xmodel import load
    from joint186 import Joint,reader,labels_cpu,accumulate
    from prefix186 import reuse_prefix
    assert mode=='probe' and micro==128 and t.PROBE==16
    torch.cuda.set_device(rank)
    torch.manual_seed(185)
    dist.init_process_group('nccl',rank=rank,world_size=2,device_id=torch.device('cuda',rank))
    ids=t.indices('probe',0)
    proc,base=load(WEIGHTS)
    base.vlm.cuda().eval()
    table=reuse_prefix(proc,base,ids,rank,fd,True,micro,t.cached)
    del base.vlm
    source=reader(rank)
    raw=Joint(base,200).cuda().train()
    del base
    init={k:v.detach().cpu().clone() for k,v in raw.state_dict().items()}
    slots=np.full(int(ids.max())+1,-1,np.int32)
    slots[ids]=np.arange(len(ids))
    # Use the production input path including all additional targets.
    body=inspect.getsource(t.worker)
    code="""def worker(mode,rank,fd,micro):
    from torch.nn.parallel import DistributedDataParallel
    from xdata import D,BATCH,STEPS,Windows,read,write
    from joint186 import labels_cpu,accumulate
    probe=True
    initial=0
""" + body[body.index('    ddp = DistributedDataParallel'):body.index("        write(D/f'probe-rank")].replace('data.source=reader(rank)','data.source=source')+"""
        return dict(steps=step_logs,parameter_sha=h.hexdigest())
"""
    filename='<poolplus-paired>'
    linecache.cache[filename]=(len(code),None,code.splitlines(True),filename)
    env=dict(vars(t),**locals())
    exec(compile(code,filename,'exec'),env)
    ns=SimpleNamespace(**env)
    records={}
    for tag,use in [('A',False),('B',True),('B2',True),('A2',False)]:
        gc.collect()
        torch.cuda.empty_cache()
        raw.zero_grad(set_to_none=True)
        raw.load_state_dict(init)
        torch.manual_seed(185)
        torch.use_deterministic_algorithms(True)
        dist.barrier()
        with ThreadPoolExecutor(max_workers=1,initializer=torch.cuda.set_device,initargs=(rank,)) as pool:
            records[tag]=ld.adapted(ns,ld.Lookahead(pool,rank),use)('probe',rank,fd,micro)
        dist.barrier()
        write(D/f'buckets-{rank}.json',records)
    a=records['A']
    write(D/f'probe-rank{rank}.json',dict(passed=True,batch=BATCH,rank=rank,steps=a['steps'],
          micro=micro,accumulation=1,parameter_sha=a['parameter_sha'],sample=[]))
    dist.destroy_process_group()

def choose(path):
    import json
    rows=[json.loads((path/f'buckets-{rank}.json').read_bytes()) for rank in (0,1)]
    def signature(v):
        return v['parameter_sha'],[(r['parts'],r['lr'],r['norm']) for r in v['steps']]
    same=all(signature(v)==signature(rows[0]['A']) for group in rows for v in group.values())
    def elapsed(ts):
        return (ts[-1]['elapsed']-ts[3]['elapsed'])/12
    sec={k:max(elapsed(g[k]['steps']) for g in rows) for k in ('A','B','B2','A2')}
    peaks={k:max(r['peak_GiB'] for g in rows for r in g[k]['steps']) for k in sec}
    both=sec['B']<sec['A'] and sec['B2']<sec['A2']
    return dict(seconds=sec,peak=peaks,match=same,faster=both,
                loader='bucket64' if same and both else 'prefetch')
