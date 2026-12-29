"""Isolated A/A and A/B classifier. Use the deployed worker and one read-only table.
No writes to production probe records, model, optimizer, iteration or random streams.
"""
import sys, os, socket, subprocess, hashlib, inspect, linecache, time, json
from pathlib import Path
import train185 as t

HERE=Path(__file__).resolve().parent
T=HERE.parents[1]/'handoff182/x186/turn186'
def diagnostic(net,data,slots,table,rank):
    import torch
    from joint186 import loss_parts,relative,supervision,fk185
    from xdata import write
    batches=[]
    for j in range(2):
        ids,*vals=data.batch(j,rank)
        batches.append((table.index_select(0,torch.from_numpy(slots[ids])).cuda().split(100,1),*vals))
    params=list(net.tr.blocks.parameters())
    report=[]
    for i,(ctx,*batch) in enumerate(batches):
        torch.cuda.manual_seed(18500000+2*i+rank)
        p,a,m,v,start,spans,f,vis=[torch.from_numpy(x).cuda() for x in batch]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,grids=net(ctx,p,torch.randn_like(a),a,m,v)
        parts=loss_parts(pred,a,m,v)
        rel=.015*relative(pred,a,v,start,spans).mean()
        space=.30*supervision.spatial(grids,f,vis,delta=True).mean()
        row=dict(parts=parts.tolist()+[rel.item(),space.item()],coop=int(fk185.cooperation_mask(start,spans,v).any(1).sum()))
        def grad(loss):
            return torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        def dot(g,h):
            return sum((x.float()*y.float()).sum() for x,y in zip(g,h) if x is not None and y is not None).item()
        orig=grad(parts.sum())
        n=dot(orig,orig)**.5
        row['action']=n
        for name,value in [('relative',rel),('space',space)]:
            g=grad(value)
            size=dot(g,g)**.5
            row[name]=dict(norm=size,ratio=size/n,cos=dot(g,orig)/max(n*size,1e-30))
            del g
        report.append(row)
        print('shared block gradient',row,flush=True)
        del pred,grids,orig,parts,rel,space,value
    write(T/f'diagnostic-{rank}.json',dict(steps=16,rows=report))

def check():
    from statistics import median
    def read(p):return json.loads(p.read_text())
    off,on=(read(T.parent/f'probe-{k}.json') for k in ('off','prefetch'))
    assert all(off[k]==on[k] for k in ('base','batch','draws','micro','accumulation'))
    assert off['micro']==128 and off['batch']==256
    rr=[read(T/f'proof-{r}.json') for r in (0,1)]
    assert all(r['checked']==16 for r in rr)
    def digest(k):
        return [(row['parameter_sha'],[(s['parts'],s['norm'],s['lr'])for s in row['steps']])
                for row in (r['rows'][k] for r in rr)]
    def elapsed(k):
        return [(steps[-1]['elapsed']-steps[3]['elapsed'])/12
                for steps in (r['rows'][k]['steps']for r in rr)]
    def diff(k,h):
        return {field:max(abs(a[field]-b[field]) for r in rr
                      for a,b in zip(r['rows'][k]['steps'],r['rows'][h]['steps']))
                for field in ('loss','norm')}
    aa=digest('A')==digest('A2')==digest('A3')
    ab=digest('A')==digest('B')==digest('B2')
    fixed=digest('fixed_A')==digest('fixed_B')
    times={k:elapsed(k) for k in rr[0]['rows']}
    plain=['A','A2','A3']
    repeat=[diff(k,h)for k,h in (('A','A2'),('A2','A3'),('A','A3'))]
    cross=[diff(k,h)for k in plain for h in ('B','B2')]
    within=all(median(x[f]for x in cross)<=max(x[f] for x in repeat) for f in ('loss','norm'))
    faster=all(max(times[k][r] for k in ('B','B2'))<min(times[k][r]for k in plain)for r in (0,1))
    doc=dict(exact_repeat=aa,exact_cross=ab,fixed=fixed,repeat=repeat,cross=cross,
             seconds=times,within=within,faster=faster,feed_batches=32)
    (T/'comparison.json').write_text(json.dumps(doc))
    print('isolation',doc,flush=True)
    assert fixed and faster and (ab or (not aa and within)), 'retain default loader'

def worker(rank,fd):
    import numpy as np, torch
    import torch.distributed as dist
    import loader185 as ld
    from xdata import Windows, D, WEIGHTS, write
    from xmodel import load
    from joint186 import Joint, reader, labels_cpu
    from concurrent.futures import ThreadPoolExecutor
    torch.cuda.set_device(rank)
    torch.manual_seed(185)
    dist.init_process_group('nccl',rank=rank,world_size=2,device_id=torch.device('cuda',rank))
    ids=t.indices('probe',0)
    proc,base=load(WEIGHTS)
    base.vlm.cuda().eval()
    table=t.cached(proc,base,ids,rank,fd,True,128)
    del base.vlm
    torch.cuda.empty_cache()
    source=reader(rank)
    raw=Joint(base,200).cuda().train()
    init={k:v.detach().cpu().clone()for k,v in raw.state_dict().items()}
    slots=np.full(int(ids.max())+1,-1,np.int32)
    slots[ids]=np.arange(len(ids))
    # Check the entire two-rank feed on the same stream implementation, outside the timer.
    class Data(Windows):
        def batch(self,i,rank):
            b=super().batch(i,rank)
            return (*b,*labels_cpu(source,b[0]))
    data=Data()
    with ThreadPoolExecutor(max_workers=1,initializer=torch.cuda.set_device,initargs=(rank,)) as pool:
        cursor=ld.Lookahead(pool,rank)
        for i in range(t.PROBE):
            dev=cursor.take(i,data,slots,table,t.PROBE)
            ix,*rows=data.batch(i,rank)
            assert torch.equal(dev[0].cpu(),table.index_select(0,torch.from_numpy(slots[ix])))
            assert len(rows)==len(dev)-1 and all(torch.equal(v.cpu(),torch.from_numpy(r))for v,r in zip(dev[1:],rows))
            del dev,rows
    print('checked',rank,t.PROBE,'batches',flush=True)
    body=inspect.getsource(t.worker)
    start=body.index('    ddp = DistributedDataParallel')
    end=body.index("        write(D/f'probe-rank")
    inner="""def worker(mode,rank,fd,micro):
    from torch.nn.parallel import DistributedDataParallel
    from xdata import D,BATCH,STEPS,Windows
    from joint186 import labels_cpu, accumulate
    probe=True
    initial=0
    history={}
""" + body[start:end].replace('data.source=reader(rank)','data.source=source')+"""
        return dict(steps=step_logs,parameter_sha=h.hexdigest())
"""
    filename='<joint186-fixed-input>'
    linecache.cache[filename]=(len(inner),None,inner.splitlines(True),filename)
    env=dict(vars(t))
    env.update(locals())
    exec(compile(inner,filename,'exec'),env)
    from types import SimpleNamespace
    ns=SimpleNamespace(**env)
    reports={}
    for tag,safe,pre in [('A',False,False),('B',False,True),('A2',False,False),
                         ('B2',False,True),('A3',False,False),
                         ('fixed_A',True,False),('fixed_B',True,True)]:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        raw.zero_grad(set_to_none=True)
        raw.load_state_dict(init)
        torch.manual_seed(185)
        torch.use_deterministic_algorithms(safe)
        dist.barrier()
        with ThreadPoolExecutor(max_workers=1,initializer=torch.cuda.set_device,initargs=(rank,)) as pool:
            fn=ld.adapted(ns,ld.Lookahead(pool,rank),False) if pre else ns.worker
            reports[tag]=fn('probe',rank,fd,128)
        dist.barrier()
        write(T/f'proof-{rank}.json',dict(checked=t.PROBE,rows=reports))
        print(tag,reports[tag]['parameter_sha'],flush=True)
    torch.use_deterministic_algorithms(False)
    raw.zero_grad(set_to_none=True)
    diagnostic(raw,data,slots,table,rank)
    dist.destroy_process_group()

def run():
    fd=t.shared_fd()
    os.ftruncate(fd,len(t.indices('probe',0))*409600)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(s.getsockname()[1]))
    children=[]
    try:
        for r in range(2):
            children.append(subprocess.Popen([t.PY,'-Bu',__file__,'inner',str(r),str(fd)],
                env=env,cwd=HERE,pass_fds=(fd,)))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (0,None) for p in children):raise RuntimeError('replay rank failed')
            time.sleep(.5)
        assert all(p.returncode==0 for p in children)
    finally:
        os.close(fd)
        for p in children:
            if p.poll() is None:p.terminate()
            p.wait()

if __name__=='__main__':
    if len(sys.argv)==1:
        env=dict(t.runtime(),CUBLAS_WORKSPACE_CONFIG=':4096:8')
        os.execve(t.PY,[str(t.PY),'-Bu',__file__,'inner'],env)
    elif len(sys.argv)==2:
        run()
        check()
    else:worker(*map(int,sys.argv[2:]))
