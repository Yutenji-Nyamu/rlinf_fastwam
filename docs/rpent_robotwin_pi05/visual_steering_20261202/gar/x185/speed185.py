"""X185 只读共享缓存的双卡短测。由持 owner.lock 的调度器独占调用。

原预填已结束后，让独立进程只读持有完整前缀 fd，训练进程交还两卡后执行
CUDA_VISIBLE_DEVICES=5,6 X185_PREFIX=/proc/PID/fd/N rob -Bu speed185.py
按相同总样本数测试，默认每方案计时 4096 窗，可设置 X185_SAMPLES 为 256 的倍数。
报告写 handoff182/x185/speed-时间戳/report.json。首 4 步核对收敛前的逐层参数及梯度，
计时区覆盖后续供数、传输、前向、反向、通信和优化，末步再次核对全部参数。
正式训练目录、原权重、队列和缓存均不写。B128/B256 仅对比吞吐，不参与逐步等价判定。
"""
from pathlib import Path
import os
import sys
import time
import json
import socket
import signal
import subprocess
import mmap
import copy
import gc
import math
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from train185 import ROOT, PY, CACHE_SHAPE, runtime, indices, optim_groups, rates, accumulate

FILE = Path(__file__).resolve()
SAMPLES = int(os.environ.get('X185_SAMPLES','4096'))
WARM = 4
assert __debug__ and SAMPLES%256==0 and 256<=SAMPLES<=32768


def launch():
    from xdata import D, read, write, digest
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='5,6':
        raise ValueError('use physical cards 5,6')
    name=os.environ['X185_PREFIX']
    if not re.fullmatch(r'/proc/\d+/fd/\d+',name):
        raise ValueError('expected /proc/PID/fd/N')
    meta=read(D/'prepared.json')
    assert meta['draws']==digest(D/'draws.npy') and meta['active']==718172
    fd=os.open(name,os.O_RDONLY)
    st=os.fstat(fd)
    assert st.st_size==718172*math.prod(CACHE_SHAPE)*2 and st.st_uid==os.getuid()
    assert 'memfd:x185-prefix' in os.readlink('/proc/self/fd/'+str(fd))
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        env=dict(os.environ, MASTER_ADDR='127.0.0.1', MASTER_PORT=str(s.getsockname()[1]))
    prefix='repeat' if os.environ.get('X185_DIAG')=='repeat' else 'speed'
    output=D/f'{prefix}-{time.time_ns()}'
    output.mkdir()
    print('X185 benchmark',output,'cache inode',st.st_ino,'samples/case',SAMPLES,flush=True)
    ps=[]
    def stop(*args):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    try:
        for rank in range(2):
            ps.append(subprocess.Popen([PY,'-Bu',FILE,'worker',str(rank),str(fd),str(output)],
                      env=env,cwd=ROOT,pass_fds=(fd,)))
        while True:
            codes=[p.poll()for p in ps]
            if all(c==0 for c in codes):
                break
            if any(c not in (0,None)for c in codes):
                if 88 in codes or any(output.glob('oom-*.json')):
                    print('OOM: see partial report',output,flush=True)
                    if (output/'report.json').exists():
                        state=read(output/'report.json')
                        state['oom']=[read(p)for p in output.glob('oom-*.json')]
                        write(output/'report.json',state)
                        if len(state['cases'])>=3:
                            return
                raise RuntimeError(f'benchmark rank exit {codes}')
            time.sleep(.3)
    finally:
        os.close(fd)
        for proc in ps:
            if proc.poll() is None:
                proc.terminate()
        for proc in ps:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class Feed:
    """Single CPU producer and one independent H2D stream per rank."""
    def __init__(self,table,keys,rank):
        from xdata import Windows
        self.rank=rank
        self.table=table
        self.windows=Windows()
        self.slots=np.full(int(keys.max())+1,-1,np.int32)
        self.slots[keys]=np.arange(len(keys))
        self.stream=torch.cuda.Stream()

    def batch(self,i,width,fast):
        k=width//64
        if k==1:
            batch=self.windows.batch(i,self.rank)
        else:
            blocks=[self.windows.batch(i*k+j,self.rank) for j in range(k)]
            batch=[np.concatenate(part)for part in zip(*blocks)]
        ids,*rows=batch
        selected=self.slots[ids]
        assert selected.min()>=0
        ix=torch.from_numpy(selected)
        if not fast:
            ctx=self.table.index_select(0,ix).cuda()
            return (ctx,*(torch.from_numpy(x).cuda() for x in rows))
        # PyTorch's pinned allocator delays reuse until each copy finishes.
        pinned=torch.empty((len(ids),*CACHE_SHAPE),dtype=torch.bfloat16,pin_memory=True)
        torch.index_select(self.table,0,ix,out=pinned)
        packet=[pinned,*(torch.from_numpy(x).pin_memory()for x in rows)]
        with torch.cuda.stream(self.stream):
            values=tuple(x.cuda(non_blocking=True)for x in packet)
            ready=self.stream.record_event()
        return values,ready

    @contextmanager
    def batches(self,steps,width,fast):
        if not fast:
            yield (self.batch(i,width,False) for i in steps)
            return
        with ThreadPoolExecutor(max_workers=1,initializer=torch.cuda.set_device,
                                initargs=(self.rank,)) as pool:
            def emit():
                it=iter(steps)
                pending=pool.submit(self.batch,next(it),width,True)
                stream=torch.cuda.current_stream()
                for nxt in (*it,None):
                    values,event=pending.result()
                    if nxt is not None:
                        pending=pool.submit(self.batch,nxt,width,True)
                    stream.wait_event(event)
                    for x in values:
                        x.record_stream(stream)
                    yield values
            yield emit()


def verify(raw,ref,label,record,grads):
    """Outside timing only. Compare every floating point parameter, not a probe slice."""
    result={}
    for key,items in [('weights',raw.named_parameters()),('gradient',raw.named_parameters())]:
        if key=='gradient' and not grads:
            continue
        values={name:(p.grad if key=='gradient' else p).detach()
                for name,p in items if key!='gradient' or p.grad is not None}
        tag=(label,key)
        if record:
            ref[tag]={name:p.cpu() for name,p in values.items()}
            continue
        old=ref[tag]
        assert old.keys()==values.keys()
        diff=torch.stack([(p-old[name].cuda()).abs().amax()for name,p in values.items()]).tolist()
        result[key]=dict(tensors=len(diff),elements=sum(p.numel()for p in values.values()),
                         max_abs=max(diff),changed={n:d for n,d in zip(values,diff)if d!=0})
    return result


def trial(base,feed,kind,width,ref,rank):
    from xmodel import loss_parts
    from torch.nn.parallel import DistributedDataParallel as DDP
    fast=kind in ('prefetch','bucket64')
    record=kind=='original'
    bucket=kind=='bucket64'
    agree=width==64
    raw=copy.deepcopy(base).cuda().train()
    kwargs=dict(bucket_cap_mb=64,static_graph=True) if bucket else {}
    ddp=DDP(raw,device_ids=[rank],gradient_as_bucket_view=True,**kwargs)
    opt=torch.optim.AdamW(optim_groups(raw),lr=1e-4,weight_decay=.01,betas=(.9,.95),fused=True)
    losses=[]
    diagnostics={}
    def update(i,packet):
        ctx,p,a,m,v=packet
        context=ctx.split(100,1)
        torch.cuda.manual_seed(18500000+i*2+rank)
        opt.zero_grad(set_to_none=True)
        # Exercise the warmup, transition and unfrozen backbone at identical rates.
        lr=rates([0,1999,2999,3999][i] if i<WARM else 4000+i-WARM)
        for group,value in zip(opt.param_groups,lr):
            group['lr']=value
        noise=torch.randn_like(a)
        if width==64:
            loss=accumulate(ddp,context,p,noise,a,m,v,32)
        else:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=ddp(context,p,noise,a,m)
            terms=loss_parts(pred,a,m,v)
            terms.sum().backward()
            loss=terms.detach()
        norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        dist.all_reduce(loss)
        metrics=(loss/2).tolist()
        losses.append([*metrics,norm.item()])
    with feed.batches(range(WARM),width,fast) as source:
        for i,packet in enumerate(source):
            update(i,packet)
            if agree:
                diagnostics[str(i+1)]=verify(raw,ref,i,record,True)
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    # All widths see the exact same timed IDs: begin at flat window 1024.
    start=1024//width
    steps=SAMPLES//width
    begin=time.perf_counter()
    with feed.batches(range(start,start+steps),width,fast)as source:
        for i,packet in enumerate(source,WARM):
            update(i,packet)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-begin
    peak=torch.cuda.max_memory_allocated()/2**30
    reserved=torch.cuda.max_memory_reserved()/2**30
    if agree:
        diagnostics['final']=verify(raw,ref,'final',record,False)
        if not record:
            diagnostics['max_loss_or_norm_delta']=float(np.max(np.abs(np.array(ref['loss'])-np.array(losses))))
            diagnostics['exact']=diagnostics['max_loss_or_norm_delta']==0 and all(
                not row['changed'] for k in [str(i+1)for i in range(WARM)]+['final']
                for row in diagnostics[k].values())
        else:
            ref['loss']=losses
    assert np.isfinite(losses).all()
    return dict(batch=width,method=kind,rank=rank,steps=steps,seconds=elapsed,peak_GiB=peak,
                reserved_GiB=reserved,loss_norm=losses,comparison=diagnostics)


def main(rank,fd,out):
    global torch,dist,np
    import ctypes,datetime
    if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()==1:
        raise RuntimeError('launcher missing')
    import torch
    import numpy as np
    import torch.distributed as dist
    from xdata import WEIGHTS,write
    from xmodel import load,GAR
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    torch.manual_seed(185)
    dist.init_process_group('nccl',rank=rank,world_size=2,timeout=datetime.timedelta(minutes=4),
                            device_id=torch.device('cuda',rank))
    keys=indices('train',0)
    assert len(keys)==718172
    # Private mapping prevents modifying the shared cache even by accident.
    storage=mmap.mmap(fd,0,access=mmap.ACCESS_COPY)
    table=torch.frombuffer(storage,dtype=torch.bfloat16).view(len(keys),*CACHE_SHAPE)
    feed=Feed(table,keys,rank)
    _,model=load(WEIGHTS)
    del model.vlm
    base=GAR(model,200)
    ref={}
    report=dict(samples=SAMPLES,verified_updates=WARM,cache_inode=os.fstat(fd).st_ino,cases=[])
    cases=[('original',64),('prefetch',64),('bucket64',64),('prefetch',128),('prefetch',256)]
    if os.environ.get('X185_DIAG')=='repeat':
        cases=[('original',64),('repeat',64),('native',128),('native',256)]
    for kind,width in cases:
        if width>64:
            ref.clear()
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        if rank==0:
            print('start',kind,width,flush=True)
        try:
            actual=trial(base,feed,kind,width,ref,rank)
        except torch.cuda.OutOfMemoryError as e:
            write(out/f'oom-{rank}.json',dict(rank=rank,batch=width,method=kind,error=str(e)[:500]))
            os._exit(88)
        write(out/f'{kind}-{width}-{rank}.json',actual)
        both=[None,None]
        dist.all_gather_object(both,{k:v for k,v in actual.items()if k not in ('comparison','loss_norm')}
                               |dict(exact=actual['comparison'].get('exact')))
        if not rank:
            seconds=max(r['seconds'] for r in both)
            row=dict(method=kind,batch=width,seconds=round(seconds,4),windows_s=round(SAMPLES/seconds,2),
                     peak_GiB=[round(r['peak_GiB'],3)for r in both],
                     reserved_GiB=[round(r['reserved_GiB'],3)for r in both],
                     exact=all(r['exact'] for r in both) if width==64 and kind!='original' else None)
            report['cases'].append(row)
            write(out/'report.json',report)
            print('X185 speed',row,flush=True)
    dist.destroy_process_group()


if __name__=='__main__':
    if len(sys.argv)==1:
        os.execve(PY,[str(PY),'-Bu',str(FILE),'launch'],runtime())
    elif sys.argv[1]=='launch':
        launch()
    elif sys.argv[1]=='worker':
        main(int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
    else:
        raise ValueError('expected no command-line arguments')
