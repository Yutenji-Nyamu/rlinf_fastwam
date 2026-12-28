"""Run from review146/x185. The external 182 owner selects CUDA 5,6 and owns retries.

python3 -Bu train185.py prepare   # CPU only
python3 -Bu train185.py probe     # real 64 batch, both optimizer stages, no published weights
python3 -Bu train185.py train     # resume atomically at a completed 500-step boundary
"""
from pathlib import Path
import argparse
from contextlib import nullcontext
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PY = Path.home()/'venvs/fastwam-7faa-py310-cu128/bin/python'
VERS = 185
CACHE_SHAPE = (200, 1024)
PROBE = 4
MICROS = (32, 16, 8)
def shared_fd():
    """Python 3.10 in the 183 venv omits os.memfd_create; use the Linux ABI."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, 'memfd_create'):
        fn = libc.memfd_create
        fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        fd = fn(b'x185-prefix', 1)
    else:
        if os.uname().machine != 'x86_64':
            raise RuntimeError('memfd_create ABI unavailable')
        fd = libc.syscall(319, b'x185-prefix', 1)
    if fd < 0:
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err))
    return fd

RUN = ROOT.parents[1]/'handoff182/x185/run'


def runtime():
    env = dict(os.environ)
    for k in ('LD_PRELOAD','RLINF_OPENDW_GPU_SCOPE_MANIFEST','VK_DRIVER_FILES',
              'VK_ICD_FILENAMES','PYTHONHOME','RANK','LOCAL_RANK','WORLD_SIZE'):
        env.pop(k, None)
    env.update(PYTHONPATH=os.pathsep.join(map(str, (Path.home()/'gar183/xt',
               ROOT.parent/'baseline183/src/xvla',ROOT.parent/'five182'))),
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    return env


def entry():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','check','probe','train'))
    parser.add_argument('--inner',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--rank',type=int,choices=(0,1),help=argparse.SUPPRESS)
    parser.add_argument('--fd',type=int,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.inner:
        env = runtime()
        if args.mode in ('prepare','check'):
            env['CUDA_VISIBLE_DEVICES']=''
        elif env.get('CUDA_VISIBLE_DEVICES')!='5,6':
            raise RuntimeError('expected CUDA_VISIBLE_DEVICES=5,6')
        os.execve(PY, [str(PY),'-Bu',str(Path(__file__).resolve()),args.mode,'--inner'],env)
    from xdata import D, prepare
    if args.mode=='prepare':
        prepare()
    elif args.mode=='check':
        import check185
        check185.main()
    elif args.rank is None:
        supervise(args.mode)
    else:
        import torch
        try:
            worker(args.mode, args.rank, args.fd, int(os.environ['X185_MICRO']))
        except RuntimeError as exc:
            # Host exhaustion, detached devices and ordinary bugs are not reasons
            # to shrink a measured GPU microbatch.
            if not ((isinstance(exc,torch.cuda.OutOfMemoryError) and 'cuda' in str(exc).lower()) or
                    'cuda out of memory' in str(exc).lower() or
                    'cuda error: out of memory' in str(exc).lower()):
                raise
            from xdata import write
            write(D/f"capacity-{os.environ['X185_RUN']}-{args.rank}.json",
                  dict(rank=args.rank,mode=args.mode,micro=int(os.environ['X185_MICRO']),
                       error=str(exc)[:800],time=time.time()))
            print('X185 GPU allocation failed on rank',args.rank,flush=True)
            os._exit(88)


def progress():
    from xdata import read
    latest = RUN/'latest.json'
    if not latest.is_file():
        return 0
    step = read(latest)['step']
    assert 0<step<=120000 and step%500==0
    for name in ('step','optimizer'):
        p = RUN/f'{name}-{step:06d}.pt'
        assert p.is_file() and p.stat().st_size==read(latest)[name+'_bytes']
    return step


def indices(mode, step):
    from xdata import D,BATCH
    import numpy as np
    samples = np.load(D/'draws.npy', mmap_mode='r')
    remaining = samples[:PROBE*BATCH] if mode=='probe' else samples[step*BATCH:]
    return np.unique(remaining)


class DeviceCapacity(RuntimeError):
    pass


def handoff(step, token):
    from xdata import write
    assert step and step==progress()
    write(RUN/'yielded.json',dict(step=step,token=token,exit=75,time=time.time()))
    print('X185_YIELD checkpoint',step,flush=True)


def supervise(mode):
    from xdata import D, read
    first = MICROS[0] if mode=='probe' else read(D/'probe.json')['micro']
    for micro in MICROS[MICROS.index(first):]:
        try:
            if mode=='probe' or micro!=first:
                attempt('probe', micro)
            if mode=='train':
                attempt('train', micro)
            return
        except DeviceCapacity:
            print('X185 retry smaller only after device allocation failure',micro)
    raise RuntimeError('X185_CAPACITY_EXHAUSTED at 8x4, global batch held at 64')


def attempt(mode, micro):
    from xdata import D,STEPS,read,write,UPSTREAM,digest,WEIGHTS
    RUN.mkdir(exist_ok=True)
    meta = read(D/'prepared.json')
    assert meta['batch']==64 and meta['steps']==STEPS and meta['version']==VERS and meta['draws']==digest(D/'draws.npy')
    assert meta['base']==UPSTREAM
    probe = mode=='probe'
    if probe:
        assert digest(WEIGHTS/'model.safetensors')==UPSTREAM
    else:
        test = read(D/'probe.json')
        assert test['passed'] and test['draws']==meta['draws'] and test['base']==UPSTREAM
        assert test['micro']==micro and test['micro']*test['accumulation']==32
    initial = 0 if probe else progress()
    if initial==STEPS:
        publish_done()
        return
    if not probe and initial and (D/'request-yield').exists():
        handoff(initial,'preflight')
        raise SystemExit(75)
    if shutil.disk_usage(D).free < 18*2**30:
        raise OSError('not enough free fast disk for atomic checkpoints')
    count = len(indices(mode, initial))
    size = count*CACHE_SHAPE[0]*CACHE_SHAPE[1]*2
    free = int(next(l for l in Path('/proc/meminfo').read_text().splitlines()
                    if l.startswith('MemAvailable:')).split()[1])*1024
    print(mode,'from',initial,'cache keys',count,'GiB',round(size/2**30,2),'available',round(free/2**30,2),
          'micro',micro,'accumulation',32//micro,'global',64)
    if free < size+80*2**30:
        raise MemoryError('insufficient free host RAM for frozen prefix')
    fd = shared_fd()
    os.ftruncate(fd, size)
    with socket.socket() as port:
        port.bind(('127.0.0.1',0))
        token=str(time.time_ns())
        env = dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port.getsockname()[1]),
                   X185_MICRO=str(micro),X185_RUN=token)
    workers=[]
    def interrupted(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for rank in (0,1):
            workers.append(subprocess.Popen([PY,'-Bu',Path(__file__).resolve(),mode,'--inner','--rank',str(rank),
                           '--fd',str(fd)],env=env,cwd=ROOT,pass_fds=(fd,)))
        while True:
            codes=[p.poll()for p in workers]
            if all(c==0 for c in codes):
                break
            if any(c not in (0,None)for c in codes):
                if 88 in codes or any(D.glob(f'capacity-{token}-*.json')):
                    raise DeviceCapacity()
                failed = next(c for c in codes if c not in (0,None))
                raise RuntimeError(f'X185 {mode} rank exit {failed} (all {codes})')
            time.sleep(1)
    finally:
        os.close(fd)
        for p in workers:
            if p.poll() is None:
                p.terminate()
        for p in workers:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    if probe:
        records = [read(D/f'probe-rank{r}.json') for r in (0,1)]
        assert all(v['passed'] and v['batch']==64 and v['micro']==micro for v in records)
        assert records[0]['sample']==records[1]['sample']
        write(D/'probe.json',dict(passed=True,batch=64,version=VERS,draws=meta['draws'],base=UPSTREAM,ranks=records,
                                  micro=micro,accumulation=32//micro))
    else:
        marker=RUN/'yielded.json'
        if marker.exists() and read(marker)['token']==token:
            assert read(marker)['step']==progress()
            raise SystemExit(75)
        publish_done()


def publish_done():
    from xdata import STEPS,read,write
    assert progress()==STEPS
    info = read(RUN/'latest.json')
    assert all((RUN/f'step-{k:06d}.pt').is_file() for k in info['evaluation'])
    write(RUN/'done.json',info)
    print('finished',info)


class Block:
    """Contiguous frame batches keep the original compressed episode readers hot."""
    def __init__(self, keys, vocab, batch=64):
        from xdata import Frames
        self.data = Frames()
        self.keys,self.vocab,self.batch=keys,vocab,batch

    def __len__(self):
        return (len(self.keys)+self.batch-1)//self.batch

    def __getitem__(self, n):
        import numpy as np
        import torch
        keys=self.keys[n*self.batch:(n+1)*self.batch]
        if not len(keys):
            raise IndexError(n)
        pixels,words=zip(*(self.data[k] for k in keys))
        return n*self.batch,torch.from_numpy(np.stack(pixels)),self.vocab[list(words)]


def cached(proc,base,keys,rank,fd,probe,micro):
    from xdata import D,read
    from xmodel import features
    from torch.utils.data import DataLoader
    import mmap
    import torch
    import torch.distributed as dist
    storage = mmap.mmap(fd,0)
    table = torch.frombuffer(storage, dtype=torch.bfloat16).view(len(keys),*CACHE_SHAPE)
    cut = (len(keys)+1)//2
    lo, hi = ((0,cut),(cut,len(keys)))[rank]
    prompts = proc.encode_language(read(D/'prompts.json'))['input_ids']
    chunks = Block(keys[lo:hi], prompts, batch=micro)
    # Start persistent readers only for a full cache build. The pilot reads few keys.
    loader = DataLoader(chunks, batch_size=None, pin_memory=True,
                        num_workers=0 if probe else 6,
                        **({} if probe else dict(prefetch_factor=2, multiprocessing_context='forkserver')))
    mean = torch.tensor([.485,.456,.406], device='cuda')
    std = torch.tensor([.229,.224,.225], device='cuda')
    t = time.monotonic()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i,(off,pixels,words) in enumerate(loader):
            pix = (pixels.cuda(non_blocking=True).float()/255.-mean)/std
            first,last = features(base,words.cuda(non_blocking=True),pix.permute(0,1,4,2,3).contiguous())
            assert first.shape[1:]==last.shape[1:]==(100,1024)
            z = torch.cat((first,last),1).bfloat16()
            if i%100==0 or i+1==len(chunks):
                if not torch.isfinite(z).all():raise FloatingPointError('prefix')
                print('prefill',rank,i+1,len(chunks),round(time.monotonic()-t,2))
            table[lo+off:lo+off+len(z)].copy_(z)
    dist.barrier()
    return table


def optim_groups(model):
    tr = model.tr
    soft = list(tr.soft_prompt_hub.parameters())
    heads = [*tr.action_encoder.parameters(),*tr.action_decoder.parameters(),*model.mask_proj.parameters()]
    outside = {id(p)for p in soft+heads}
    core = [p for p in model.parameters()if id(p) not in outside]
    return [dict(name='transformer_core',params=core),dict(name='soft_prompts',params=soft),
            dict(name='action_heads',params=heads)]


def rates(i):
    import math
    if i<2000:
        return 0.,1e-5,1e-4
    f = ((i+1-2000)/2000 if i<4000 else .1+.45*(1+math.cos(math.pi*(i+1-4000)/116000)))
    return 1e-4*f,1e-5*f,1e-4*f


def save(step, model, opt, loss, history):
    from xdata import write,read
    import torch
    at = RUN/f'step-{step:06d}.pt'
    out = RUN/f'optimizer-{step:06d}.pt'
    history[str(step)] = loss
    best = min((int(k) for k in history),key=lambda k:history[str(k)])
    compare = list(dict.fromkeys([step,best]+([108000] if step>=108000 else [])))
    for dest,state in ((at,dict(model=model.state_dict(),step=step,context=[100,100],window=160,version=VERS)),
                       (out,opt.state_dict())):
        temp = dest.with_suffix('.part')
        torch.save(state,temp)
        temp.replace(dest)
    write(RUN/'latest.json',dict(step=step,step_bytes=at.stat().st_size,optimizer_bytes=out.stat().st_size,
                                version=VERS,evaluation=compare,history=history))
    # Delete only replaceable files of this run, never selected snapshots.
    for k in map(int,history):
        if k not in compare:
            (RUN/f'step-{k:06d}.pt').unlink(missing_ok=True)
        if k!=step:
            (RUN/f'optimizer-{k:06d}.pt').unlink(missing_ok=True)
    print('saved',step,compare,loss)


def accumulate(ddp,context,state,noise,target,mask,valid,micro):
    """One rank, one full update. Sample-weight the per-window loss.

    loss_parts normalizes each arm / term by its own valid weighted sum,
    then averages windows. All ranks have 32 windows. DDP averages ranks.
    """
    import torch
    from xmodel import loss_parts
    n=len(target)
    assert n==32 and micro in MICROS and n%micro==0
    total=target.new_zeros(3,dtype=torch.float32)
    for start in range(0,n,micro):
        idx=slice(start,start+micro)
        sync=nullcontext() if start+micro==n else ddp.no_sync()
        with sync:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=target.is_cuda):
                pred=ddp(tuple(z[idx] for z in context),state[idx],noise[idx],target[idx],mask[idx])
            terms=loss_parts(pred,target[idx],mask[idx],valid[idx])*(micro/n)
            terms.sum().backward()
            total.add_(terms.detach())
    return total


def worker(mode, rank, fd, micro):
    # Release the two ranks if the owning launcher disappears, including OOM kills.
    import ctypes
    libc=ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid()==1:
        raise RuntimeError('X185 launcher unavailable')
    import datetime
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from xdata import D, BATCH, STEPS, WEIGHTS, Windows, read, write
    from xmodel import GAR, load
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    torch.manual_seed(185)
    dist.init_process_group('nccl',rank=rank,world_size=2,timeout=datetime.timedelta(minutes=60),
                            device_id=torch.device('cuda',rank))
    probe = mode=='probe'
    initial = 0 if probe else progress()
    keys = indices(mode,initial)
    slots = np.full(int(keys.max())+1,-1,np.int32)
    slots[keys] = np.arange(len(keys))
    proc,base = load(WEIGHTS)
    base.vlm.cuda().eval()
    table = cached(proc,base,keys,rank,fd,probe,micro)
    del base.vlm
    torch.cuda.empty_cache()
    raw = GAR(base,200).cuda().train()
    if initial:
        ck = torch.load(RUN/f'step-{initial:06d}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert ck['window']==160 and ck['step']==initial and ck['version']==VERS
        raw.load_state_dict(ck['model'])
        del ck
    ddp = DistributedDataParallel(raw,device_ids=[rank],gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(optim_groups(raw),lr=1e-4,weight_decay=.01,betas=(.9,.95),fused=True)
    history = {}
    if initial:
        opt.load_state_dict(torch.load(RUN/f'optimizer-{initial:06d}.pt',map_location='cpu',
                                       weights_only=True,mmap=True))
        history=read(RUN/'latest.json')['history']
    if not rank:
        print('trainable partition',sum(p.numel() for p in raw.parameters()),'rank batch',BATCH//2)
    data = Windows()
    old_mask = raw.mask_proj.weight.detach().clone()
    old_core = raw.tr.blocks[0].norm1.weight.detach().clone()
    step_logs, recent = [], []
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    for i in range(initial,PROBE if probe else STEPS):
        before = time.monotonic()
        # Replays are keyed by the original global step, including dropout.
        torch.cuda.manual_seed(18500000+i*2+rank)
        opt.zero_grad(set_to_none=True)
        lr = rates(([0,1999,2999,3999][i]) if probe else i)
        for g,value in zip(opt.param_groups,lr):
            g['lr']=value
        ids,state,action,mask,valid = data.batch(i,rank)
        selected=slots[ids]
        assert selected.min()>=0
        context=table.index_select(0,torch.from_numpy(selected)).cuda().split(100,1)
        p,a,m,v=(torch.from_numpy(x).cuda() for x in (state,action,mask,valid))
        loss = accumulate(ddp,context,p,torch.randn_like(a),a,m,v,micro)
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        dist.all_reduce(loss.detach())
        metrics=(loss.detach()/2).tolist()
        took=time.monotonic()-before
        recent.append(sum(metrics))
        if probe or (i+1)%25==0:
            data_row=dict(step=i+1,parts=metrics,loss=recent[-1],norm=norm.item(),lr=lr,
                          micro=micro,accumulation=32//micro,global_batch=BATCH,
                          elapsed=round(time.monotonic()-t,3),seconds=round(took,4),
                          peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
                          reserved_GiB=round(torch.cuda.max_memory_reserved()/2**30,3))
            if probe or not rank:
                print('x185',rank,data_row)
            if probe:
                step_logs.append(data_row)
            elif not rank:
                with (RUN/'train.jsonl').open('a') as log:
                    print(json.dumps(data_row),file=log)
        if not probe and (i+1)%500==0:
            if not rank:
                save(i+1,raw,opt,float(np.mean(recent[-100:])),history)
            recent.clear()
            # Rank 0 alone samples the request after saving. Both ranks must stop together.
            stop=torch.tensor(int(not rank and i+1<STEPS and (D/'request-yield').exists()),
                              device='cuda',dtype=torch.int32)
            dist.broadcast(stop,src=0)
            if stop.item():
                if not rank:
                    handoff(i+1,os.environ['X185_RUN'])
                break
    if probe:
        assert (old_mask!=raw.mask_proj.weight).any() and (old_core!=raw.tr.blocks[0].norm1.weight).any()
        write(D/f'probe-rank{rank}.json',dict(passed=True,batch=BATCH,rank=rank,steps=step_logs,
               micro=micro,accumulation=32//micro,
               sample=raw.mask_proj.weight.detach()[0,:8].tolist()))
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    entry()
