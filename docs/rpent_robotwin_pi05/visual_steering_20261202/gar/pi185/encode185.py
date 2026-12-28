"""Encode an assigned, half-open range of physical keys on ONE already assigned GPU.
CUDA_VISIBLE_DEVICES=5 python -B encode185.py --start 0 --stop 16 --out /path/to/test
Each keys-START-STOP.safetensors stores feature BF16 or FP16 [N,3,16,2048] (head,left,right,
4x4 row-major), key int64 [N], episode/frame/task/calibration int32 [N]. Frame is
the original pre-action RGB index. Future offsets and deltas belong in the reader.
Only atomic final files count. Reruns can change range boundaries and shard size.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from source185 import batches

CAL = ('unavailable', 'disabled', 'cameras', 'execution', 'measured_tcp')
SHAPE = (3,16,2048)


def identity(args, home, teacher_digest):
    files = [home/'pi185/physical.npy', home/'x185/lookup.npy', home/'x185/sources.json',
             home/'joint/dense158/manifest159.json']
    base = len(np.load(files[0], mmap_mode='r'))
    lo, hi = 0, base
    if args.pool != 'base':
        files.append(home/'recovery185/pi185-candidate.json')
        hi += json.loads(files[-1].read_bytes())['starts']
        if args.pool == 'recovery': lo = base
    if not lo <= args.start < args.stop <= hi:
        raise ValueError(f'expected physical key range inside [{lo}, {hi})')
    if args.measured:
        files.append(Path(__file__).with_name('calibrate_drawer.json'))
        files.extend(sorted(args.measured.glob('episode-*.npz')))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return dict(version='185.1', source=h.hexdigest(), teacher=teacher_digest,
                compute=args.compute, calibration=args.calibration, codes=json.dumps(CAL),
                views='head,left,right', grid='4x4 row-major')


def holes(start, stop, written):
    for a,b in sorted(written):
        if a>=stop: break
        if b<=start: continue
        if start<a: yield start,a
        start=max(start,b)
    if start<stop: yield start,stop


def existing(out, meta):
    from safetensors import safe_open
    spans=[]
    for file in sorted(out.glob('keys-*-*.safetensors')):
        _,a,b=file.stem.split('-')
        a,b=int(a),int(b)
        if a>=b or (spans and spans[-1][1]>a): raise ValueError(file)
        with safe_open(str(file),framework='pt',device='cpu') as z:
            if z.metadata()!=meta: raise ValueError(f'incompatible labels in {out}: {file.name}')
            for k in ('key','episode','frame','task','calibration','feature'):
                shape=[b-a]+(list(SHAPE) if k=='feature' else [])
                if z.get_slice(k).get_shape()!=shape: raise ValueError((file,k))
            if not np.array_equal(z.get_tensor('key').numpy(), np.arange(a,b)): raise ValueError(file)
        spans.append((a,b))
    return spans


def infer(model, data, lower):
    import torch
    from torch.nn.functional import avg_pool2d
    rgb=torch.from_numpy(data['rgb']).permute(0,1,4,2,3).contiguous()
    x=rgb.cuda().float().div_(255.)
    b=len(x)
    e,k=data['E'],data['K']
    if (e is None)!=(k is None): raise ValueError('partial calibration')
    if e is not None: e,k=torch.from_numpy(e).cuda(),torch.from_numpy(k).cuda()
    empty=x.new_zeros((b,3,224,224))
    # teacher_batch.forward for calibrated triplets, teacher.encode for the old drawer path.
    dtype=torch.float16 if lower=='fp16' else torch.bfloat16
    with torch.autocast('cuda',dtype=dtype,enabled=bool(lower)):
        layers,first=model.inference(x,e,k,empty,empty,[],[] if e is None else [0,1,2])
    z=layers[-1][:,:,first:,:].float().reshape(b*3,16,16,2048)
    y=avg_pool2d(z.permute(0,3,1,2),4).flatten(2).transpose(1,2)
    return y.reshape(b,*SHAPE).contiguous().to(dtype).cpu()


def write_shard(args,a,b,model,meta,rows=None):
    import torch
    from safetensors.torch import save_file
    result={k:torch.empty(b-a,dtype=torch.int32) for k in ('episode','frame','task','calibration')}
    dtype=torch.float16 if args.compute=='fp16' else torch.bfloat16
    result['feature']=torch.empty((b-a,*SHAPE),dtype=dtype)
    result['key']=torch.arange(a,b)
    cursor=a
    if rows is None:rows=batches(args.pool,args.calibration,args.batch,start=a,stop=b,measured=args.measured)
    for row in rows:
        end=cursor+len(row['keys'])
        if end>b or not np.array_equal(row['keys'],np.arange(cursor,end)): raise ValueError(cursor)
        idx=slice(cursor-a,end-a)
        result['episode'][idx]=int(row['episode'])
        result['frame'][idx]=torch.as_tensor(row['frames'])
        result['task'][idx]=int(row['task'])
        result['calibration'][idx]=CAL.index(row['calibration'])
        feats=infer(model,row,'fp16' if args.compute=='fp16' else args.compute=='bf16')
        if not torch.isfinite(feats).all(): raise ValueError(f'nonfinite features at key {cursor}')
        result['feature'][idx]=feats
        cursor=end
    if cursor!=b: raise ValueError(f'missing keys [{cursor},{b})')
    dest=args.out/f'keys-{a:09d}-{b:09d}.safetensors'
    tmp=dest.with_suffix('.part')
    save_file(result,str(tmp),metadata=meta)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    os.replace(tmp,dest)
    return dict(file=dest.name,n=b-a,bytes=dest.stat().st_size,
                calibration=dict(zip(CAL,torch.bincount(result['calibration'],minlength=len(CAL)).tolist())))


def main(args):
    import fcntl
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('5','6'):
        raise RuntimeError('assign exactly one physical GPU, 5 or 6')
    if args.batch<1 or args.shard<1: raise ValueError('batch and shard must be positive')
    import torch
    from teacher import H,DIGEST,teacher
    if torch.cuda.device_count()!=1: raise RuntimeError('expected one visible device')
    torch.set_num_threads(3)
    meta=identity(args,H,DIGEST)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.ranges').open('a+b') as f, torch.inference_mode():
        # Byte 0 serializes configuration, keys start at byte 1. Workers with disjoint
        # ranges never wait on each other during feature extraction.
        fcntl.lockf(f,fcntl.LOCK_EX,1,0)
        try:
            f.seek(0)
            recorded=f.read()
            if recorded and json.loads(recorded)!=meta: raise ValueError('different source or encoder, use a new directory')
            if not recorded: f.write(json.dumps(meta).encode()); f.flush()
        finally: fcntl.lockf(f,fcntl.LOCK_UN,1,0)
        fcntl.lockf(f,fcntl.LOCK_EX,args.stop-args.start,1+args.start)
        missing=list(holes(args.start,args.stop,existing(args.out,meta)))
        print(dict(start=args.start,stop=args.stop,remaining=sum(b-a for a,b in missing)),flush=True)
        if not missing: return
        model=teacher().cuda()
        from concurrent.futures import ThreadPoolExecutor
        import shutil
        with ThreadPoolExecutor(max_workers=1) as loader:
            for lo,hi in missing:
                it=iter(batches(args.pool,args.calibration,args.batch,start=lo,stop=hi,measured=args.measured))
                future=loader.submit(next,it,None)
                row=None
                def block(stop):
                    nonlocal row,future
                    while True:
                        if row is None:
                            row=future.result()
                            if row is None:return
                            future=loader.submit(next,it,None)
                        n=int(stop-row['keys'][0])
                        if n<=0:return
                        if n<len(row['keys']):
                            def part(r,s):
                                return {k:(v[s] if isinstance(v,np.ndarray) else v) for k,v in r.items()}
                            left,row=part(row,slice(None,n)),part(row,slice(n,None))
                            yield left
                            return
                        current,row=row,None
                        yield current
                        if int(current['keys'][-1])+1==stop:return
                for a in range(lo,hi,args.shard):
                    if shutil.disk_usage(args.out).free<32*2**30:raise RuntimeError('cold label reserve reached')
                    start=time.monotonic()
                    end=min(a+args.shard,hi)
                    info=write_shard(args,a,end,model,meta,block(end))
                    print(json.dumps(dict(info,seconds=time.monotonic()-start)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--stop',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pool',choices=['base','recovery','all'],default='base')
    p.add_argument('--calibration',choices=['available','none'],default='available')
    p.add_argument('--measured',type=Path)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--shard',type=int,default=1024)
    p.add_argument('--compute',choices=['bf16','fp32','fp16'],default='fp32')
    main(p.parse_args())
