"""Reuse verified rows of the retained X185 BF16 Florence prefix.

X186 always owns a fresh memfd. The legacy mapping is never written or
resized. The acceptance probe independently re-encodes its entire active set.
"""
import mmap
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from xdata import D, H, UPSTREAM, WEIGHTS, read, write, digest

ROW = 200 * 1024 * 2
SRC = H/'x185b128'


def _bind(fd, count, private=False):
    assert os.fstat(fd).st_size == count*ROW
    storage = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY if private else mmap.ACCESS_WRITE)
    return torch.frombuffer(storage, dtype=torch.bfloat16).view(count,200,1024)


def _attach(proc):
    path = Path(os.environ['X185_PREFIX'])
    assert path.parent == Path('/proc', str(int(os.environ['X185_KEEPER'])), 'fd')
    assert os.readlink(path) == '/memfd:x185-prefix (deleted)'
    with path.open('rb') as f:
        info = os.fstat(f.fileno())
        assert info.st_uid == os.getuid() and info.st_ino == int(os.environ['X185_INODE'])
        assert info.st_blocks*512 >= info.st_size
        archive = read(SRC/'prepared.json')
        assert archive['base'] == UPSTREAM and (SRC/'base').samefile(WEIGHTS)
        assert archive['batch'] == 128 and archive['active'] == 718172
        assert archive['draws'] == digest(SRC/'draws.npy')
        old_keys = np.unique(np.load(SRC/'draws.npy',mmap_mode='r'))
        assert len(old_keys) == archive['active']
        old = _bind(f.fileno(),len(old_keys),private=True)
    for key in ('sources','prompts'):
        before = read(SRC/(key+'.json'))
        after = read(D/(key+'.json'))
        assert after[:len(before)] == before
    # Exact token IDs including padding. A longer new prompt can affect an
    # encoder even if all previous raw strings are unchanged.
    assert torch.equal(proc.encode_language(before)['input_ids'],
                       proc.encode_language(after)['input_ids'][:len(before)])
    for key in ('lookup','proprio','actions'):
        before = np.load(SRC/(key+'.npy'),mmap_mode='r')
        after = np.load(D/(key+'.npy'),mmap_mode='r')
        assert before.dtype == after.dtype and np.array_equal(before,after[:len(before)])
    token = dict(inode=info.st_ino,old_draws=archive['draws'],draws=read(D/'prepared.json')['draws'],
                 base=UPSTREAM,version=186)
    return old,old_keys,token


def _plan(keys, old_keys):
    assert len(keys) and np.all(keys[1:]>keys[:-1])
    _,src,dst = np.intersect1d(old_keys,keys,assume_unique=True,return_indices=True)
    need = np.ones(len(keys),dtype=bool)
    need[dst] = False
    assert np.array_equal(keys[dst],old_keys[src])
    return src,dst,np.flatnonzero(need)


def _both(ok):
    v = torch.tensor(int(ok),device='cuda',dtype=torch.int32)
    dist.all_reduce(v,op=dist.ReduceOp.MIN)
    return bool(v.item())


def _build_new(proc,base,selected,rank,micro,cached):
    # Both loaders fill a single temporary memfd for the small missing set.
    # Do not open or truncate a descriptor received from the keeper.
    from train185 import shared_fd
    child = shared_fd() if not rank else -1
    try:
        if not rank:
            os.ftruncate(child, len(selected)*ROW)
        owner = torch.tensor([os.getpid(),child],dtype=torch.long,device='cuda')
        dist.broadcast(owner,src=0)
        if rank:
            pid,p = owner.tolist()
            child = os.open(f'/proc/{pid}/fd/{p}',os.O_RDWR)
        return cached(proc,base,selected,rank,child,False,micro)
    finally:
        if child>=0:
            os.close(child)


def _copy(dst,di,src,si):
    # Copy maximal contiguous runs, avoiding the memory cost of indexing the
    # entire prefix in one operation.
    end = np.flatnonzero((np.diff(di)!=1)|(np.diff(si)!=1))+1
    j = 0
    for k in (*end,len(di)):
        if k>j:
            a,b = di[j],si[j]
            dst[a:a+k-j].copy_(src[b:b+k-j])
        j = k


def reuse_prefix(proc,base,keys,rank,fd,probe,micro,cached):
    t = time.monotonic()
    # Only the same X186 draw table can take this branch. It is unrelated
    # to the X185 partial overlap experiment below.
    same = D/'hold186.json'
    snapshot = D/'hold186-source.json'
    if not probe and same.is_file() and snapshot.is_file():
        table = None
        try:
            tag = read(same)
            meta = read(snapshot)
            path = Path(tag['path'])
            assert path.parent == Path('/proc',str(int(tag['pid'])),'fd')
            assert os.readlink(path) == '/memfd:x185-prefix (deleted)'
            assert meta['base']==UPSTREAM and meta['draws']==digest(D/'draws.npy')
            assert np.array_equal(keys,np.unique(np.load(D/'draws.npy',mmap_mode='r')))
            assert all(digest(D/f)==s for f,s in meta['files'].items())
            with path.open('rb') as source:
                st=os.fstat(source.fileno())
                assert st.st_uid==os.getuid() and st.st_ino==tag['ino']
                assert st.st_blocks*512>=st.st_size==len(keys)*ROW
                table=_bind(source.fileno(),len(keys),private=True)
        except (OSError, KeyError, AssertionError, ValueError):
            table=None
        if _both(table is not None):
            # The cold loader draws one base seed when its iterator opens.
            torch.empty((),dtype=torch.int64).random_()
            dist.barrier()
            write(D/f'prefix-train-{rank}.json',dict(reused=len(keys),built=0,
                  seconds=round(time.monotonic()-t,3),origin='same-X186',inode=st.st_ino))
            print('X186 reused identical prefill',rank,len(keys),flush=True)
            return table
        del table
    receipt = D/f'prefix-probe-{rank}.json'
    try:
        old,old_keys,token = _attach(proc)
        src,dst,need = _plan(keys,old_keys)
        allow = len(src)>=2
        if not probe:
            record = read(receipt)
            allow = allow and record['passed'] and record['token']==token
    except (OSError,AssertionError,KeyError,ValueError) as e:
        print('X186 prefix unavailable',rank,repr(e),flush=True)
        allow = False
    if not _both(allow):
        if probe:
            write(receipt,dict(passed=False,reason='source unavailable'))
        print('X186 cold build',rank,flush=True)
        return cached(proc,base,keys,rank,fd,probe,micro)
    half = slice(len(src)*rank//2,len(src)*(rank+1)//2)
    if probe:
        table = cached(proc,base,keys,rank,fd,True,micro)
        n,wrong = len(src[half]),0
        for a in range(0,n,64):
            sub = slice(a,min(n,a+64))
            a1 = old[src[half][sub]].view(torch.int16)
            a2 = table[dst[half][sub]].view(torch.int16)
            wrong += int((a1!=a2).flatten(1).any(1).sum())
        record = dict(token=token,checked=n,mismatched=wrong,passed=_both(n>0 and wrong==0))
        write(receipt,record)
        print('X186 prefix exact comparison',rank,record,flush=True)
        return table
    table = _bind(fd,len(keys))
    print('X186 prefix common',len(src),'new',len(need),'rank',rank,flush=True)
    _copy(table,dst[half],old,src[half])
    del old
    if len(need):
        fresh = _build_new(proc,base,keys[need],rank,micro,cached)
        select = slice(len(need)*rank//2,len(need)*(rank+1)//2)
        _copy(table,need[select],fresh,np.arange(len(need))[select])
        del fresh
    dist.barrier()
    assert os.fstat(fd).st_blocks*512 >= len(keys)*ROW
    record = dict(token=token,keys=len(keys),reused=len(src),built=len(need),
                  seconds=round(time.monotonic()-t,3))
    write(D/f'prefix-train-{rank}.json',record)
    print('X186 prefix ready',rank,record,flush=True)
    return table
