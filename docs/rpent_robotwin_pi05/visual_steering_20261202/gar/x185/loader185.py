"""Optional B64 transfer path for retained.py, disabled unless explicitly selected.

Replace its rank's t.worker(...) with
    from loader185 import run
    run(t, a.mode, a.rank, a.fd, int(os.environ['X185_MICRO']))
Select X185_LOADER=prefetch only after an exact B64 speed185 check. bucket64
also selects that test's static 64 MiB DDP buckets. Unset or off = original.
"""
from concurrent.futures import ThreadPoolExecutor
import inspect
import os


class Lookahead:
    """One producer per rank. No outstanding next batch at save/yield boundaries."""
    def __init__(self, pool, rank):
        self.pool, self.rank = pool, rank
        self.pending = self.stream = None

    def read(self, i, data, slots, table):
        import torch
        # Same B64 path as speed185.Feed.batch. Windows samples by absolute
        # (rank, step) in its own NumPy RNG. The producer draws no Torch noise.
        ids, *rows = data.batch(i,self.rank)
        selected = slots[ids]
        assert len(ids)==32 and selected.min()>=0
        pinned = torch.empty((len(ids),*table.shape[1:]), dtype=table.dtype, pin_memory=True)
        torch.index_select(table,0,torch.from_numpy(selected),out=pinned)
        packet = [pinned,*(torch.from_numpy(x).pin_memory() for x in rows)]
        with torch.cuda.stream(self.stream):
            values = tuple(x.cuda(non_blocking=True) for x in packet)
            ready = self.stream.record_event()
        return i, values, ready

    def take(self, i, data, slots, table, stop):
        import torch
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        if self.pending is None:
            self.pending = self.pool.submit(self.read,i,data,slots,table)
        step, values, ready = self.pending.result()
        assert step==i
        self.pending = None
        if i+1<stop and (i+1)%500:
            self.pending = self.pool.submit(self.read,i+1,data,slots,table)
        current = torch.cuda.current_stream()
        current.wait_event(ready)
        for item in values:
            item.record_stream(current)
        return values


def adapted(t, cursor, bucket):
    """Compile the two small edits in a private namespace, retaining the live lease hooks."""
    source = inspect.getsource(t.worker)
    original = """        ids,state,action,mask,valid = data.batch(i,rank)
        selected=slots[ids]
        assert selected.min()>=0
        context=table.index_select(0,torch.from_numpy(selected)).cuda().split(100,1)
        p,a,m,v=(torch.from_numpy(x).cuda() for x in (state,action,mask,valid))"""
    replacement = """        gpu_context,p,a,m,v=_next185(i,data,slots,table,STEPS)
        context=gpu_context.split(100,1)"""
    if source.count(original)!=1:
        raise ValueError("X185 worker input block changed")
    source = source.replace(original,replacement)
    if bucket:
        ddp = "DistributedDataParallel(raw,device_ids=[rank],gradient_as_bucket_view=True)"
        if source.count(ddp)!=1:
            raise ValueError("X185 DDP arguments changed")
        source = source.replace(ddp,ddp[:-1]+",bucket_cap_mb=64,static_graph=True)")
    scope = dict(vars(t),_next185=cursor.take)
    exec(compile(source,"<x185-lookahead>","exec"),scope)
    return scope["worker"]


def run(t, mode, rank, fd, micro):
    selected = os.environ.get('X185_LOADER','off')
    if selected not in ('off','prefetch','bucket64'):
        raise ValueError('X185_LOADER must be off, prefetch or bucket64')
    if selected=='off' or mode!='train' or micro!=32:
        return t.worker(mode,rank,fd,micro)
    import torch
    from xdata import BATCH
    assert BATCH==64 and rank in (0,1)
    print("X185 loader",selected,"rank",rank,flush=True)
    with ThreadPoolExecutor(max_workers=1,initializer=torch.cuda.set_device,
                            initargs=(rank,)) as pool:
        worker = adapted(t,Lookahead(pool,rank),selected=='bucket64')
        return worker(mode,rank,fd,micro)
