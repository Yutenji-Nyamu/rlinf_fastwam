"""Isolated full-update tests: ordered dual outputs, norm gradients, and host prefetch."""
from contextlib import contextmanager, ExitStack
from functools import partial
import json
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode
from unittest.mock import patch

from size_slot2_memory_trial import down, retain, WIDE


class StagedOutputs:
    """Six 92.5 MiB outputs per rank. Reuse one pinned slot per checkpoint layer."""

    def __init__(self, ahead, hits, count=len(WIDE), timed=True):
        self.count, self.timed = count, timed
        self.ahead, self.hits = ahead, hits
        self.write, self.read = torch.cuda.Stream(), torch.cuda.Stream()
        self.pool = []
        self.stack = []
        self.timing = []

    def pack(self, x):
        i = len(self.stack)
        assert i < self.count
        if len(self.pool) <= i:
            self.pool.append([torch.empty_like(x, device='cpu', pin_memory=True), None])
        host, prev = self.pool[i]
        assert host.shape == x.shape and host.dtype == x.dtype
        self.write.wait_stream(torch.cuda.current_stream())
        if prev is not None:
            self.write.wait_event(prev)
        with torch.cuda.stream(self.write):
            begin = self.write.record_event(torch.cuda.Event(enable_timing=True)) if self.timed else None
            host.copy_(x.detach(), non_blocking=True)
            done = self.write.record_event(torch.cuda.Event(enable_timing=self.timed))
        x.record_stream(self.write)
        self.hits["bytes_out"] += host.nbytes
        self.stack.append([i,done,None,None])
        if self.timed:self.timing.append(("out",begin,done))

    def start(self, entry):
        i,done,current,_ = entry
        if current is not None:
            return
        host, _ = self.pool[i]
        self.read.wait_event(done)
        with torch.cuda.stream(self.read):
            begin = self.read.record_event(torch.cuda.Event(enable_timing=True)) if self.timed else None
            entry[2] = host.to(self.read.device, non_blocking=True)
            entry[3] = self.read.record_event(torch.cuda.Event(enable_timing=self.timed))
        self.pool[i][1] = entry[3]
        if self.timed:self.timing.append(("in",begin,entry[3]))
        self.hits["bytes_back"] += host.nbytes

    def contexts(self):
        owner = self
        my_entry = []
        class Pack(TorchDispatchMode):
            def __torch_dispatch__(self,op,types,args=(),kwargs=None):
                out = op(*args,**(kwargs or {}))
                if down(op,args):
                    owner.pack(out)
                    my_entry.append(owner.stack[-1])
                return out
        class Restore(TorchDispatchMode):
            def __enter__(self):
                assert len(my_entry) == 1 and my_entry[0] is owner.stack[-1]
                owner.start(my_entry[0])
                if owner.ahead and len(owner.stack)>1:
                    owner.start(owner.stack[-2])
                return super().__enter__()

            def __torch_dispatch__(self,op,types,args=(),kwargs=None):
                if not down(op,args):
                    return op(*args,**(kwargs or {}))
                entry = owner.stack.pop()
                assert entry is my_entry.pop()
                value,done = entry[2:]
                stream = torch.cuda.current_stream()
                start = stream.record_event(torch.cuda.Event(enable_timing=True)) if owner.timed else None
                stream.wait_event(done)
                end = stream.record_event(torch.cuda.Event(enable_timing=True)) if owner.timed else None
                value.record_stream(stream)
                if owner.timed:owner.timing.append(("wait",start,end))
                return value
        return Pack(),Restore()

    def finish(self):
        assert not self.stack and len(self.pool) == len(WIDE)
        torch.cuda.synchronize()
        self.hits["pinned_bytes"] = sum(buf.nbytes for buf, _ in self.pool)
        for kind in ("out","in","wait"):
            times = [a.elapsed_time(b) for name,a,b in self.timing if name == kind]
            n = 8 * len(WIDE)
            assert len(times) >= n
            self.hits[kind+"_ms_per_step"] = round(sum(times[-n:])/8,4)


@contextmanager
def experiment(worker, option, hits):
    from size_slot2_hotspots import NormTail, Probability
    from size_slot2_dual_output import norm_branch, probability
    import size_host_activation as cpu
    with ExitStack() as stack:
        staged = None
        names = option.split("/")
        for name in names:
            if name == "fork":
                stack.enter_context(patch.object(NormTail,"backward",staticmethod(norm_branch(NormTail.backward,hits))))
            elif name == "dual":
                stack.enter_context(patch.object(Probability,"forward",staticmethod(probability(hits))))
            elif name == "host6":
                from size_slot2_memory_trial import experiment as original_host
                stack.enter_context(original_host(worker,"host6",hits))
            elif name == "device6":
                stack.enter_context(patch("size_worker.retain_joint_layers",
                    partial(retain,host=False,chosen=WIDE,hits=hits)))
            elif name in ("pool","ahead"):
                staged = StagedOutputs(name=="ahead",hits)
                handler = partial(retain,host=True,chosen=WIDE,hits=hits)
                stack.enter_context(patch.object(cpu,"contexts",staged.contexts))
                stack.enter_context(patch("size_worker.retain_joint_layers",handler))
            else:
                raise ValueError(name)
        yield
        if staged is not None:
            staged.finish()
    keys = {"fork":"norm_fork", "dual":"two_views", "host6":"bytes_back", "device6":"replayed",
            "pool":"bytes_back", "ahead":"bytes_back"}
    hits["reached"] = int(all(hits[keys[n]] > 0 for n in names))


def compare(worker, root, run, report, wins):
    from size_slot2_dual_output import verify
    rank = worker._rank
    run("control")
    run("fork",memory="fork")
    try:
        result = list(verify())
    except Exception as exc:
        result = [str(exc)[:350]]
    checked = [None,None]
    dist.all_gather_object(checked,result)
    if rank == 0:
        (root/"probability-check.json").write_text(json.dumps(checked))
    options = ["fork"]
    if all(len(r)==2 for r in checked):
        options.append("dual")
        run("dual",memory="dual")
    for n in ("host6","pool","ahead","device6"):
        options.append(n)
        run(n,memory=n)
    run("control-repeat")
    # Repeat numerically viable compute changes and plausible activation wins.
    repeats = []
    if rank == 0:
        for n in options:
            r = report.get(n)
            if not (r and r["active"] and r["exact"]):
                continue
            if n == "dual" and any(any(c) for c in checked):
                continue
            if n in ("pool","ahead","host6","device6"):
                if not wins(n):
                    continue
            repeats.append(n)
    members = [repeats]
    dist.broadcast_object_list(members,src=0)
    for n in members[0]:
        run("repeat-"+n,memory=n)
    if all(n in members[0] for n in ("fork","dual")):
        run("both",memory="fork/dual")
        run("repeat-both",memory="fork/dual")
    run("control-end")
    if rank == 0:
        (root/"selected.json").write_text("[]")
        (root/"current.txt").write_text("profile")
    dist.barrier()
