"""Cache the two large frozen VLM MLP projections for one checkpoint region in host RAM."""
from collections import deque
import torch
from torch.utils._python_dispatch import TorchDispatchMode

STATS={"bytes_out":0,"bytes_back":0}
_streams={}

def projection(op,args):
    return op==torch.ops.aten.mm.default and tuple(args[1].shape)==(2048,16384)

def contexts():
    host=deque()
    ready=deque()
    device=torch.cuda.current_device()
    if device not in _streams:
        _streams[device]=torch.cuda.Stream(device=device),torch.cuda.Stream(device=device)
    down,up=_streams[device]
    class Pack(TorchDispatchMode):
        def __torch_dispatch__(self,op,types,args=(),kwargs=None):
            out=op(*args,**(kwargs or {}))
            if projection(op,args):
                buffer=torch.empty_like(out,device='cpu',pin_memory=True)
                down.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(down):
                    buffer.copy_(out.detach(),non_blocking=True)
                    event=down.record_event()
                out.record_stream(down)
                host.append((buffer,event))
                STATS['bytes_out']+=buffer.numel()*buffer.element_size()
            return out
    class Restore(TorchDispatchMode):
        def __enter__(self):
            # Begin copies before attention in this layer's recomputation.
            with torch.cuda.stream(up):
                while host:
                    buffer,finished=host.popleft()
                    up.wait_event(finished)
                    value=buffer.to(device,non_blocking=True)
                    ready.append((value,up.record_event()))
                    STATS['bytes_back']+=buffer.numel()*buffer.element_size()
            return super().__enter__()
        def __torch_dispatch__(self,op,types,args=(),kwargs=None):
            if projection(op,args):
                value,finished=ready.popleft()
                stream=torch.cuda.current_stream()
                stream.wait_event(finished)
                value.record_stream(stream)
                return value
            return op(*args,**(kwargs or {}))
    return Pack(),Restore()
