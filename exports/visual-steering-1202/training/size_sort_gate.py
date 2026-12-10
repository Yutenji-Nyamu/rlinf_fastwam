"""Fuse the two BF16 gate gradients, preserving native rounding of the intermediate gradient."""
from contextlib import ExitStack,contextmanager
from types import MethodType
from unittest.mock import patch
import torch
import triton
import triton.language as tl

tables={}
calls=0

@triton.jit
def _gate_bwd(g, x, u, a, table, dx, du, count:tl.constexpr, full:tl.constexpr, block:tl.constexpr):
    ids=tl.program_id(0)*block+tl.arange(0,block)
    mask=ids<count
    grad=tl.load(g+ids,mask,0).to(tl.float32)
    up=tl.load(u+ids,mask,0).to(tl.float32)
    activation=tl.load(a+ids,mask,0).to(tl.float32)
    middle=(grad*up).to(tl.bfloat16)
    if full:
        bits=tl.load(x+ids,mask,0).to(tl.uint16,bitcast=True).to(tl.int32)
        middle=middle.to(tl.float32)*tl.load(table+bits)
    tl.store(dx+ids,middle,mask)
    tl.store(du+ids,grad*activation,mask)

def table(device):
    if device not in tables:
        x=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        tables[device]=torch.ops.aten.gelu_backward.default(torch.ones_like(x),x,approximate='tanh')
    return tables[device]

class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,up,activation,full):
        ctx.save_for_backward(x,up,activation)
        ctx.full=full
        return activation*up
    @staticmethod
    def backward(ctx,grad):
        global calls
        x,up,a=ctx.saved_tensors
        if x.dtype!=torch.bfloat16 or not all(v.is_contiguous() for v in (x,up,a,grad)):
            raise RuntimeError('Unverified gate layout')
        dx=torch.empty_like(x);du=torch.empty_like(up)
        factors=table(x.device) if ctx.full else x
        _gate_bwd[(triton.cdiv(x.numel(),256),)](grad,x,up,a,factors,dx,du,x.numel(),ctx.full,256)
        if not ctx.full:dx=torch.ops.aten.gelu_backward.default(dx,x,approximate='tanh')
        calls+=1
        return dx,du,None,None

@contextmanager
def use_gate(worker,mode):
    if mode=='native':
        yield
        return
    def forward(m,x):
        gate=m.gate_proj(x)
        activation=m.act_fn(gate).detach()
        return m.down_proj(Gate.apply(gate,m.up_proj(x),activation,mode=='full'))
    with ExitStack() as stack:
        changed=0
        for name,m in worker.model.named_modules():
            if '.paligemma.' in name and {'gate_proj','up_proj','down_proj'}.issubset(m._modules):
                if m.config.hidden_act!='gelu_pytorch_tanh':raise ValueError(f'Unknown activation: {m.config.hidden_act}')
                stack.enter_context(patch.object(m,'forward',MethodType(forward,m)));changed+=1
        if changed!=18:raise ValueError(f'Expected 18 VLM MLPs, got {changed}')
        yield
