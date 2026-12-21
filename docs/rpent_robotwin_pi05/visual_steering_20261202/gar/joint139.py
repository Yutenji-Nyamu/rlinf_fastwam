"""Opt-in 14-joint-space guidance probe. Independent of deployed GAR v1."""
from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType
import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

active=ContextVar('joint139',default=None)

def install_joint(net):
    if not hasattr(net,'gar_mask_proj') or hasattr(net,'joint_goal'):
        raise ValueError('Install on a copy of the unwrapped GAR action expert')
    prototype=net.gar_mask_proj.weight
    net.joint_goal=torch.nn.Linear(14,prototype.shape[0],bias=False,
                                   device=prototype.device,dtype=prototype.dtype)
    torch.nn.init.zeros_(net.joint_goal.weight)
    def suffix(self,state,noisy_actions,timestep):
        tokens,pad,att,time=PI0Pytorch.embed_suffix(self,state,noisy_actions,timestep)
        ctx=active.get()
        if ctx is not None and ctx[0] is self:
            _,value,bits=ctx
            offset=self.gar_mask_proj(bits.to(prototype.dtype))+self.joint_goal(value.to(prototype.dtype))
            tokens=tokens+offset.to(tokens.dtype)
        return tokens,pad,att,time
    net.embed_suffix=MethodType(suffix,net)

@contextmanager
def condition(net,goals,bits):
    """Normalized clean joint commands and mask stay fixed at every denoising step."""
    if goals.shape!=bits.shape or goals.shape[-1]!=14 or bits.dtype!=torch.bool:
        raise ValueError('Expected 14 normalized joint values and a boolean mask')
    token=active.set((net,goals.masked_fill(~bits,0),bits))
    try:
        yield
    finally:
        active.reset(token)

def objective(errors,valid):
    per_window=errors[...,:14].float().masked_fill(~valid[...,None],0.).sum((1,2))
    return (per_window/(14*valid.sum(1).clamp_min(1))).mean()
