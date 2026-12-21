"""Isolated π0.5 soft waypoint prototype, not installed in published GAR runs."""
from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType
import torch

active = ContextVar("gar_ee138", default=None)


def encode(xyz, rotation, grip, visible):
    """Per time and hand. World positions in metres, rotation matrix columns, jaw in [0,1]."""
    shape = visible.shape[:-1]
    if visible.dtype != torch.bool or visible.shape[-2:] != (2,3):
        raise ValueError("expected [batch,time,hand,3] bits for position, rotation, aperture")
    if xyz.shape!=(*shape,3) or rotation.shape!=(*shape,3,3) or grip.shape!=(*shape,1):
        raise ValueError("inconsistent pose components")
    rot6 = rotation[..., :, :2].transpose(-1,-2).flatten(-2)
    channels=[x.masked_fill(~visible[...,i:i+1],0)
              for i,x in enumerate((xyz,rot6,grip))]
    return torch.cat([*channels,visible.to(xyz.dtype)],dim=-1).flatten(-2)


def install(model):
    if hasattr(model,'ee_condition') or not model.pi05:
        raise ValueError('expected π0.5 without this prototype')
    layer=model.action_in_proj
    model.ee_condition=torch.nn.Linear(26,layer.out_features,bias=False,
                                       device=layer.weight.device,dtype=layer.weight.dtype)
    torch.nn.init.zeros_(model.ee_condition.weight)
    original=model.embed_suffix

    def suffix(self,state,noisy_actions,timestep):
        tokens,pad,att,time=original(state,noisy_actions,timestep)
        ctx=active.get()
        if ctx is not None and ctx[0] is self:
            offset=self.ee_condition(ctx[1].to(self.ee_condition.weight.dtype))
            tokens=tokens+offset.to(tokens.dtype)
        return tokens,pad,att,time
    model.embed_suffix=MethodType(suffix,model)


@contextmanager
def hint(model, condition):
    if condition.shape[1:]!=(model.config.action_horizon,26):
        raise ValueError('expected [batch,horizon,26]')
    key=active.set((model,condition))
    try:
        yield
    finally:
        active.reset(key)


def objective(errors,valid):
    """Mean squared flow error over all 14 real channels per valid timestep."""
    if valid.dtype!=torch.bool or errors.shape[:2]!=valid.shape or errors.shape[2]<14:
        raise ValueError('expected PI0 per-cell error and a boolean time mask')
    totals=errors[...,:14].masked_fill(~valid[...,None],0).float().sum((1,2))
    return (totals/(14*valid.sum(1).clamp_min(1))).mean()
