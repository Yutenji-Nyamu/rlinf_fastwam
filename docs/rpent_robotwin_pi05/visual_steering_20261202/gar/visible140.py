"""Opt-in one-step conditioning by predicting a correction to what the model sees."""
import torch
from dist140 import predict_once,masked


def install(net):
    p=net.action_in_proj.weight
    if hasattr(net,'gar_mask_proj'):
        raise ValueError('Start from an unguided expert')
    net.gar_mask_proj=torch.nn.Linear(14,p.shape[0],bias=False,device=p.device,dtype=p.dtype)
    torch.nn.init.zeros_(net.gar_mask_proj.weight)


def render(net,state,pad,kv,z,goals,bits):
    """Use normalized joint values, not degrees. Exactly one model call, no clamping."""
    if goals.shape!=bits.shape or goals.shape!=z.shape[:-1]+(14,) or bits.dtype!=torch.bool:
        raise ValueError("Expected (batch, horizon, 14) clean commands and Boolean mask")
    y=torch.cat([torch.where(bits,goals.to(z),z[...,:14]),z[...,14:]],-1)
    def add_mask(module,inputs,out):
        layer=net.gar_mask_proj
        return out+layer(bits.to(layer.weight.dtype)).to(out)
    with net.action_in_proj.register_forward_hook(add_mask):
        return predict_once(net,state,pad,kv,y)


def score(net,state,pad,kv,z,goals,bits,answer,valid):
    if (bits & ~valid[...,None]).any():
        raise ValueError('Guidance outside the current segment')
    answer_hat=render(net,state,pad,kv,z,goals,bits)
    return masked(answer_hat,answer,valid)
