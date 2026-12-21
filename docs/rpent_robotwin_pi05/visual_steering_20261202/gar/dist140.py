"""Teacher endpoints and one-step action expert loss. Input and target tensors are normalized."""
import torch

def masked(x, target, valid):
    if x.shape != target.shape or x.shape[-1]!=32 or valid.shape!=x.shape[:2]:
        raise ValueError('Expected 32 internal channels, real action windows only')
    d=(x[..., :14].float()-target[..., :14].float()).square()
    return (d.masked_fill(~valid[...,None],0).sum((1,2))/(14*valid.sum(1).clamp_min(1))).mean()


def predict_once(model, state, pad, kv, z):
    """One OpenPI Euler step, all 32 outputs, only the first 14 are executed."""
    t=torch.ones(len(z),device=z.device,dtype=torch.float32)
    v,_=model.get_velocity(state,z,t,pad,kv)
    return z-v


def loss(model, state, pad, kv, z, teacher_endpoint, clean, valid, epsilon, t, fm_weight=1.):
    """Teacher imitation at t=1 plus the historical demonstration flow anchor."""
    estimate=predict_once(model,state,pad,kv,z)
    kd=masked(estimate, teacher_endpoint.detach(),valid)
    a=t[:,None,None]
    v,_=model.get_velocity(state,(1-a)*clean+a*epsilon,t,pad,kv)
    fm=masked(v,epsilon-clean,valid)
    return kd+fm_weight*fm, kd.detach(), fm.detach()
