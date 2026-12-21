"""Optional half-batch distillation on the native B32 pipeline. Testable without changing any job."""
from bank140 import PI0Pytorch, physical_mean
import torch


def split(batch,rank,step,seed,device):
    if batch%2:
        raise ValueError("Need an even microbatch")
    rng=torch.Generator().manual_seed(int(seed)+2*int(step)+int(rank))
    return (torch.randperm(batch,generator=rng)<(batch//2)).to(device)


def terms(net,obs,expert,valid,z,teacher,eps,t,is_kd):
    # One forward, same microbatch shape and number of camera calls as ordinary SFT.
    if z.shape!=teacher.shape or expert.shape!=teacher.shape or teacher.shape[1:]!=(50,32):
        raise ValueError('Expected padded 50x32 targets')
    if valid.dtype!=torch.bool or valid.shape!=z.shape[:2] or is_kd.shape!=t.shape or is_kd.dtype!=torch.bool:
        raise ValueError('Check lengths and selector')
    select=is_kd[:,None,None]
    goal=torch.where(select,teacher.detach(),expert)
    noise=torch.where(select,z,eps)
    time=torch.where(is_kd,torch.ones_like(t),t)
    errors=PI0Pytorch.forward(net,obs,goal,noise=noise,time=time)
    per_row=errors[...,:14].float().masked_fill(~valid[...,None],0).sum((1,2))/(14*valid.sum(1).clamp_min(1))
    # Scale to estimate the sum of two population means, not half the previous objective.
    kd=2*torch.where(is_kd,per_row,0.).mean()
    fm=2*torch.where(is_kd,0.,per_row).mean()
    return kd+fm,kd.detach(),fm.detach()
