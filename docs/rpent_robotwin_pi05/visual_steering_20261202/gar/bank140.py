"""Offline target row format + pi0.5 SFT loss. One row belongs to one observation/noise pair."""
from pathlib import Path
import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

def store_row(path, key, teacher_sha, z, endpoint):
    if len(teacher_sha)!=64 or z.shape!=(50,32) or z.dtype!=torch.float32 or endpoint.shape!=z.shape:
        raise ValueError('Expected one paired 50x32 FP32 noise and endpoint row')
    row=dict(key=key,teacher_sha=teacher_sha,noise=z.detach().cpu().clone(),
             target=endpoint[..., :14].detach().float().cpu().clone())
    # Use an exclusive directory per run in a pilot. Never overwrite an existing answer.
    with Path(path).open('xb') as f: torch.save(row,f)

def read_row(path,key,teacher_sha):
    r=torch.load(path,map_location='cpu',weights_only=True)
    if r['key']!=key or r['teacher_sha']!=teacher_sha:
        raise ValueError('Different observation, noise replica, transform, or teacher')
    if r['target'].shape!=(50,14) or r['noise'].shape!=(50,32):
        raise ValueError('Incomplete endpoint pair')
    return r['noise'],torch.nn.functional.pad(r['target'],(0,18))

def physical_mean(error,valid):
    return (error[..., :14].float().masked_fill(~valid[...,None],0.).sum((1,2))/
            (14*valid.sum(1).clamp_min(1))).mean()

def student_sft(model,obs,clean,valid,noise,teacher,eps=None,t=None):
    """Two native SFT forwards on the same observation. Prefix caching is external. Teacher labels computed before training."""
    assert teacher.shape==noise.shape==clean.shape and clean.shape[-2:]==(50,32)
    assert valid.shape==clean.shape[:2] and valid.dtype==torch.bool
    # At exactly t=1, OpenPI sees only z, loss = ||v(z,1)-(z-teacher)||^2.
    ones=torch.ones(len(noise),device=noise.device)
    kd=physical_mean(PI0Pytorch.forward(model,obs,teacher.detach(),noise=noise,time=ones),valid)
    fm=physical_mean(PI0Pytorch.forward(model,obs,clean,noise=eps,time=t),valid)
    return kd+fm,kd.detach(),fm.detach()
