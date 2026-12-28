"""GAR185: shared five-time readout, per-window decay, no teacher in the inference graph."""
from pathlib import Path
import math,sys
import torch
from torch import nn
from torch.nn import functional as F

OFFSETS=(0,40,80,120,160)
def gamma_weights(valid,gamma=.9):
    # Average visible cells first, then normalize only over labeled times in this window.
    active=valid.any((-1,-2))
    weight=active*torch.pow(gamma,torch.arange(5,device=valid.device))
    return weight/weight.sum(-1,keepdim=True).clamp_min(1e-8)

class Space(nn.Module):
    def __init__(self,channels,width=256,teacher=2048):
        super().__init__()
        self.proj=nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,2*width),
                                nn.GELU(),nn.Linear(2*width,width))
        self.gate=nn.Linear(channels,width)
        self.norm=nn.LayerNorm(width)
        self.grid=nn.Parameter(torch.randn(1,48,width)*.02)
        self.target=nn.Parameter(torch.randn(5,1,width)*.02)
        self.read=nn.MultiheadAttention(width,4,batch_first=True)
        self.refine=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),
                                  nn.Linear(2*width,width))
        self.out=nn.Linear(width,teacher)
    def forward(self,layers,real):
        # Retain only action rows of each layer. Layer index and action time are different axes.
        z=self.norm(sum(self.proj(x)*self.gate(x).sigmoid() for x in layers))
        if z.shape[1]!=160 or z.shape[:2]!=real.shape:raise ValueError('expected action-only rows')
        q=(self.grid+self.target).flatten(0,1).unsqueeze(0).expand(len(z),-1,-1)
        h=q+self.read(q,z,z,key_padding_mask=~real,need_weights=False)[0]
        return self.out(h+self.refine(h)).reshape(len(z),5,3,16,-1)

def spatial(pred,teacher,valid,delta=True):
    """One absolute anchor + 4 differences. Support aligned pair targets via preprocessing.
    teacher: [B,5,3,16,C], valid: [B,5,3,16]. Validity includes ambiguity and endpoint masks.
    """
    if teacher.shape!=pred.shape or valid.shape!=pred.shape[:-1] or pred.shape[1:4]!=(5,3,16):
        raise ValueError('time/view/patch mismatch')
    with torch.autocast(pred.device.type,enabled=False):
        target=teacher.detach().float()
        ok=valid.clone()
        if delta:
            # No autoregression. Both endpoints must exist. Do not difference already normalized gaps.
            ok[:,1:] &= valid[:,:-1]
            target=torch.cat([target[:,:1],target[:,1:]-target[:,:-1]],dim=1)
        target=target.masked_fill(~ok[...,None],0.)
        # Direction for nonzero labels, scale-aware regression for stationary patches too.
        rms=target.square().mean(-1)
        scale=(rms.sum((-1,-2))/ok.sum((-1,-2)).clamp_min(1)).clamp_min(1e-6).sqrt()
        scaled=target/scale[...,None,None,None]
        err=(pred.float()-scaled).square().mean(-1)
        angle=1.-F.cosine_similarity(pred.float(),target,dim=-1,eps=1e-6)
        per=torch.where(rms>1e-10,0.5*(angle+err),err).masked_fill(~ok,0.)
        means=per.sum((-1,-2))/ok.sum((-1,-2)).clamp_min(1)
        return (means*gamma_weights(ok)).sum(1)

def joint(action,absolute,relative,space,step):
    """Inputs are per-window means, including zero for missing labels. Step is the optimizer step."""
    if step<0: raise ValueError('negative update')
    return (action+.15*min(1.,step/2000)*(absolute+.1*relative)
            +.30*min(1.,step/1000)*space).mean()

def check():
    torch.manual_seed(185);torch.set_num_threads(2)
    net=Space(32,32,48)
    x=[torch.randn(4,160,32,requires_grad=True) for _ in range(18)]
    valid=torch.arange(160)[None,:]<torch.tensor([20,55,100,160])[:,None]
    cells=torch.zeros(4,5,3,16,dtype=torch.bool)
    for i,n in enumerate((1,2,3,5)):cells[i,:n]=True
    cells[2,1]=False
    p=net(x,valid);p.retain_grad()
    labels=torch.randn_like(p).masked_fill(~cells[...,None],float('nan')).requires_grad_()
    assert torch.isfinite(spatial(p,labels,cells,False)).all()
    v=spatial(p,labels,cells,True)
    torch.testing.assert_close(v.mean(),sum(spatial(p[i:i+2],labels[i:i+2],cells[i:i+2]).mean()/2 for i in (0,2)))
    ones=torch.ones_like(v)
    loss=joint(ones,ones,ones,v,2000)
    loss.backward()
    assert labels.grad is None and torch.isfinite(loss)
    assert not p.grad[~cells].count_nonzero() and not p.grad[2,2].count_nonzero()
    assert all(l.grad.isfinite().all() and not l.grad[~valid].count_nonzero() for l in x)
    assert not spatial(p,labels,torch.zeros_like(cells)).count_nonzero()
    assert all(a.grad.isfinite().all() and a.grad.abs().sum()>0 for a in net.parameters())
    print(dict(shape=list(p.shape),weights=gamma_weights(cells)[-1].tolist(),loss=loss.item(),passed=True))

if __name__=='__main__':check()
