"""GAR 185 training-only prototype. Inputs are action hidden states, never teacher features."""
import torch
from torch import nn
from torch.nn import functional as F

OFFSETS = (0, 40, 80, 120, 160)

class Readout(nn.Module):
    def __init__(self, channels, width=256, teacher=2048, grasp=320):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width * 2),
                                     nn.GELU(), nn.Linear(width * 2, width))
        self.gate = nn.Linear(channels, width)
        self.time = nn.Parameter(torch.randn(5, width) * .02)
        self.view = nn.Parameter(torch.randn(3, width) * .02)
        self.cell = nn.Parameter(torch.randn(16, width) * .02)
        self.norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                    nn.GELU(), nn.Linear(width * 2, width))
        self.visual = nn.Linear(width, teacher)
        self.hand = nn.Embedding(2, width)
        self.grasp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, grasp))

    def forward(self, layers, action_valid, events):
        """layers contain actions only. events = E x 3 [batch, closing step, hand]."""
        b, t = action_valid.shape
        assert action_valid.any(-1).all()
        z = self.norm(sum(self.project(a) * self.gate(a).sigmoid() for a in layers))
        q = (self.time[:,None,None] + self.view[None,:,None] + self.cell[None,None,:])
        q = q.flatten(0,2).unsqueeze(0).expand(b,-1,-1)
        h = q + self.read(q,z,z,key_padding_mask=~action_valid,need_weights=False)[0]
        scene = self.visual(h+self.refine(h)).view(b,5,3,16,-1)
        i,j,hand = events.unbind(1)
        assert ((i>=0)&(i<b)&(j>=0)&(j<t)).all() and action_valid[i,j].all()
        return scene, self.grasp(z[i,j] + self.hand(hand))

def distance(pred,target):
    return 1 - F.cosine_similarity(pred.float(),target.detach().float(),dim=-1)

def scene_stats(pred,target,valid):
    """Return sums and counts per time. Invalid camera cells, missing and ambiguous labels masked."""
    assert valid.shape==pred.shape[:-1] and target.shape==pred.shape
    y = distance(pred, target.masked_fill(~valid.unsqueeze(-1), 0.))
    dims=(0,2,3)
    return (y.masked_fill(~valid, 0.)).sum(dims), valid.sum(dims)

def scene_loss(sums,counts,gamma=.9):
    """Use global counts across an entire update. With DDP scale rank-local numerator by world size."""
    assert 0 < gamma <= 1
    w = gamma ** torch.arange(len(OFFSETS), device=sums.device) * (counts>0)
    return ((sums/counts.clamp_min(1))*w).sum()/w.sum().clamp_min(1.e-8)

def check():
    import time
    torch.manual_seed(185)
    torch.set_num_threads(2)
    mod = Readout(32,width=32,teacher=48)
    states = [torch.randn(4,160,32,requires_grad=True) for _ in range(18)]
    lengths = torch.tensor([17,40,81,160])
    am = torch.arange(160)[None,:]<lengths[:,None]
    events=torch.tensor([[2,40,1],[3,105,0]])
    start=time.perf_counter()
    v,g=mod(states,am,events)
    ok = (torch.tensor(OFFSETS)[None,:]<=lengths[:,None])
    ok[2,2:] = False
    mask=ok[:,:,None,None].expand(-1,-1,3,16)
    target=torch.randn_like(v,requires_grad=True)
    s,c=scene_stats(v,target.masked_fill(~mask[...,None],float('nan')),mask)
    assert c.tolist()==[192,144,48,48,48]
    full=scene_loss(s,c)
    split = sum(scene_loss(scene_stats(v[a],target[a],mask[a])[0],c) for a in (slice(0,2),slice(2,4)))
    torch.testing.assert_close(full,split)
    v.retain_grad()
    loss = .5*full + .05*distance(g,torch.randn_like(g)).mean()
    loss.backward()
    assert all(x.grad[am].abs().sum()>0 and not x.grad[~am].count_nonzero() for x in states)
    assert not v.grad[~mask].count_nonzero() and target.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mod.parameters())
    assert scene_loss(s*0,c*0)==0
    with torch.no_grad():
        no_event=mod(states,am,events[:0])[1]
        assert no_event.shape==(0,320)
    print(dict(shape=list(v.shape),grasp=list(g.shape),cells=c.tolist(),loss=loss.item(),
               split_error=abs((full-split).item()),seconds=time.perf_counter()-start,passed=True))

if __name__=='__main__':check()
