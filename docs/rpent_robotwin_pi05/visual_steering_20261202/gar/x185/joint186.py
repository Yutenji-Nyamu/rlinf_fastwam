"""X-GAR 186 training only. Keep the released policy forward and the native X losses.

The xmodel.Engine checkpoint key 'model' contains only the policy. 'space186'
is loaded only by training. Use the same pi185 physical frames and shared pages.
"""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pi185 import fk185, supervision
from xmodel import GAR, WINDOW, loss_parts


def _keep_labels(home, root):
    """Hold the same physical pages as the pi185 reader until the rank exits."""
    import ctypes as ct
    import mmap
    from pi185.resident185 import pin

    files = sorted(root.glob('keys-*-*.safetensors'))
    receipt = json.loads((home/'pi185/labels185.json').read_bytes())
    total = sum(f.stat().st_size for f in files)
    if not files or len(files) != receipt['files'] or total != receipt['bytes'] or receipt['keys'] != 617684:
        raise ValueError('X186 label receipt mismatch')
    # Use a fresh read-only MAP_SHARED mapping for mlock. Locking a writable
    # private tensor view could create a private 113 GiB copy of the labels.
    held = []
    external = os.environ.get('X186_EXTERNAL_PIN') == '1'
    if external:
        try:
            info = json.loads((home/'pi185/ordered185.json').read_bytes())
            pid = Path('/proc')/str(info['pid'])
            external = (info['state']=='resident' and pid.is_dir() and
                        b'ordered185.py' in (pid/'cmdline').read_bytes())
        except FileNotFoundError:
            external = False
        if external:
            # Check all mapped pages in this path, including the final partial page.
            libc = ct.CDLL(None, use_errno=True)
            libc.mincore.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
            for path in files:
                with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as mm:
                    addr = ct.addressof(ct.c_char.from_buffer(mm))
                    v = np.empty((len(mm)+mmap.PAGESIZE-1)//mmap.PAGESIZE,np.uint8)
                    if libc.mincore(addr,len(mm),v.ctypes.data) or not (v & 1).all():
                        external = False
                        break
    if not external:
        for path in files:
            held.append(pin(path))
    print('X186 teacher resident GiB', round(total/2**30,3),
          'owner', 'ordered185' if external else 'rank0', flush=True)
    return held


def reader(rank):
    """Call once per training rank before the loader starts its background thread."""
    from pi185.labels185 import Reader
    import torch.distributed as dist
    home = Path(os.environ.get('GAR185_HOME', HERE.parents[1]/'handoff182'))
    root = Path(os.environ.get('GAR185_LABELS', Path.home()/'gar183/omni185-fp16'))
    if root.resolve().stat().st_dev != Path.home().stat().st_dev:
        raise ValueError('expected teacher shards on the home SSD')
    if not dist.is_initialized() and rank != 0:
        raise ValueError('standalone reader requires rank 0')
    held = _keep_labels(home, root) if rank == 0 else ()
    if dist.is_initialized():
        dist.barrier()
    source = Reader(home, root, partial=False, warm=False)
    if source.dtype != torch.float16:
        raise ValueError('expected FP16 teacher shards')
    source.held186 = held
    return source


def labels_cpu(source, ids):
    """Return CPU arrays in the existing Lookahead pin/stream order, keyed by original draw IDs."""
    labels = source(ids)
    return tuple(labels[k].numpy() for k in ('start','spans','features','visible'))


def tcp(x):
    """X 20D -> physical TCP. Exact quaternion-slot conversion, without sign branches."""
    pair = x.unflatten(-1,(2,10))
    u, v = pair[...,3:9:2], pair[...,4:9:2]
    a = F.normalize(u, dim=-1, eps=1e-6)
    b = F.normalize(v - (a*v).sum(-1,keepdim=True)*a, dim=-1, eps=1e-6)
    c = torch.linalg.cross(a,b)
    # R=[a,b,c] uses xyzw. Its four slots are physically wxyz in RT2.
    # The cyclic permutation of quaternion coefficients is this signed transpose.
    ax,ay,az = a.unbind(-1)
    bx,by,bz = b.unbind(-1)
    cx,cy,cz = c.unbind(-1)
    rot = torch.stack((-cz,cy,cx,bz,-by,-bx,-az,ay,ax),-1).unflatten(-1,(3,3))
    return pair[...,:3]+.12*rot[...,0], rot


def relative(pred, target, valid, start, spans):
    """Pi185 metric, per window, active only during handover and scanning events."""
    with torch.autocast(pred.device.type,enabled=False):
        active = fk185.cooperation_mask(start,spans,valid)
        def transform(x):
            # Identity in the physical wxyz convention for irrelevant/padded slots.
            neutral = x.new_tensor([0,0,0,1,0,0,-1,0,0,0]*2)
            clean = torch.where(active[...,None],x,neutral)
            return fk185.core.pair(*tcp(clean))
        p,r = transform(pred.float())
        q,s = transform(target.detach().float())
        error = fk185.core.pose_error(p,r,q,s,.1)
        return fk185.per_window(error,active)


class Joint(GAR):
    """A single DDP root. The only new trainable weights live below space186."""
    def __init__(self, base, context_len):
        super().__init__(base, context_len)
        if len(self.tr.blocks)!=24:
            raise ValueError('expected 24 X-VLA action blocks')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(186)
            self.space186 = supervision.Space(self.tr.hidden_size)

    def forward(self, context, state, noise, guide, mask, valid):
        layers = []
        def tap(module, args, out):
            # Each transformer block begins with 160 action positions.
            layers.append(out[:,:WINDOW])
        with ExitStack() as hooks:
            for block in self.tr.blocks:
                hooks.callback(block.register_forward_hook(tap).remove)
            action = super().forward(context,state,noise,guide,mask)
        if len(layers)!=24 or (torch.is_grad_enabled() and not all(h.requires_grad for h in layers)):
            raise RuntimeError('missing differentiable action layers')
        return action, self.space186(layers,valid)


def save_parts(model):
    state = model.state_dict()
    aux = {k.removeprefix('space186.'):state.pop(k) for k in list(state) if k.startswith('space186.')}
    if not aux:
        raise ValueError('X186 auxiliary head missing')
    return dict(model=state, space186=aux)


def restore(model, ck):
    model.load_state_dict({**ck['model'], **{'space186.'+k:v for k,v in ck['space186'].items()}}, strict=True)


def weights(index):
    """Zero-based optimizer step, irrespective of microbatch size."""
    k = max(0, index+1-500)
    return .75*min(1.,k/500), .30*min(1.,k/250)


def accumulate(ddp, context, state, noise, target, mask, valid, micro, labels, index):
    """Loss parts: X position, rotation, grip, weighted relative TCP, weighted spatial."""
    n = len(target)
    start, spans, features, visible = labels
    if not 0<micro<=n or n%micro or len(features)!=n:
        raise ValueError('unequal X186 microbatches')
    wrel, wspat = weights(index)
    total = target.new_zeros(5,dtype=torch.float32)
    for i in range(0,n,micro):
        ids = slice(i,i+micro)
        sync = nullcontext() if i+micro==n else ddp.no_sync()
        with sync:
            with torch.autocast(target.device.type,dtype=torch.bfloat16,enabled=target.is_cuda):
                pred, grids = ddp(tuple(z[ids] for z in context),state[ids],noise[ids],target[ids],mask[ids],valid[ids])
            original = loss_parts(pred,target[ids],mask[ids],valid[ids])
            rel = relative(pred,target[ids],valid[ids],start[ids],spans[ids]).mean()
            spat = supervision.spatial(grids,features[ids],visible[ids],delta=True).mean()
            parts = torch.cat((original,torch.stack((wrel*rel,wspat*spat))))*(micro/n)
            parts.sum().backward()
            total.add_(parts.detach())
    return total


def check():
    """CPU smoke test of X endpose convention, collaboration masks and 24-layer readout."""
    from scipy.spatial.transform import Rotation
    from xmodel import encode
    torch.set_num_threads(2)
    torch.manual_seed(186)
    rng = np.random.default_rng(186)
    ee = rng.normal(size=(4,WINDOW,16))
    z = ee.reshape(-1,8)
    ref_r = Rotation.from_quat(z[:,[4,5,6,3]]).as_matrix()
    ref_p = z[:,:3]+.12*ref_r[:,:,0]
    target = torch.from_numpy(encode(ee)).requires_grad_()
    p,r = tcp(target.detach())
    dr = float(np.abs(r.reshape(-1,3,3).numpy()-ref_r).max())
    dp = float(np.abs(p.reshape(-1,3).numpy()-ref_p).max())
    assert max(dr,dp)<1e-6
    valid = torch.arange(WINDOW)[None,:]<torch.tensor([12,85,160,160])[:,None]
    start = torch.tensor([0,20,50,120])
    spans = torch.tensor([[0,0],[31,150],[75,110],[1,120]])
    coop = fk185.cooperation_mask(start,spans,valid)
    assert coop.sum(1).tolist()==[0,75,36,0]
    pred = (target.detach()+.01*torch.randn_like(target)).masked_fill(
        ~valid[...,None],float('nan')).requires_grad_()
    rel = relative(pred,target,valid,start,spans)
    rel.mean().backward()
    assert rel.isfinite().all() and not rel[[0,3]].any() and (rel[1:3]>0).all()
    assert target.grad is None and not pred.grad[~coop].any() and pred.grad.isfinite().all()
    assert not pred.grad[...,[9,19]].any() and pred.grad[coop].abs().sum()>0
    assert weights(499)==(0.,0.) and weights(749)==(.375,.3) and weights(999)==(.75,.3)
    layers = [torch.randn(4,160,16,requires_grad=True) for _ in range(24)]
    head = supervision.Space(16,32,48)
    grids = head(layers,valid)
    cells = (torch.arange(5)[None,:]*40<valid.sum(1)[:,None])[:,:,None,None].expand(4,5,3,16)
    spat = supervision.spatial(grids,torch.randn_like(grids),cells)
    spat.mean().backward()
    assert all(a.grad.isfinite().all() and a.grad.abs().sum()>0 and not a.grad[~valid].any()
               for a in layers)
    print(json.dumps(dict(poses=len(z),max_m=dp,max_R=dr,coop=coop.sum(1).tolist(),
                          layers=len(layers),spatial=float(spat.mean().detach()),passed=True)))


if __name__=='__main__':
    check()
