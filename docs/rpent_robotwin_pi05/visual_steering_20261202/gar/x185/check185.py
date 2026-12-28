"""Small CPU equivalence checks with deployed X-VLA and real pool entries."""
import time
import torch
import numpy as np
import sys
from PIL import Image

from xdata import X,D,WEIGHTS,A,FK,KIN,Frames,Windows,read
from xmodel import encode,load,GAR,loss_parts,features,WINDOW


class SampleHead(torch.nn.Module):
    """Small deterministic policy to test the real 64-window loss on two CPU ranks."""
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(20,20)

    def forward(self, context, state, noise, target, mask):
        return self.proj(torch.where(mask,target,noise)+state[:,None]+context[0][:,None])


def rank_test(rank, path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from train185 import accumulate, MICROS
    import datetime
    torch.set_num_threads(2)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method='file://'+path,
                            timeout=datetime.timedelta(seconds=120))
    torch.manual_seed(185)
    model=SampleHead()
    ddp=DistributedDataParallel(model,gradient_as_bucket_view=True)
    w=Windows()
    records=[w.batch(0,r)for r in (0,1)]
    s,a,m,v=[torch.from_numpy(np.concatenate([rec[j] for rec in records]))for j in range(1,5)]
    # Mix single-step and full windows, overlapping halos, and all four groups.
    v[0,1:]=False
    v[1]=True
    m[1,29:31,:]=True
    m &= v[...,None]
    assert 1==v.sum(1).min() and 160==v.sum(1).max()
    c=torch.randn_like(s)
    noise=torch.randn_like(a)
    ref=loss_parts(model((c,),s,noise,a,m),a,m,v)
    ref.sum().backward()
    grad=lambda:torch.cat([p.grad.flatten()for p in model.parameters()])
    full=grad().detach().clone()
    sl=slice(rank*32,(rank+1)*32)
    for micro in MICROS:
        ddp.zero_grad(set_to_none=True)
        term=accumulate(ddp,(c[sl],),s[sl],noise[sl],a[sl],m[sl],v[sl],micro)
        dist.all_reduce(term)
        term/=2
        result=grad()
        torch.testing.assert_close(term,ref.detach(),rtol=2e-6,atol=1e-5)
        torch.testing.assert_close(result,full,rtol=5e-5,atol=2e-4)
        if rank==0:
            print('B64 DDP',micro,32//micro,'loss',term.tolist(),'grad_linf',
                  float((result-full).abs().max()),'grad_rel_l2',float((result-full).norm()/full.norm()),
                  'lengths',int(v.sum(1).min()),int(v.sum(1).max()),'labels',int(m.sum()))
    dist.destroy_process_group()


def accumulation_test():
    import tempfile
    from unittest.mock import patch
    import train185
    from train185 import DeviceCapacity
    import os
    fd=train185.shared_fd()
    os.ftruncate(fd,4096)
    os.close(fd)
    with tempfile.TemporaryDirectory(dir=D) as td:
        torch.multiprocessing.spawn(rank_test,args=(td+'/ddp',),nprocs=2)
    with patch('train185.attempt',side_effect=[DeviceCapacity(),DeviceCapacity(),None]) as test:
        train185.supervise('probe')
        assert [c.args for c in test.call_args_list]==[('probe',32),('probe',16),('probe',8)]
    with patch('train185.attempt',side_effect=DeviceCapacity()) as test:
        try:
            train185.supervise('probe')
        except RuntimeError as e:
            assert 'X185_CAPACITY_EXHAUSTED' in str(e) and test.call_count==3
        else:
            raise AssertionError('must stop after three failed probes')
    with patch('train185.attempt',side_effect=ValueError('bad data')) as test:
        try:
            train185.supervise('probe')
        except ValueError:
            assert test.call_count==1
        else:
            raise AssertionError('ordinary errors must propagate')
    print('DDP accumulation and retry checks pass')


def main():
    sys.path.insert(0, str(X.parent/'baseline183'))
    import arm183
    import xpolicy
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(185)
    fk = FK()
    q = np.random.default_rng(185).normal(size=(16, 14))
    q[:, [6, 13]] = .5
    arms = arm183.load(KIN)
    ref = np.stack([arm183.poses(arms, a, pad=0).ravel() for a in q])
    assert np.allclose(fk.ee(q), ref, atol=1e-10)
    target = np.stack([xpolicy.encode(a) for a in ref])
    arms6d = [i for i in range(20) if i not in (9, 19)]
    assert np.allclose(encode(ref)[:, arms6d], target[:, arms6d], atol=1e-6)
    print('FK and rotation pass')
    w = Windows()
    f = Frames()
    ids, state, actions, mask, valid = w.batch(0, 0)
    seen = set()
    for key in ids:
        images, pid = f[key]
        assert images.shape == (3,224,224,3) and images.dtype == np.uint8
        assert np.ptp(images)>10 and f.prompts[pid]
        seen.add(f.kind)
        if len(seen)==4:
            break
    for kind in {'replayed','parquet','official','drawer'}-seen:
        k = next(j for j,s in enumerate(f.sources) if s[0]==kind)
        images, pid = f[np.flatnonzero(f.lookup[:, 0]==k)[0]]
        assert np.ptp(images)>10
        seen.add(f.kind)
    assert not mask[~valid].any()
    print('images',seen,'mask',mask.sum(),time.monotonic()-start)
    accumulation_test()
    proc,base = load(WEIGHTS)
    front = proc([[Image.fromarray(im) for im in images]], [f.prompts[pid]])
    # Exercise the same spawn mode and memory mapping used for prefill on CPU.
    from train185 import Block, rates
    from torch.utils.data import DataLoader
    reader = Block(ids[:4], proc.encode_language(f.prompts)['input_ids'], batch=2)
    batched = DataLoader(reader, batch_size=None, num_workers=2, multiprocessing_context='forkserver')
    assert sum(len(pic) for _,pic,txt in batched if txt.shape[1]==50)==4
    assert rates(1999)[0] == 0 and rates(2000)[0]>0 and np.allclose(rates(3999),rates(4000),atol=1e-14)
    assert abs(rates(119999)[0]-1e-5)<1e-11
    # Verify rank-local receipt logic using an independent tiny CPU checkpoint.
    import tempfile
    import train185
    from pathlib import Path
    with tempfile.TemporaryDirectory(dir=D) as td:
        train185.RUN=Path(td)
        fixture=torch.nn.Linear(3,4)
        opt=torch.optim.AdamW(fixture.parameters())
        fixture(torch.ones(1,3)).sum().backward()
        opt.step()
        history={}
        for k,score in [(500,3.),(1000,2.),(1500,5.),(108000,1.5),(120000,3.1)]:
            train185.save(k,fixture,opt,score,history)
            assert train185.progress()==k
            if k==500:
                train185.handoff(k,'fixture')
                assert read(train185.RUN/'yielded.json')['step']==k
                assert not (train185.RUN/'done.json').exists()
            opt.load_state_dict(torch.load(train185.RUN/f'optimizer-{k:06d}.pt',weights_only=True,mmap=True))
            fixture.load_state_dict(torch.load(train185.RUN/f'step-{k:06d}.pt',weights_only=True,mmap=True)['model'])
        train185.publish_done()
        assert read(train185.RUN/'done.json')['evaluation']==[120000,108000]
    print('reader, scheduler, save/restore pass')
    with torch.no_grad():
        ctx = features(base, front['input_ids'], front['image_input'])
        print('prefix', [tuple(x.shape)for x in ctx], time.monotonic()-start)
        assert [tuple(x.shape) for x in ctx]==[(1,100,1024),(1,100,1024)]
        net = GAR(base, 200).eval()
        a,b,c,e = (torch.from_numpy(x[:1]) for x in (state,actions,mask,valid))
        noise = torch.randn_like(b)
        noise[..., [9,19]]=0.
        a[..., [9,19]]=0.
        ref = base.transformer(torch.tensor([6]),*ctx,noise,a,torch.ones(1))
        y = net(ctx,a,noise,b,torch.zeros_like(c))
        torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-5)
        assert torch.isfinite(y).all()
        ref_loss = sum(base.action_space.compute_loss(y,b).values())
        torch.testing.assert_close(loss_parts(y,b,torch.zeros_like(c),torch.ones_like(e)).sum(),ref_loss)
    supervised = y.detach().requires_grad_()
    loss = loss_parts(supervised,b,c,e)
    loss.sum().backward()
    assert torch.isfinite(supervised.grad).all() and not supervised.grad[~e].any()
    print('PASS',tuple(y.shape),loss.detach().tolist(),time.monotonic()-start)


if __name__=='__main__':
    main()
