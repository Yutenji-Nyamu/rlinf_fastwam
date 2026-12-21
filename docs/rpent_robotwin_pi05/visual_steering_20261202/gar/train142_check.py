"""CPU validation on the real loader, trajectory boundaries and FSDP input precision."""
import json
import torch
from torch.distributed.fsdp._runtime_utils import _cast_forward_inputs
from train142_data import loader,metadata,RAW,REC
from train142_worker import One142
from gar_worker117 import targets


def run(cfg):
    assert not torch.cuda.is_available()
    cfg.data.num_workers=0
    sample=metadata(cfg)
    assert len(sample.priority)==RAW+REC
    report=[]
    for rank in range(2):
        obs,act,n,keys=next(iter(loader(cfg,2,rank)[0]))
        a=torch.as_tensor(act,dtype=torch.float32)
        print(rank,a.dtype,a.shape,flush=True)
        assert a.dtype==torch.float32
        answer,mask,valid,hint=sample.prepare(a,keys,0,rank)
        assert torch.equal(mask,torch.from_numpy(targets(sample.priority,keys,cfg.actor.seed,rank,0)))
        assert torch.equal(valid.sum(1),torch.as_tensor(n))
        assert torch.equal(hint[mask],answer[...,:14][mask])
        _,kw=_cast_forward_inputs(torch.bfloat16,data=(obs,a.view(torch.int32),n,mask))
        assert torch.equal(kw['data'][1].view(torch.float32),a)
        assert list(map(int,keys))==[sample.index(i) for i in range(rank,32,2)]
        report.append(dict(rank=rank,raw=int((torch.as_tensor(keys)<RAW).sum()),known=int(mask.sum()),valid=int(valid.sum())))
    print('CHECK142',json.dumps(report),flush=True)
    return obs,a,n,mask


def backward(cfg,batch):
    from torch.utils._pytree import tree_map
    from rlinf.models.embodiment.openpi import get_model
    from rlinf.utils.pytree import register_pytree_dataclasses
    from train142_worker import bridge116,ckpt,forward
    from pathlib import Path
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(142)
    net=get_model(cfg.actor.model)
    net.load_state_dict(ckpt.load_weights(Path(cfg.actor.gar_parent)/ckpt.WEIGHTS),strict=True)
    bridge116.install(net)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params==693436448
    net.to('cpu').eval().requires_grad_(False)
    head=net.action_out_proj.weight
    marker=net.gar_mask_proj.weight
    head.requires_grad_(True)
    marker.requires_grad_(True)
    obs,a,n,m=batch
    register_pytree_dataclasses(obs)
    idx=torch.where(m.any((1,2)))[0][:2]
    assert len(idx)==2
    obs=tree_map(lambda x:torch.as_tensor(x)[idx] if x is not None else None,obs)
    _,kw=_cast_forward_inputs(torch.bfloat16,data=(obs,a[idx].view(torch.int32),torch.as_tensor(n)[idx],m[idx]))
    loss=forward(net,kw["data"])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in (head,marker))
    print('GRAD142',json.dumps(dict(loss=float(loss.detach()),head=float(head.grad.norm()),
              marker=float(marker.grad.norm()),params=params,known=int(m[idx].sum()))),flush=True)
