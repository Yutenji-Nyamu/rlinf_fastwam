"""One-step GAR. Same-trajectory hints, t=1 and all valid controls scored."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import json
import time
import numpy as np
import torch
from torch.utils._pytree import tree_map
from rlinf.utils.pytree import register_pytree_dataclasses
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from gar_prefix130 import GarWorker125
from gar_worker117 import bridge116
from conditioning115 import impose
import gar_storage118 as storage
import gar_checkpoint125 as ckpt
from train142_data import loader,metadata,RAW
from train142_cache import open_mixed


def forward(model,data,**kwargs):
    obs,packed,n,m=data
    device=next(model.parameters()).device
    register_pytree_dataclasses(obs)
    obs=tree_map(lambda x:torch.as_tensor(x,device=device) if x is not None else None,obs)
    if packed.dtype!=torch.int32:
        raise TypeError('FP32 expert commands must cross FSDP unchanged')
    a=packed.view(torch.float32).to(device)
    n=n.to(device).long()
    t=torch.arange(50,device=device)[None,:]
    valid=t<n[:,None]
    a=a.gather(1,torch.minimum(t,n[:,None]-1)[...,None].expand_as(a))
    m=m.to(device)&valid[...,None]
    # The same y is used in x_t and in u_t. At t=1 the native MSE is
    # ||v - (y - a)||^2 = ||(y - v) - a||^2, including zero residual targets at known cells.
    y=impose(model.sample_noise(a.shape,device),a,m)
    errors=bridge116._call(model,a,m,PI0Pytorch.forward,obs,a,
                           noise=y,time=torch.ones(len(a),device=device,dtype=torch.float32))
    return (errors[...,:14].masked_fill(~valid[...,None],0).sum((1,2))/(14*n)).mean()


class One143(GarWorker125):
    def build_dataloader(self,data_paths,eval_dataset=False):
        assert not eval_dataset
        return loader(self.cfg,self._world_size,self._rank)

    def model_provider_func(self):
        model=super().model_provider_func()
        assert self.job117.name in ('gar143-one','probe143') and self.scope117==693436448
        assert self.cfg.actor.gar_parent and self.cfg.actor.gar_compact125
        self.priority=metadata(self.cfg).priority
        self.stats142=dict(raw=0,recovery=0,added=0,loss=[],step_seconds=[])
        model.sft_forward=MethodType(forward,model)
        return model

    def get_train_model_output(self,batch):
        obs,actions,lengths,keys=batch
        # OpenPI normalization returns NumPy float64. Match Mixed.prepare's FP32 cast here.
        a=torch.as_tensor(actions,dtype=torch.float32)
        count=int((torch.as_tensor(keys)<RAW).sum())
        self.stats142['raw']+=count
        self.stats142['added']+=int((torch.as_tensor(keys)>=18823).sum())
        self.stats142['recovery']+=len(keys)-count
        return super().get_train_model_output((obs,a.view(torch.int32),lengths,keys))

    def run_training(self):
        if not hasattr(self,'_prefix125'):
            open_mixed(self)
            torch.cuda.reset_peak_memory_stats()
        before=time.monotonic()
        r=super().run_training()
        stats=self.stats142
        stats['loss'].append(self.loss118[-1])
        stats['step_seconds'].append(time.monotonic()-before)
        if self.step117<=12 or self.step117%100==0:
            stats.update(step=self.step117,trainable=self.scope117,rank=self._rank,hist=self.hist.tolist(),
                         allocated=torch.cuda.max_memory_allocated()/2**30,
                         reserved=torch.cuda.max_memory_reserved()/2**30,
                         cache=self._prefix125.stats())
            dest=self.job117/f'train143-{self._rank}.json'
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(stats))
            tmp.replace(dest)
            if self.step117%100==0:
                stats['loss'].clear()
                stats['step_seconds'].clear()
        return r

    def save_checkpoint(self,save_path,step=0):
        if self.job117.name=='probe143':
            return
        assert self.job117.name=='gar143-one' and step==self.step117 and step%500==0
        assert Path(save_path).parent==storage.path(self.job117,step)
        ckpt.save(self,save_path,step)
        # No modifications to the other trainer or its archive. Keep only the requested
        # inference checkpoints and the latest verified full resume on fast storage.
        with patch.object(storage,'GUIDED',self.job117.name),patch.object(storage,'EVERY',1000000):
            storage.rotate(self.job117,step,self.loss118,self.cfg.actor.gar_keep,self.cfg.actor.gar_parent)
