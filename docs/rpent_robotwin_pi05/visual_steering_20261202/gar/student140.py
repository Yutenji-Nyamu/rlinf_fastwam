"""Opt-in 10-to-1 drawer SFT worker. Only for a separate, unguided student job."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
from types import SimpleNamespace
from omegaconf import OmegaConf
import torch
from size_worker import SizeWorker
from gar_prefix130 import GarWorker125,LazyPrefix
from gar_checkpoint125 import WEIGHTS,load_weights,save
from targets140 import TEACHER,sha,recipe,on_device,choose
from mix140 import terms,split


def forward(net,data,**kwargs):
    obs,actions,lengths,pair=data
    device=next(net.parameters()).device
    obs=on_device(obs,device)
    z,target,selector=(v.to(device) for v in pair)
    actions=actions.to(device=device,dtype=torch.float32)
    lengths=lengths.to(device)
    idx=torch.arange(actions.shape[1],device=device)[None,:]
    valid=idx<lengths[:,None]
    lookup=torch.minimum(idx,lengths[:,None]-1).long()
    clean=actions.gather(1,lookup[...,None].expand_as(actions))
    eps=net.sample_noise(clean.shape,device)
    time=net.sample_time(len(clean),device)
    return terms(net,obs,clean,valid,z,target,eps,time,selector)[0]


class Student140(GarWorker125):
    def model_provider_func(self):
        a=self.cfg.actor
        if a.gar_parent or not a.gar_compact125 or not a.size_vision_cache_gib:
            raise ValueError('Expected the autonomous B32 worker with the vision cache')
        net=super().model_provider_func()
        if self.job117.name!='gar140-student' or self.job117.resolve()!=self.job117:
            raise ValueError('New student job required')
        self.teacher=Path(a.teacher140)
        w=self.teacher/WEIGHTS
        if sha(w)!=TEACHER:
            raise ValueError('Different teacher')
        bank=torch.load(a.bank140,mmap=True,weights_only=True,map_location='cpu')
        if (bank['smoke'] or bank['recipe']!=recipe(self.cfg) or len(bank['digests'])!=13460
                or bank['replicas']<1 or sha(a.bank140)!=a.bank_sha140):
            raise ValueError('Teacher bank does not match the active task')
        self.targets140=bank
        if not self.cfg.runner.resume_dir:
            net.load_state_dict(load_weights(w),strict=True)
        net.sft_forward=MethodType(forward,net)
        return net

    def run_training(self):
        if self.cfg.actor.get('gar_shared130') and not hasattr(self,'_prefix125'):
            # identity() needs the original checkpoint path. Only the cache sees this
            # reference. actor.gar_parent would also switch this run to a guided model.
            from gar_shared130 import identity
            def identity140(worker,namespace):
                shadow=SimpleNamespace(frame_features=worker.frame_features)
                cfg=OmegaConf.create(OmegaConf.to_container(worker.cfg,resolve=False))
                cfg.actor.gar_parent=str(self.teacher)
                shadow.cfg=cfg
                return identity(shadow,namespace)
            with patch('gar_shared130.identity',identity140):
                self._prefix125=LazyPrefix(self,self.cfg.actor.gar_prefix125)
        return super().run_training()

    def get_train_model_output(self,batch):
        obs,actions,lengths,keys=batch
        if len(keys)!=16 or self.gradient_accumulation!=1:
            raise ValueError('Expected 16 per GPU, B32')
        seed=int(self.cfg.actor.seed)
        step=self.step117
        replica=(seed+step+self._rank)%self.targets140['replicas']
        z,teacher=choose(self.targets140,batch,replica)
        pair=(z,teacher,split(len(keys),self._rank,step,seed,'cpu'))
        result=SizeWorker.get_train_model_output(self,(obs,actions,lengths,pair,keys))
        self.loss118.append(float(result[1]['loss']))
        self.step117+=1
        return result

    def save_checkpoint(self,save_path,step=0):
        # No registration in the old raw/guided archive rotation. Keep compact resume files.
        expected=self.job117/'checkpoints'/f'global_step_{step}'
        if Path(save_path).parent!=expected or self.step117!=step:
            raise ValueError('Student checkpoint step or directory mismatch')
        save(self,save_path,step)
