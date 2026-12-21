"""Matched guide-budget probe at 44k. CPU only. No optimizer, no parameter updates."""
from pathlib import Path
import io
import json
import sys
import os
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from rlinf.models.embodiment.openpi import get_model
import gar_policy119 as policy
from size_prompts import load_policy_prompts, resolve_policy
sys.path.insert(0,str(policy.GAR))
import bridge116 as gar
from label114 import draw_mask, identify


def read(path):
    return json.loads(path.read_bytes())


def measure(net, norm, meta, i, start, tau):
    root = Path(meta[i]['root'])
    table = pq.read_table(root/f'data/chunk-000/episode_{i:06d}.parquet', use_threads=False)
    task = {row['task_index']:row['task'] for row in
            map(json.loads,(root/'meta/tasks.jsonl').read_bytes().splitlines())}
    def photo(camera):
        row = table['observation.images.cam_'+camera][start].as_py()
        with Image.open(io.BytesIO(row['bytes']) if row.get('bytes') else root/row['path']) as img:
            return torch.from_numpy(np.array(img.convert('RGB')))
    state = np.asarray(table['observation.state'].to_pylist(),np.float32)
    u = np.asarray(table['action'].to_pylist(),np.float32)
    def reps(x):
        return x[None].expand(5,*x.shape).contiguous()
    inputs = dict(main_images=reps(photo('high')),
                  wrist_images=reps(torch.stack([photo('left_wrist'),photo('right_wrist')])),
                  states=reps(torch.from_numpy(state[start])),
                  task_descriptions=[task[table['task_index'][start].as_py()]]*5,
                  extra_view_images=None)
    obs = Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
    sp = identify(np.vstack([state[0],u]))
    mask = torch.from_numpy(draw_mask(sp,np.full(5,start),np.arange(5)))
    size = min(50,len(u)-start)
    valid = (torch.arange(50)[None,:]<size).expand(5,-1)
    actions = norm({'actions':u[start+np.minimum(np.arange(50),size-1)]})['actions']
    target = reps(torch.nn.functional.pad(torch.tensor(actions,dtype=torch.float32),(0,net.config.action_dim-14)))
    noise = reps(torch.randn(target.shape[1:],generator=torch.Generator().manual_seed(137000+i*300+start)))
    h = []
    with net.action_out_proj.register_forward_pre_hook(lambda _,x:h.append(x[0].detach())):
        err=gar._call(net,target,mask,PI0Pytorch.forward,obs,target,noise=noise,time=torch.full((5,),float(tau)))
    use = valid[...,None] & ~mask
    loss = (err[...,:14]*use).sum((1,2))/use.sum((1,2))
    common = (err[...,:14]*use[-1]).sum((1,2))/use[-1].sum()
    assert err.shape[0]==5 and len(h)==1 and loss.isfinite().all()
    grad = torch.stack([torch.autograd.grad(v,net.action_out_proj.weight,retain_graph=True)[0].flatten().float() for v in loss])
    gram = (grad@grad.T).detach().double().numpy()
    return dict(episode=i,start=start,tau=tau,n=int(size),counts=(mask[:,:,[0,6,7,13]].sum((1,2))).tolist(),
                loss=loss.detach().tolist(), common=common.detach().tolist(), gram=gram.tolist())


def main(g):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(137)
    assert not torch.cuda.is_available()
    selection = g/'guided-selection'
    spec = next(s for s in read(selection/'candidates.json') if s['step']==44000 and s['budget']==4)
    ckpt=Path(spec['checkpoint'])
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    norm=policy.configure(ckpt)
    net=get_model(cfg)
    gar.install(net)
    load_policy_prompts(net,resolve_policy(ckpt)[1])
    net.to('cpu').requires_grad_(False).eval()
    net.action_out_proj.weight.requires_grad_(True)
    prepare=net._preprocess_observation
    net._preprocess_observation=lambda obs,train:prepare(obs,train=False)
    meta=read(g.parent/'regrasp-v1/clean-pools.json')['raw']
    for i in [0,7,14,21]:
        for start in [100,0,200]:
            tau=(.25,.55,.85,.95)[(i+start//50)%4]
            print('METRIC137 '+json.dumps(measure(net,norm,meta,i,start,tau)),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
