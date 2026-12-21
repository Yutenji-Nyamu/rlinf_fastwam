"""Standalone XYZ conditioning probe at 44k. CPU only. No optimizer, no parameter updates."""
from pathlib import Path
import io
import json
import sys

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
from label114 import identify


from condition138 import encode, hint, install, objective
from render137 import fk
params=json.loads(Path(__file__).with_name('left137.json').read_bytes())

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
        return x[None].expand(1,*x.shape).contiguous()
    inputs = dict(main_images=reps(photo('high')),
                  wrist_images=reps(torch.stack([photo('left_wrist'),photo('right_wrist')])),
                  states=reps(torch.from_numpy(state[start])),
                  task_descriptions=[task[table['task_index'][start].as_py()]],
                  extra_view_images=None)
    obs = Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
    sp = identify(np.vstack([state[0],u]))

    size = min(50,len(u)-start)
    valid = (torch.arange(50)[None,:]<size).expand(1,-1)
    actions = norm({'actions':u[start+np.minimum(np.arange(50),size-1)]})['actions']
    target = reps(torch.nn.functional.pad(torch.tensor(actions,dtype=torch.float32),(0,net.config.action_dim-14)))
    noise = reps(torch.randn(target.shape[1:],generator=torch.Generator().manual_seed(137000+i*300+start)))
    # Use one real observation and command sequence. Probe both the old supervised
    # subset and the new one. All comparisons use identical noise and diffusion time.
    xyz=torch.zeros(1,50,2,3)
    R=torch.eye(3).expand(1,50,2,3,3).clone()
    jaw=torch.zeros(1,50,2,1)
    flags=torch.zeros(1,50,2,3,dtype=torch.bool)
    idx=sp['pick'][1]-start-1
    assert 0<=idx<size
    xyz[0,idx,0]=torch.tensor(fk(params,u[[start+idx]])[0])
    flags[0,idx,0,0]=True
    extra=encode(xyz,R,jaw,flags)
    assert torch.equal(extra,encode(xyz,2*R,1-jaw,flags))
    # A known closed jaw is a different request from a missing jaw.
    flags[0,idx,0,2]=True
    assert not torch.equal(extra,encode(xyz,R,jaw,flags))
    net.requires_grad_(False)
    with torch.no_grad():
        base=PI0Pytorch.forward(net,obs,target,noise=noise,time=torch.full((1,),tau))
    install(net)
    calls=[]
    def hook(_,x):
        calls.append(x[0].detach().clone())
    with net.action_in_proj.register_forward_pre_hook(hook),hint(net,extra):
        err=PI0Pytorch.forward(net,obs,target,noise=noise,time=torch.full((1,),tau))
    assert len(calls)==1
    assert torch.equal(base,err)
    expected=(tau*noise+(1-tau)*target).to(calls[0].dtype)
    assert torch.equal(calls[0],expected)
    obj=objective(err,valid)
    ge,gw=torch.autograd.grad(obj,(err,net.ee_condition.weight))
    assert torch.isfinite(gw).all() and gw.abs().max()>0
    assert int(ge.count_nonzero())==size*14
    assert not ge[...,14:].count_nonzero()
    last=valid.clone()
    last[:,43:]=False
    m=err.detach().requires_grad_(True)
    grad=torch.autograd.grad(objective(m,last),m)[0]
    assert int(grad.count_nonzero())==43*14
    def sample():
        return net.sample_actions(obs,noise=noise.clone(),mode="eval",compute_values=False)["actions"]
    with torch.no_grad():
        raw=sample()
        seen=[]
        with hint(net,extra),net.ee_condition.register_forward_hook(lambda *args:seen.append(1)):
            guided=sample()
        assert len(seen)==10 and torch.equal(raw,guided)
    return dict(denoise_calls=len(seen),same_sample_at_zero_init=torch.equal(raw,guided),
                episode=i,start=start,size=size,slot=idx+1,xyz=xyz[0,idx,0].tolist(),
        same_as_no_condition_before_update=torch.equal(base,err),
        noisy_state_preserved=torch.equal(calls[0],expected),
        old_valid_if_arm_fixed=size*14-6,new_valid=int(ge.count_nonzero()),
        n6_at_hint=int(ge[0,idx,:6].count_nonzero()),
        projection_size=gw.numel(),projection_grad_norm=float(gw.float().norm()),
        padded_tail_grad_count=int(grad[:,43:].count_nonzero()),optimizer_updates=0)


def main(g):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(138)
    assert not torch.cuda.is_available()
    selection=g/'guided-selection'
    spec=next(s for s in read(selection/'candidates.json') if s['step']==44000 and s['budget']==4)
    ckpt=Path(spec['checkpoint'])
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    norm=policy.configure(ckpt)
    net=get_model(cfg)
    gar.install(net)
    load_policy_prompts(net,resolve_policy(ckpt)[1])
    net.to('cpu').requires_grad_(False).eval()
    prepare=net._preprocess_observation
    net._preprocess_observation=lambda obs,train:prepare(obs,train=False)
    meta=read(g.parent/'regrasp-v1/clean-pools.json')['raw']
    print('PILOT138 '+json.dumps(measure(net,norm,meta,0,0,.5)),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
