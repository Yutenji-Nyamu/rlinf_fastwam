"""Standalone probe. A copy of raw 50k only. No training state is written."""
from pathlib import Path
import sys, json, time, statistics, os, io, contextlib
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from openpi import transforms
from openpi.shared import normalize
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts,resolve_policy
from size_runtime import B
from dist140 import predict_once, masked, loss

def read(f): return json.loads(f.read_bytes())

def inputs(g, model, cfg, n, dev):
    root=Path(read(g.parent/'regrasp-v1/clean-pools.json')['raw'][0]['root'])
    tab=pq.read_table(root/'data/chunk-000/episode_000000.parquet',use_threads=False)
    ids=np.linspace(0,len(tab)-50,n).round().astype(int)
    labels={r['task_index']:r['task'] for r in map(json.loads,(root/'meta/tasks.jsonl').read_bytes().splitlines())}
    def photo(name,i):
        r=tab['observation.images.cam_'+name][int(i)].as_py()
        with Image.open(io.BytesIO(r['bytes']) if r.get('bytes') else root/r['path']) as img:
            return np.asarray(img.convert('RGB'))
    def tensor(x):return torch.from_numpy(np.asarray(x)).to(dev)
    env=dict(main_images=tensor([photo('high',i)for i in ids]),
             wrist_images=tensor([[photo(k,i)for k in ('left_wrist','right_wrist')]for i in ids]),
             extra_view_images=None,states=tensor(np.asarray(tab['observation.state'].to_pylist(),np.float32)[ids]),
             task_descriptions=[labels[tab['task_index'][int(i)].as_py()] for i in ids])
    obs=Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(env),transpose=False)))
    norm=transforms.Normalize(normalize.load(Path(cfg.openpi_data.norm_stats_path).parent),use_quantiles=False)
    u=norm({'actions':np.asarray(tab['action'].to_pylist(),np.float32)})['actions']
    x=tensor([u[i:i+50] for i in ids]).float()
    return obs, torch.nn.functional.pad(x,(0,32-x.size(-1)))

def main(g,device):
    cpu=device=='cpu'
    dev=torch.device(device)
    torch.set_num_threads(2 if cpu else 1)
    torch.manual_seed(140)
    if cpu: assert not torch.cuda.is_available()
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='5' and torch.cuda.device_count()==1
        assert int(read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu'])==5
    n=1 if cpu else 16
    cfg=OmegaConf.load(B/'training/config/sidney_sft_base.yaml').actor.model
    ckpt=Path(read(g/'raw-selection/selected.json')['checkpoint'])
    assert not read(ckpt/'size_policy.json')['gar_guided']
    model=get_model(cfg)
    load_policy_prompts(model,resolve_policy(ckpt)[1])
    model.to(dev).requires_grad_(False).eval()
    obs,x=inputs(g,model,cfg,n,dev)
    z=torch.randn_like(x)
    eps=torch.randn_like(x)
    t=torch.distributions.Beta(1.5,1.).sample((n,)).to(dev)*.999+.001
    valid=torch.ones((n,50),dtype=torch.bool,device=dev)
    def sync():
        if not cpu:torch.cuda.synchronize()
    def timed(fn):
        sync();start=time.perf_counter()
        a=fn()
        sync();return a,round(1000*(time.perf_counter()-start),3)
    rec=dict(batch=n,device=device,step=50000,training=False)
    with torch.no_grad():
        images,masks,tok,tm,state=model._preprocess_observation(obs,train=False)
        prefix=lambda:model._build_prefix_cache(images,masks,tok,tm)
        (out,pad,kv),rec['prefix_ms']=timed(prefix)
        def sample(steps):
            object.__setattr__(model.config,'num_steps',steps)
            return model._sample_actions_with_prefix_cache(state,out,pad,kv,noise=z.clone(),mode='eval',compute_values=False)['actions']
        one=sample(1)
        test=predict_once(model,state,pad,kv,z)
        rec['delta']=float((one-test).abs().max())
        assert rec['delta']<1e-5
        teacher=sample(10)
        rec['initial_mse']=float(masked(one,teacher,valid))
        rec['times']={}
        if not cpu:
            for k,fn in [('prefix',prefix),('teacher10',lambda:sample(10)),('student1',lambda:sample(1)),('direct1',lambda:predict_once(model,state,pad,kv,z))]:
                rec['times'][k]=[timed(fn)[1] for _ in range(5)]
    for name,p in model.named_parameters():
        if name.startswith(('paligemma_with_expert.gemma_expert.','action_in_proj.','action_out_proj.','time_mlp_in.','time_mlp_out.')):
            p.requires_grad_(not cpu or name.startswith('action_out_proj.'))
    params=[p for p in model.parameters() if p.requires_grad]
    rec['params']=sum(p.numel() for p in params)
    if not cpu:assert rec['params']==693422112
    print('TEACHER140',json.dumps(rec),flush=True)
    def back():
        model.zero_grad(set_to_none=True)
        total,kd,fm=loss(model,state,pad,kv,z,teacher,x,valid,eps,t)
        total.backward()
        return [total.detach(),kd,fm]
    metrics,rec['first_grad_ms']=timed(back)
    rec['metrics']=list(map(float,metrics))
    rec['head_grad']=float(model.action_out_proj.weight.grad.norm())
    assert 0<rec['head_grad']<float('inf')
    rec['back_ms']=[]
    if not cpu:
        inactive=[(k,p.numel()) for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
        rec['inactive']=inactive
        rec['receiving_grad']=sum(p.numel() for p in params if p.grad is not None)
        print("GRAD140",inactive[:5],len(inactive),flush=True)
        assert all(name.endswith(("lm_head.weight","embed_tokens.weight")) for name,_ in inactive)
        for i in range(4):
            _,ms=timed(back)
            rec['back_ms'].append(ms)
        rec['peak_gib']=torch.cuda.max_memory_allocated()/2**30
    print('PILOT140',json.dumps(rec),flush=True)

if __name__=='__main__': main(Path(sys.argv[1]),sys.argv[2])
