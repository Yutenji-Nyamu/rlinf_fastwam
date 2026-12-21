"""Teacher endpoints on the exact official-frame loader. Write an isolated destination only."""
import argparse,hashlib,json,os
from pathlib import Path
import torch
from omegaconf import OmegaConf
from torch.utils._pytree import tree_map
from rlinf.utils.pytree import register_pytree_dataclasses
from size_pools import build_loader
from size_prompts import load_policy_prompts,resolve_policy
from rlinf.models.embodiment.openpi import get_model
from gar_cache124 import row_keys
from gar_shared130 import digest

TEACHER='0413ff7a8e2dccdd28097b0209143aa2afb2a38be8d76e0558e0c094cd41f6e1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):h.update(part)
    return h.hexdigest()

def on_device(obs,dev):
    register_pytree_dataclasses(obs)
    return tree_map(lambda x:torch.as_tensor(x,device=dev) if x is not None else None,obs)

def recipe(cfg):
    p=Path(cfg.data.size_manifest)
    source=json.loads(p.read_bytes())
    if (list(source)!=['raw'] or len(source['raw'])!=50 or
            sum(b-a for row in source['raw']for a,b in row['spans'])!=13460):
        raise ValueError('Expected 50 clean episodes only')
    return dict(teacher=TEACHER,manifest=sha(p),base=str(cfg.actor.model.model_path),
                normalization=sha(cfg.actor.model.openpi_data.norm_stats_path),
                steps=10,horizon=50,real=14,padded=32)

def choose(payload,batch,replica):
    ids=row_keys(batch)
    idx=[q[0] for q in ids]
    if any(k<0 or k>=len(payload['digests']) or payload['digests'][k]!=digest(key)
           for k,key in zip(idx,ids)):
        raise ValueError('Wrong frame, state, instruction or camera masks')
    return (payload['noise'][replica,idx],torch.nn.functional.pad(payload['target'][replica,idx],(0,18)))


@torch.no_grad()
def generate(cfg,teacher,dst,device,replicas=1,smoke=False,*,fixture_frames=2):
    if replicas<=0 or dst.exists() or not cfg.data.size_phase_clip:
        raise ValueError('Need a new destination, actual window lengths and >=1 replica')
    if fixture_frames not in (2,32) or (not smoke and fixture_frames != 2):
        raise ValueError('Reduced bank only available for fixtures')
    count=fixture_frames if smoke else 13460
    spec=recipe(cfg)
    if smoke:
        cfg.actor.micro_batch_size=min(4,count)
        cfg.actor.global_batch_size=min(4,count)
        cfg.data.num_workers=0
    else:
        assert cfg.actor.micro_batch_size==16 and cfg.actor.global_batch_size==32
    w=resolve_policy(teacher)[1]
    assert sha(w)==TEACHER and teacher.name=='global_step_50000'
    net=get_model(cfg.actor.model)
    load_policy_prompts(net,w)
    net.to(device).eval().requires_grad_(False)
    assert net.config.num_steps==10 and not net.config.sft_image_augmentation
    loader,_=build_loader(cfg,1,0,sequential_frames=count)
    shape=(replicas,count,50)
    data=dict(recipe=spec,smoke=smoke,replicas=replicas,digests=[],
              noise=torch.empty((*shape,32),dtype=torch.float32),target=torch.empty((*shape,14),dtype=torch.float32))
    rng=torch.Generator().manual_seed(140)
    cursor=0
    for batch in loader:
        ids=row_keys(batch)
        n=min(count-cursor,len(ids))
        if not n:break
        assert [x[0] for x in ids[:n]]==list(range(cursor,cursor+n))
        obs=on_device(batch[0],device)
        data['digests'].extend(digest(x)for x in ids[:n])
        views,mask,tok,tm,state=net._preprocess_observation(obs,train=False)
        out,pad,cache=net._build_prefix_cache(views,mask,tok,tm)
        for r in range(replicas):
            z=torch.randn((len(ids),50,32),generator=rng,dtype=torch.float32)
            goal=net._sample_actions_with_prefix_cache(state,out,pad,cache,noise=z.to(device).clone(),
                      mode='eval',compute_values=False)['actions']
            data['noise'][r,cursor:cursor+n]=z[:n]
            data['target'][r,cursor:cursor+n]=goal[:n,:,:14].float().cpu()
        cursor+=n
        if smoke:print('prepared',cursor,flush=True)
        if cursor==count:break
    assert cursor==count and torch.isfinite(data['target']).all()
    with dst.open('xb')as f:torch.save(data,f)
    check=torch.load(dst,map_location='cpu',mmap=True,weights_only=True)
    assert check['recipe']==spec and check['digests']==data['digests']
    for k in ('noise','target'):assert torch.equal(data[k],check[k])
    print('teacher rows',count,'replicas',replicas,'bytes',dst.stat().st_size,flush=True)
    return net,batch,check


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path)
    p.add_argument('teacher',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--replicas',type=int,default=1)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not a.smoke:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('5','6') and torch.cuda.device_count()==1
    generate(OmegaConf.load(a.config),a.teacher,a.dest,torch.device('cpu' if a.smoke else 'cuda:0'),a.replicas,a.smoke)
