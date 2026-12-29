"""Read-only GAR 185 gradient probe at update 7000, using an existing matching segment.

Run from the deployed pi185 directory in the trainer's Python environment:
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu TOKENIZERS_PARALLELISM=false \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LABELS=<fp16_dir> \
  python -B gradprobe185.py <deck> <job> <handoff182> <pi185>
All paths absolute. Requires the archived checkpoint, resolved yaml, and a matching
live read-only prefix lease or an equivalent reconstructed read-only cache. Only
load trusted local trainer artifacts. No optimizer step or write to trainer state.

Positions are zero based, chosen to allow the same style_data152.Sources reader
for all 64 examples, excluding raw examples that require a separate reader.
The CPU suffix is an FP32 approximation with its own seeded noise and BF16
cached K/V. Each branch uses the same forward. This probes three shared FFN
output matrices before optimizer preconditioning. FK gradients are excluded.
"""
import os,sys,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
import numpy as np
from pathlib import Path
D,J,H,M=map(Path,sys.argv[1:])
torch.set_num_threads(4)
read=lambda p:json.loads(p.read_bytes())
ck=7000
c=J/'checkpoints'/f'global_step_{ck}'/'actor'
load=lambda p:torch.load(p,map_location='cpu',weights_only=False,mmap=True)
sys.path.insert(0,str(D))
import train142
sys.path.insert(0,str(M))

import torch.nn.functional as F
from omegaconf import OmegaConf
from style_data152 import Sources,table,read as manifest,NEW,get
from openpi.training import data_loader as dl
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
cfg=OmegaConf.load(max(J.glob('launches/*/size_ranking.yaml')))
mod=cfg.actor.model
ref=get(Path(cfg.actor.mix142))['all'][0]['root']
op=get_openpi_config(mod.openpi.config_name,model_path=mod.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=mod.openpi_data)
dc=op.data.create(op.assets_dirs,op.model)
info=manifest(cfg)
src=Sources(info,table(info),None)
ds=dl.transform_dataset(src,dc)
base=H/'joint185'
from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
from openpi.models_pytorch.gemma_pytorch import modeling_gemma as gg
from supervision import Space,spatial
import guide182
from physical185 import build
from safetensors import safe_open
import gar_shared130


weights=load(c/'model_state_dict/full_weights.pt')['expert']
aux=load(c/'local_shard_checkpoint/checkpoint_rank_0.pt')['state']['aux185']
space=Space(1024)
space.load_state_dict({k.removeprefix('gar185_space.'):v for k,v in aux.items()})
space.eval().requires_grad_(False)
pfx='paligemma_with_expert.gemma_expert.model.'
def linear(x,k):
    return F.linear(x,weights[k+'.weight'],weights.get(k+'.bias'))
def norm(x,k,t):
    scale,shift,gate=linear(t,k+'.dense').unsqueeze(1).chunk(3,-1)
    return F.rms_norm(x,(1024,),eps=1e-6)*(1+scale)+shift,gate

slots_path=Path(read(D/'active159.json')['map'])
slots=np.load(slots_path)
lease=read(slots_path.parent/'lease.json')
assert lease['lo']<=7038 and lease['hi']>7051
def mapped(name,shape,dtype):
    path,dev,ino,size=lease[name]
    s=os.stat(path)
    assert (s.st_dev,s.st_ino,s.st_size)==(dev,ino,size)
    return np.memmap(path,mode='r',dtype=dtype,shape=shape)
bank=mapped('data',(lease['slots'],18,2,1,968,256),np.uint16)
index=mapped('index',(lease['slots'],33),np.uint8)
bridge=build(H)
table_n=(np.load(base/'catalog.npy',mmap_mode='r'),np.load(base/'lengths.npy',mmap_mode='r'))

def teacher(key):
    s=int(key)//1024*1024
    file=next(Path(os.environ['LABELS']).glob('keys-%09d-*.safetensors'%s))
    with safe_open(str(file),framework='pt',device='cpu') as h:
        return h.get_tensor('feature')[int(key)-s].clone()

layers_test=[1,9,18]
params=[weights[pfx+'layers.'+str(i-1)+'.mlp.down_proj.weight'].requires_grad_(True) for i in layers_test]
def run(ix):
    key=int(ids[ix])
    r=ds[key-20080]
    slot=int(slots[key]); assert slot>=0 and index[slot,0]
    tokens=[r['tokenized_prompt'],r['tokenized_prompt_mask'],*r['image_mask'].values()]
    digest=gar_shared130.digest((slot,*[np.asarray(x).tobytes() for x in tokens]))
    assert digest==index[slot,1:].tobytes(),(digest.hex(),index[slot,1:].tobytes().hex())
    kv=torch.from_numpy(bank[slot].copy()).view(torch.bfloat16).float()
    mask=torch.cat([torch.ones(768,dtype=torch.bool),torch.as_tensor(r['tokenized_prompt_mask']).bool(),torch.ones(160,dtype=torch.bool)])
    pos=mask.cumsum(0)[-160:]-1
    freq=pos[:,None]*(1/(10000**(torch.arange(0,256,2).float()/256)))[None,:]
    freq=torch.cat([freq,freq],-1)
    a=torch.tensor(r['actions'],dtype=torch.float32)[None]
    length=int(table_n[1][key])
    a[:,length:]=a[:,length-1:length].clone()
    real=torch.arange(160)[None,:]<length
    known=torch.from_numpy(chosen[ix:ix+1])&real[...,None]
    torch.manual_seed(185+ix+64*(update-7000))
    noise=torch.randn_like(a)
    noise[...,:14]=torch.where(known,a[...,:14],noise[...,:14])
    t=create_sinusoidal_pos_embedding(torch.ones(1),1024,min_period=4e-3,max_period=4.,device=a.device).float()
    t=F.silu(linear(F.silu(linear(t,'time_mlp_in')),'time_mlp_out'))
    x=linear(noise,'action_in_proj')+linear(known.float(),'gar_mask_proj')
    x.requires_grad_(True)
    layers=[]
    # Gemma suffix forward, keeping the residual stream for spatial supervision.
    for i in range(18):
        k=pfx+'layers.'+str(i)+'.'
        h,g=norm(x,k+'input_layernorm',t)
        q,kk,v=[linear(h,k+'self_attn.'+s+'_proj').view(1,160,-1,256).transpose(1,2) for s in 'qkv']
        q,kk=gg.apply_rotary_pos_emb(q,kk,freq.cos()[None],freq.sin()[None])
        kk=torch.cat((kv[i,0][None],kk),dim=2)
        v=torch.cat((kv[i,1][None],v),dim=2)
        y=F.scaled_dot_product_attention(q,kk,v,attn_mask=mask[None,None,None,:]).transpose(1,2).reshape(1,160,2048)
        x=gg._gated_residual(x,linear(y,k+'self_attn.o_proj'),g)
        h,g=norm(x,k+'post_attention_layernorm',t)
        y=F.gelu(linear(h,k+'mlp.gate_proj'),approximate='tanh')*linear(h,k+'mlp.up_proj')
        x=gg._gated_residual(x,linear(y,k+'mlp.down_proj'),g)
        layers.append(x)
    out=linear(norm(x,pfx+'norm',t)[0],'action_out_proj')
    main=guide182.weighted((out-noise+a).square(),real,known)
    keys=bridge.keys(np.array([key]))[0]
    features=torch.stack([teacher(i) if i>=0 else torch.zeros(3,16,2048) for i in keys])[None]
    valid=torch.from_numpy(keys>=0)[None,:,None,None].expand(1,5,3,16)
    side=spatial(space(layers,real),features,valid,delta=True).mean()*.30
    ga=torch.autograd.grad(main,params,retain_graph=True)
    gs=torch.autograd.grad(side,params)
    return main.item(),side.item(),int(bridge.task[keys[0]]),ga,gs

def calc(gr1,gr2):
    u,v=gr1.flatten(),gr2.flatten()
    return [u.norm().item(),v.norm().item(),(v.norm()/u.norm()).item(),F.cosine_similarity(u,v,dim=0).item()]
for update in (7038,7044,7051):
    ids=np.load(base/'draws64.npy',mmap_mode='r')[update*64:update*64+64]
    chosen=np.zeros((64,160,14),bool)
    # Interleaved ranks. Restore each microbatch's true guide randomness.
    for ub in (0,1):
        for rank in (0,1):
            si=slice(ub*32+rank,ub*32+32,2)
            chosen[si]=guide182.targets(table_n,ids[si],int(cfg.actor.seed),rank,2*update+ub)
    ga=[torch.zeros_like(p) for p in params]
    gs=[torch.zeros_like(p) for p in params]
    results=[]
    for i in range(64):
        assert ids[i]>=NEW
        u,v,t,ma,ms=run(i)
        results.append((i,int(ids[i]),t,u,v))
        for j in range(len(params)):
            ga[j]+=ma[j]
            gs[j]+=ms[j]
    n=len(results); assert n==64
    # Form the effective-batch gradient BEFORE computing ratios or cosines.
    report=dict(ck=ck,position=update,per_task=np.bincount([x[2] for x in results]).tolist(),
                size=n,action=sum(x[-2] for x in results)/n,space=sum(x[-1] for x in results)/n,
                norms={str(k):calc(a/n,b/n) for k,a,b in zip(layers_test,ga,gs)})
    print('RESULT',json.dumps(report),flush=True)
