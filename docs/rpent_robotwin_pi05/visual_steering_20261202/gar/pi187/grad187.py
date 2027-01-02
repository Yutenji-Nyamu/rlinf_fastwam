"""Read-only CPU diagnostic adapted from pi185/gradprobe185.py. Uses the active map
and the 187 teacher reader. Set GAR_PROBE_STEP to a complete checkpoint, using
the training CPU-only environment and arguments: deck, checkpoint root, pi187, pi185-module.
Three effective batches without raw-reader rows. Shared FFN gradients before Adam.
No GPU or writes to the training cache. Does not include training rounding or exact RNG noise."""
import os,sys,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
import numpy as np
from pathlib import Path
D,J,H,M=map(Path,sys.argv[1:])
torch.set_num_threads(4)
read=lambda p:json.loads(p.read_bytes())
ck=int(os.environ['GAR_PROBE_STEP'])
assert (J/'checkpoints'/f'global_step_{ck}'/'size_complete.json').exists()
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
base=(H/'continuation200' if ck>125000 else H)/'joint185'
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
assert lease['active'] and lease['lo']<=ck<=lease['hi']
def mapped(name,shape,dtype):
    path,dev,ino,size=lease[name]
    s=os.stat(path)
    assert (s.st_dev,s.st_ino,s.st_size)==(dev,ino,size)
    return np.memmap(path,mode='r',dtype=dtype,shape=shape)
bank=mapped('data',(lease['slots'],18,2,1,968,256),np.uint16)
index=mapped('index',(lease['slots'],33),np.uint8)
from pi_labels187 import open_reader
from inverse185 import inverse
from fk185 import TCP,clean_joints,cooperation_mask
tcp=TCP(H.parent/'x185/kinematics.npz')
scale,offset=inverse(cfg)
reader=open_reader(cfg,0)
bridge=reader.bridge
table_n=(np.load(base/'catalog.npy',mmap_mode='r'),np.load(base/'lengths.npy',mmap_mode='r'))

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
    lab=reader(np.array([key]))
    side=spatial(space(layers,real),lab['features'],lab['visible'],delta=True).mean()*.30
    pred=clean_joints(noise,out,1.,scale,offset)
    truth=a[...,:14]*scale+offset
    coop=cooperation_mask(lab['start'],lab['spans'],real)
    absolute,relative=tcp.loss(pred,truth,real,coop)
    losses=[main,side,absolute.mean()*.15,relative.mean()*.015]
    grads=[torch.autograd.grad(v,params,retain_graph=i<3) for i,v in enumerate(losses)]
    return [x.item()for x in losses],int(bridge.task[keys[0]]),grads,int(coop.any())
def calc(g,h):
    p=sum(torch.sum(x*x).item()for x in g)**.5
    q=sum(torch.sum(x*x).item()for x in h)**.5
    dot=sum(torch.sum(x*y).item()for x,y in zip(g,h))
    assert p>0 and np.isfinite([p,q,dot]).all()
    return [q/p,dot/(p*q)if q else None]
draws=np.load(base/'draws64.npy',mmap_mode='r').reshape(-1,64)
ok=np.flatnonzero((draws[lease['lo']:min(ck,lease['hi'])]>=NEW).all(1))+lease['lo']
assert len(ok)>=3
print('three draw positions',ck,ok[-3:],flush=True)
for update in map(int,ok[-3:]):
    ids=np.load(base/'draws64.npy',mmap_mode='r')[update*64:update*64+64]
    chosen=np.zeros((64,160,14),bool)
    # Interleaved ranks. Restore each microbatch's true guide randomness.
    for ub in (0,1):
        for rank in (0,1):
            si=slice(ub*32+rank,ub*32+32,2)
            chosen[si]=guide182.targets(table_n,ids[si],int(cfg.actor.seed),rank,2*update+ub)
    names=['action','space','absolute','relative']
    grads=[[torch.zeros_like(p) for p in params]for _ in names]
    loss=[];tasks=[];active=0
    for i in range(64):
        assert ids[i]>=NEW
        row,t,ggs,coop=run(i)
        loss.append(row);tasks.append(t);active+=coop
        for dest,srcgrad in zip(grads,ggs):
            for v,u in zip(dest,srcgrad):v.add_(u,alpha=1/64)
    report=dict(ck=ck,draw=update,tasks=np.bincount(tasks,minlength=5).tolist(),coop=active,
        losses=dict(zip(names,np.mean(loss,axis=0).tolist())),
        ratio_cosine={name:calc(grads[0],grads[j]) for j,name in enumerate(names) if j})
    print('RESULT',json.dumps(report),flush=True)
