"""Optional single-task action-token finetune. No retrieval or position in the trajectory."""
import torch
import numpy as np
from pathlib import Path
import hashlib,time,json,os
from torch import nn

class Correction(nn.Module):
    def __init__(self,width,rank):
        super().__init__()
        self.down=nn.Linear(width,rank,bias=False)
        self.up=nn.Linear(rank,4096,bias=True)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
        self.register_buffer('center',torch.zeros(width))
        self.register_buffer('gain',torch.ones(width))
    def forward(self,x):
        return self.up(self.down((x.float()-self.center)*self.gain))
class Readout(nn.Module):
    def __init__(self,base,adapter):
        super().__init__()
        self.base=base;self.adapter=adapter
    def forward(self,h):
        return self.base(h).float()+self.adapter(h)
def install(net,path):
    meta=torch.load(path,map_location='cpu',weights_only=True)
    assert meta['format']=='ora-action-head-1'and meta['base']==248077
    out=net.lm_head
    correction=Correction(out.weight.shape[1],meta['rank'])
    correction.load_state_dict(meta['state'],strict=True)
    net.lm_head=Readout(out,correction.eval().to(out.weight.device))
    return net

@torch.inference_mode()
def forced(net,batch,ids,offset,device):
    """Teacher forcing with exactly the same cache and one-token steps as deployment."""
    from orapolicy import tensor_batch
    feed=tensor_batch([batch],device)
    labels=torch.as_tensor(ids,device=device,dtype=torch.long).reshape(1,5)
    cache=None
    last=[]
    for i in range(5):
        output=net.model(**feed,past_key_values=cache,use_cache=True,return_dict=True)
        cache=output.past_key_values
        last.append(output.last_hidden_state[0,-1:].clone())
        feed=dict(input_ids=labels[:,i:i+1]+offset)
    return torch.cat(last)

@torch.inference_mode()
def features(net,processor,folder,device):
    record=json.loads((folder/'result.json').read_bytes())
    assert record['success'] and record['stable'] and record['model']=='none' and record['live_views']
    assert record['diagnostic'].startswith('online-FSQ-dynamic_')
    with np.load(folder/'labels.npz',allow_pickle=False)as z:
        images=z['images'];proprio=z['states'];labels=z['ids']
    assert len(images)==len(proprio)==len(labels) and labels.shape[1]==5
    hidden=[]
    for i,(rgb,tcp,ids) in enumerate(zip(images,proprio,labels)):
        batch=processor.encode(rgb,tcp,record['bank_text'])
        hidden.append(forced(net,batch,ids,processor.base,device))
        if i%10==0:print('extract',record['seed'],i,len(labels),flush=True)
    return torch.cat(hidden).cpu(),torch.as_tensor(labels).reshape(-1),record['seed']

def optimize(h,y,logits,width,rank=128,steps=1000):
    """Supervise only the 4096 released action rows. Inputs are frozen model features."""
    start=time.time();device=h.device
    head=Correction(width,rank).to(device)
    with torch.no_grad():
        mean=h.float().mean(0);stdev=h.float().std(0)
        head.center.copy_(mean);head.gain.copy_(1./stdev.clamp(min=.1*stdev.median().clamp_min(.01)))
    optim=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
    log=[];best=(-1.,None)
    for i in range(steps+1):
        scores=logits+head(h)
        loss=nn.functional.cross_entropy(scores,y)
        if i%20==0 or i==steps:
            with torch.no_grad():
                target=scores.gather(1,y[:,None]).flatten()
                dif=target-scores.scatter(1,y[:,None],-torch.inf).amax(1)
                minmargin=float(dif.min());correct=int((scores.argmax(-1)==y).sum())
                row=dict(it=i,loss=float(loss),hits=correct,n=len(y),min_margin=minmargin)
                log.append(row)
                if i%100==0:print(row,flush=True)
                if best[1] is None or minmargin>best[0]:
                    best=(minmargin,{k:v.detach().cpu().clone()for k,v in head.state_dict().items()})
                if i>=20 and minmargin>6:break
        if i==steps:break
        optim.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.0);optim.step()
    return best[1],dict(seconds=time.time()-start,samples=len(y),rank=rank,best_margin=best[0],learning_curve=log)
def fit(root,episodes,dest,device='cuda:0',rank=128,steps=1000):
    from orapolicy import Inputs,load_weights,cropped_logits
    t=time.time()
    torch.manual_seed(183)
    pre=Inputs(root)
    net=cropped_logits(load_weights(root,device),pre.base).requires_grad_(False)
    pieces=[features(net,pre,folder,device)for folder in episodes]
    h=torch.cat([x[0]for x in pieces]).to(device)
    y=torch.cat([x[1]for x in pieces]).to(device)
    assert h.ndim==2 and len(h)==len(y)
    logits=net.lm_head(h).float().detach()
    state,summary=optimize(h,y,logits,h.shape[1],rank,steps)
    summary['teacher_policy']='causal-five-symbols'
    summary['num_frozen']=sum(p.numel()for p in net.parameters()if not p.requires_grad)
    summary.update(rig=os.environ.get('ORA_RIG','yam'),episodes=[x[2]for x in pieces],base=pre.base,total_seconds=time.time()-t,
            parameters=sum(x.numel()for k,x in state.items() if k.startswith(('up.','down.'))))
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dest/'policy.tmp'
    torch.save(dict(format='ora-action-head-1',rank=rank,base=pre.base,state=state),tmp)
    tmp.replace(dest/'policy.pt')
    summary['sha256']=hashlib.sha256((dest/'policy.pt').read_bytes()).hexdigest()
    (dest/'fit.json').write_text(json.dumps(summary,indent=2))
    print('done',summary['episodes'],summary['learning_curve'][-1],summary['sha256'],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path);p.add_argument('out',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--rank',type=int,default=128)
    p.add_argument('--steps',type=int,default=1000)
    a=p.parse_args()
    fit(a.weights,a.inputs,a.out,rank=a.rank,steps=a.steps)
