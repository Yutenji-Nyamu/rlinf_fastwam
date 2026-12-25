"""Paired style/waypoint tests with four model branches. Independent of the physics success counter."""
import os,sys,time,json
from pathlib import Path
import numpy as np
from response174 import D,read
STAGES={'fast':('pick',0),'careful':('align',7),'lift_high':('across',0)}
def make_cases(sample=False):
    rows=read(D/'manifest159.json')
    seen=set()
    for r in rows:
        style=r['style']
        if style not in STAGES or sample and style in seen:continue
        seen.add(style)
        event,col=STAGES[style];a,b=r['events'][event]
        first=0 if style=='fast' else max(0,a-42)
        target=b if style!='lift_high' else (a+b)//2
        j=target-1-first
        assert first in r['starts'] and 0<=j<100
        p=D/r['key']
        rgb=np.load(p/'rgb.npy',mmap_mode='r')[first].copy()
        q=np.load(p/'q.npy')
        truth=q[first+1:min(r['stop'],first+100)+1]
        assert len(truth)>j and len(truth)>=8
        yield r,first,j,slice(col,col+6),rgb,q[first],truth
def sets(n,j):
    # Keep one common waypoint and use nested evenly spaced teacher targets for coverage.
    anchors=[j]
    for k in (1,4,8):
        while len(anchors)<k:
            dist=abs(np.arange(n)[:,None]-anchors).min(axis=1)
            anchors.append(int(np.argmax(dist)))
        yield tuple(sorted(anchors))
def mix(u,s,g,b):
    yield 'plain',u
    yield 'style',s
    yield 'goal',g
    for v in (1.,1.25,1.5,2.):
        yield f'joint-{v:g}',b if v==1 else u+v*(b-u)
    for x,y in ((1,1),(1,1.25),(1.25,1),(1.25,1.25),(1.5,1.5),(2,2)):
        yield f'separate-{x:g}-{y:g}',u+x*(s-u)+y*(g-u)
    yield 'point-only-1.25',s+1.25*(b-s)
def run(checkpoint,out,small=False):
    import torch
    from openpi.models.model import Observation
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import resolve_policy,load_policy_prompts
    from visible140 import install,render
    import gar_policy119 as policy
    assert not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    torch.manual_seed(150);os.environ['GAR_BUDGET']='4'
    weight=resolve_policy(checkpoint)[1]
    if weight is None or not weight.is_file():raise FileNotFoundError(checkpoint)
    norm=policy.configure(checkpoint)
    from omegaconf import open_dict
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    with open_dict(cfg.openpi):
        cfg.openpi.action_horizon=cfg.openpi.action_chunk=100
    cfg.num_action_chunks=100
    net=get_model(cfg)
    assert net.config.action_chunk==net.config.action_horizon==100
    install(net)
    load_policy_prompts(net,weight)
    net.to('cpu').requires_grad_(False).eval()
    assert net.gar_mask_proj.weight.count_nonzero().item()
    report=[];raw={};start=time.monotonic()
    with torch.inference_mode():
        for r,t,j,arm,rgb,state,y in make_cases(small):
            n=len(y);style=r['style']
            noise=torch.randn((1,100,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)
            masks=list(sets(n,j));other=np.ones(n,bool);other[list(masks[-1])]=False
            assert other.any() and j in masks[0]
            key=r['key']
            blocks={}
            for tag in ('',style):
                text='Style: '+tag+'. '+r['text'] if tag else r['text']
                x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                       states=torch.from_numpy(state[None]),task_descriptions=[text],extra_view_images=None)
                obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
                images,imask,tokens,tm,s=net._preprocess_observation(obs,train=False)
                _,pad,kv=net._build_prefix_cache(images,imask,tokens,tm)
                def branch(slots):
                    goal=np.zeros((1,100,14),np.float32)
                    bits=torch.zeros(goal.shape,dtype=torch.bool)
                    if slots:
                        ids=list(slots)
                        bits[0,ids,arm]=True;goal[0,ids,arm]=y[ids,arm]
                    target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                    return render(net,s,pad,kv,noise.clone(),target,bits)
                for ix in ([(),masks[0],*masks[1:]]if tag else [(),masks[0]]):
                    a=branch(ix)
                    blocks[tag,len(ix)]=a
                    raw[key+'-'+(tag or 'untagged')+'-'+str(len(ix))]=a.detach().float().cpu().numpy()
            def decode(a):
                return net.output_transform({'actions':a.clone(),'state':obs.state})['actions'][0].cpu().numpy()[:n,:14]
            def score(a):
                z=decode(a)
                assert z.shape==y.shape and np.isfinite(z).all()
                d=np.rad2deg(z[:,arm]-y[:,arm])
                return [float(np.sqrt(np.mean(d[j]**2))),float(np.sqrt(np.mean(d[other]**2)))]
            combos={k:score(v) for k,v in mix(blocks['',0],blocks[style,0],blocks['',1],blocks[style,1])}
            density={str(k):score(blocks[style,k]) for k in (1,4,8)}
            assert density['1']==combos['joint-1']
            report.append(dict(key=key,style=style,seed=r['seed'],t=t,j=j+1,n=n,points=[[i+1 for i in a]for a in masks],cfg=combos,density=density))
            if len(report)%10==1:print('cases',len(report),key,flush=True)
    assert len(report)==(3 if small else 102)
    by={}
    for label in STAGES:
        part=[r for r in report if r['style']==label]
        assert len(set(r['seed']for r in part))==len(part)==(1 if small else 34)
        by[label]={s:{k:np.median([r[s][k]for r in part],0).round(5).tolist() for k in part[0][s]}for s in ('cfg','density')}
    np.savez_compressed(out.with_suffix('.npz'),**raw)
    result=dict(model=checkpoint.parents[1].name,step=checkpoint.name,mode='smoke' if small else 'paired',count=len(report),
                outputs=len(raw),noise=143,columns=['specified_deg_rmse','other_deg_rmse_excluding_all_eight_steps'],elapsed=round(time.monotonic()-start,1),summary=by,rows=report)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(out)
    print('OK',result['count'],result['outputs'],result['elapsed'])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),'--smoke'in sys.argv)
