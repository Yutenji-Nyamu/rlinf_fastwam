"""Fixed observation and noise, goal CFG and increasing numbers of true target frames."""
from pathlib import Path
import sys,json,numpy as np
T,M,J=map(Path,sys.argv[1:]); G=M.parent;D=M/'dense158'; H=G/'handoff170'; O=H/'style-selection159';sys.path[:0]=[str(T),str(M)]

from response159 import cases,projection
import os
out=Path(__file__).parent
def run(checkpoint,bank):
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
    norm=policy.configure(checkpoint)
    net=get_model(OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(checkpoint)[1])
    net.to('cpu').requires_grad_(False).eval()
    assert net.gar_mask_proj.weight.count_nonzero().item()
    report=[];traces={}
    scores=[]
    keys={'grasp':5,'place':18,'retreat':5,'handle':5,'carry':5}
    count={}
    def write():
        np.savez_compressed(out/'probe.npz',**traces)
        (out/'probe.tmp').write_text(json.dumps(scores,allow_nan=False))
        (out/'probe.tmp').replace(out/'probe.json')
    with torch.inference_mode():
        for name,ref,j,arm,rgb,state,paths in sorted(cases(),key=lambda r:r[1]['stage'] not in ('place','retreat')):
            x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                   states=torch.from_numpy(state[None]),task_descriptions=[ref['text']],extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
            images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
            _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
            noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)

            def forward(y,ids):
                goal=np.zeros((1,50,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool)
                for h in ids:
                    bits[0,h,arm]=True
                    goal[0,h,arm]=y[h,arm]
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                a=render(net,s,pad,kv,noise,target,bits)
                return net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:50,:14].copy()
            stage=ref['stage']
            count[stage]=count.get(stage,0)+1
            u=traces[name]=forward(paths[0],[])
            def orig(k):
                return bank[next(b for b in bank.files if b.startswith(name+'-') and float(b[len(name)+1:])==k)]
            base=[orig(k) for k in (0,1)]
            control=float(abs(base[0]-forward(paths[0],[j])).max()) if count[stage]==1 else None
            n=min(50,len(paths[0]),len(paths[1]))
            delta=paths[1][:n,arm]-paths[0][:n,arm]
            def measure(kind,v,ids):
                other=~np.isin(np.arange(n),ids)
                dv=v[1][:n,arm]-v[0][:n,arm]
                scores.append(dict(name=name,stage=stage,slot=j+1,method=kind,check=control,
                    gain=projection(dv[j],delta[j]),outside=projection(dv[other],delta[other]),
                    err=float(np.rad2deg(np.mean([(v[k][j,arm]-paths[k][j,arm])**2 for k in (0,1)])**.5)),
                    path_err=float(np.rad2deg(np.mean([(v[k][:n,arm][other]-paths[k][:n,arm][other])**2 for k in (0,1)])**.5))))
            for w in (0,1,1.25,1.5,2):
                measure(str(w),[u+w*(c-u) for c in base],[j])
            if count[stage]<=keys.get(stage,5):
                for points in (4,8):
                    ids=sorted(sorted(range(n),key=lambda h:abs(h-j))[:points])
                    v=[forward(paths[k],ids) for k in (0,1)]
                    for k in (0,1):traces[name+'-'+str(points)+'-'+str(k)]=v[k]
                    measure('local'+str(points),v,ids)
            print(name,stage,len(scores),control,flush=True)
            if len(traces)%3==0 or control is not None:write()
    write()
    print('complete',count)
if __name__=='__main__':
    run(J/'checkpoints/global_step_100000',np.load(H/'gar170-one-global_step_100000-follow.npz'))
