"""Read-only H100 numerical width benchmark on an otherwise idle, dedicated GPU."""
import os,sys,json,dataclasses,time,statistics
from pathlib import Path
import numpy as np
from cfg175 import make_cases
M=Path(__file__).resolve().parent
def run(checkpoint,multi=False):
    import torch
    from openpi.models.model import Observation
    from omegaconf import OmegaConf,open_dict
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import resolve_policy,load_policy_prompts
    from visible140 import install
    import gar_policy119 as policy
    from eval142_policy import once
    from width152 import cut
    assert torch.cuda.device_count()==1
    torch.manual_seed(150)
    weight=resolve_policy(checkpoint)[1]
    norm=policy.configure(checkpoint)
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    with open_dict(cfg.openpi):cfg.openpi.action_horizon=cfg.openpi.action_chunk=100
    cfg.num_action_chunks=100
    net=get_model(cfg)
    install(net)
    load_policy_prompts(net,weight)
    net.to('cuda').requires_grad_(False).eval()
    print('ready',torch.cuda.get_device_name(),net.action_in_proj.weight.dtype)
    def device(x):
        if isinstance(x,dict):return {k:device(v)for k,v in x.items()}
        if isinstance(x,torch.Tensor):return x.to('cuda')
        return x
    report=[]
    with torch.inference_mode():
        cases=list(make_cases(not multi))
        if multi:
            cases=[r for name in ['fast','careful','lift_high']for r in [next(x for x in cases if x[0]['style']==name)]]
        for row,t,j,arm,rgb,q,y in cases:
            style=row['style']
            x=dict(main_images=torch.from_numpy(rgb[0:1]).repeat(16,1,1,1),
                wrist_images=torch.from_numpy(rgb[None,1:]).repeat(16,1,1,1,1),
                states=torch.from_numpy(q[None]).repeat(16,1),
                task_descriptions=['Style: '+style+'. '+row['text']]*16,extra_view_images=None)
            if multi:
                pool=[a for a in make_cases(False)if a[0]['style']==style][8:16]
                assert len(pool)==8
                x.update(main_images=torch.from_numpy(np.stack([a[4][0]for a in pool]*2)),
                         wrist_images=torch.from_numpy(np.stack([a[4][1:]for a in pool]*2)),
                         states=torch.from_numpy(np.stack([a[5]for a in pool]*2)),
                         task_descriptions=['Style: '+style+'. '+a[0]['text']for a in pool]*2)
            obs=Observation.from_dict(device(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False))))
            noise=torch.randn((16,100,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32).cuda()
            for point in (False,True):
                goal=np.zeros((16,100,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool,device='cuda')
                if point:
                    goal[:,j,arm]=y[j,arm];bits[:,j,arm]=True
                if multi and point:
                    bits.zero_()
                    goal.fill(0)
                    for a,(_,_,slot,limb,_,_,truth) in enumerate(pool*2):
                        bits[a,slot,limb]=True
                        goal[a,slot,limb]=truth[slot,limb]
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32,device='cuda')
                widths=(16,12,10,9,12,16) if multi else (16,4,8,12,16)
                active=8 if multi else 1
                for b in widths:
                    o=cut(obs,b)
                    ms=[]
                    for it in range(5):
                        torch.cuda.synchronize()
                        t0=time.perf_counter()
                        out=once(net,o,noise[:b],target[:b],bits[:b])
                        torch.cuda.synchronize()
                        ms.append((time.perf_counter()-t0)*1000)
                    if len(report)%len(widths)==0:
                        ref=out.clone()
                    delta=(ref[:active]-out[:active]).abs()
                    assert torch.isfinite(delta).all()
                    m=dict(style=style,point=point,width=b,ms=round(statistics.median(ms[1:]),3),
                        same32=bool(torch.equal(out[:active],ref[:active])),diff14=int(torch.count_nonzero(delta[:,:,:14])),
                        max14=float(delta[:,:,:14].max()))
                    report.append(m)
                    print(m)
    assert len(report)==6*len(widths)
    (M/'round179'/('width_multi179.json' if multi else 'width179.json')).write_text(json.dumps(report,allow_nan=False))
if __name__=='__main__':run(Path(sys.argv[1]),'--multi' in sys.argv)
