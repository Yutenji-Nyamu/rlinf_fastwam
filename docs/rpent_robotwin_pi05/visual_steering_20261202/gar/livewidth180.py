"""Give the real H100 model one numeric opening target. Keep the recorded seed and all other inputs."""
import os,sys,json,dataclasses,time,statistics
from pathlib import Path
import numpy as np
from release179 import case
M=Path(__file__).resolve().parent
def run(checkpoint):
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
    base=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    cfg=OmegaConf.load(policy.B/'rlinf/examples/embodiment/config/model/pi0_5.yaml')
    cfg.model_path=base.model_path
    cfg.action_dim=14
    cfg.num_steps=10
    cfg.openpi.config_name='pi05_sidney_robotwin'
    cfg.openpi.num_images_in_input=3
    cfg.openpi.num_steps=10
    cfg.openpi.noise_level=0.3
    cfg.openpi.train_expert_only=True
    torch.backends.cuda.enable_cudnn_sdp(False)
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
        out=M/'round180'
        for r in json.loads((M/'round179/release179.json').read_bytes()):
            seed=r['seed'];root=case(seed)
            chunk=next(x for x in map(json.loads,(root/'chunks.jsonl').read_text().splitlines())if x['start']<=r['cut']<x['end'])
            assert chunk['start']==200 and not chunk['gar']['goals']
            with np.load(root/'input-0200.npz')as a:
                rgb=a['head'];wrists=a['wrists'];q=a['state'];original=a['actions']
            from cabinet_policy73 import padded
            x=dict(main_images=torch.from_numpy(rgb[None]),wrist_images=torch.from_numpy(wrists[None]),
                states=torch.from_numpy(q[None]),task_descriptions=['Style: fast. '+chunk['instruction']],extra_view_images=None)
            noise=torch.randn((100,32),generator=torch.Generator(device='cuda:0').manual_seed(int(chunk['noise_seed'])),dtype=torch.float32,device='cuda:0')
            xx,noise=padded(device(x),noise[None])
            obs=Observation.from_dict(device(net.precision_processor(net.input_transform(net.obs_processor(xx),transpose=False))))
            at=r['cut']-chunk['start']
            def plan(point):
                goal=np.zeros((16,100,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool,device='cuda')
                if point:
                    goal[:,at,6]=1.
                    bits[:,at,6]=True
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32,device='cuda')
                widths=[16,12,8,4] if len(report)<10 else [16,12]
                outs={}
                ms={}
                for b in widths:
                    inp=cut(obs,b)
                    torch.cuda.synchronize()
                    t0=time.perf_counter()
                    ret=once(net,inp,noise[:b],target[:b],bits[:b])
                    torch.cuda.synchronize()
                    ms[b]=(time.perf_counter()-t0)*1000
                    outs[b]=ret
                ref=outs[16]
                y=net.output_transform({'actions':ref.clone(),'state':obs.state})['actions'][0].float().cpu().numpy()[:100,:14]
                r=dict(seed=seed,goal=point,ms=ms,match={b:torch.equal(v[0],ref[0])for b,v in outs.items()},
                       diff={b:float((v[0]-ref[0]).abs().max())for b,v in outs.items()},err=None if point else float(abs(y-original).max()))
                print(r,flush=True)
                report.append(r)
            plan(False)
            plan(True)
        (out/'livewidth180.json').write_text(json.dumps(report))
if __name__=='__main__':run(Path(sys.argv[1]))
