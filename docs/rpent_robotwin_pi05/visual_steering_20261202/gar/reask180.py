"""Give the real H100 model one numeric opening target. Keep the recorded seed and all other inputs."""
import os,sys,json,dataclasses,time,statistics
from pathlib import Path
import numpy as np
from release179 import H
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
        out=M/'round180/reask';out.mkdir(exist_ok=True)
        index={(x['style']):x['label']for x in json.loads((H/'matrix175.json').read_bytes())['records'] if '-90000-' in x['label']}
        for r in json.loads((M/'round180/track180.json').read_bytes()):
            if not r['rescued']:continue
            seed=r['seed'];style=r['style'];root=H/'rollouts'/index[style]/'formal/A'/('seed-'+str(seed))
            r['cut']=r['t']
            reaction=next(x for x in map(json.loads,(root/'reaction.jsonl').read_text().splitlines())if x['start']==r['cut'])
            chunk=next(x for x in map(json.loads,(root/'chunks.jsonl').read_text().splitlines())if x['start']<=r['cut']<x['end'])
            assert chunk['start']==200
            with np.load(root/'input-0200.npz')as a:
                rgb=a['head'];wrists=a['wrists'];q=a['state'];original=a['actions']
            if (root/'proposal-0200.npy').exists():original=np.load(root/'proposal-0200.npy')
            from cabinet_policy73 import padded
            x=dict(main_images=torch.from_numpy(rgb[None]),wrist_images=torch.from_numpy(wrists[None]),
                states=torch.from_numpy(q[None]),task_descriptions=['Style: '+style+'. '+chunk['instruction']],extra_view_images=None)
            noise=torch.randn((100,32),generator=torch.Generator(device='cuda:0').manual_seed(int(reaction['noise'])),dtype=torch.float32,device='cuda:0')
            xx,noise=padded(device(x),noise[None])
            obs=Observation.from_dict(device(net.precision_processor(net.input_transform(net.obs_processor(xx),transpose=False))))
            at=int(np.flatnonzero(original[:,6]>.2)[0])
            def plan(point):
                goal=np.zeros((16,100,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool,device='cuda')
                if point:
                    goal[:,at,6]=1.
                    bits[:,at,6]=True
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32,device='cuda')
                a=once(net,obs,noise,target,bits)
                return net.output_transform({'actions':a.clone(),'state':obs.state})['actions'][0].float().cpu().numpy()[:100,:14]
            baseline=plan(False)
            guided=plan(True)
            err=float(np.max(abs(baseline-original)))
            np.savez_compressed(out/f'pred-{style}-{seed}.npz',baseline=baseline,guided=guided)
            row=dict(seed=seed,style=style,slot=at+1,max_error=err,prior=float(original[at,6]),no_goal=float(baseline[at,6]),
                guided=float(guided[at,6]),peak=float(guided[:,6].max()),above=bool((guided[:,6]>.8).any()))
            print(row,flush=True)
            report.append(row)
        (out/'guidance180.json').write_text(json.dumps(report))
        assert len(report)==17 and max(r['max_error'] for r in report)<1e-5
if __name__=='__main__':run(Path(sys.argv[1]))
