"""CPU shape probe with real observations and weights. Run from project's worker environment.
Pass deployment review directory and a 50-step GAR checkpoint. No optimizer or simulator.
"""
from pathlib import Path
import os, json, sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np


def run(review, checkpoint):
    sys.path[:0]=[str(review),str(review.parent/'eval155ext')]
    import response159 as ref
    import torch
    from openpi.models.model import Observation
    from omegaconf import OmegaConf, open_dict
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import resolve_policy, load_policy_prompts
    from visible140 import install, render
    import gar_policy119 as policy
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(150)
    os.environ['GAR_BUDGET']='4'
    norm=policy.configure(checkpoint)
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    with open_dict(cfg.openpi):
        cfg.openpi.action_horizon=100
        cfg.openpi.action_chunk=100
    cfg.num_action_chunks=100
    net=get_model(cfg)
    assert net.config.action_horizon==net.config.action_chunk==100
    install(net)
    net.to('cpu').requires_grad_(False).eval()
    selected={'340-carry','104-grasp','53-place','1242-retreat'}
    records=[r for r in ref.cases() if r[0] in selected]
    out={}
    with torch.inference_mode():
        for mode in ['multitask','gar50_at_100k']:
            if mode!='multitask':
                load_policy_prompts(net,resolve_policy(checkpoint)[1])
                assert net.gar_mask_proj.weight.count_nonzero().item()
            else:
                assert net.gar_mask_proj.weight.count_nonzero().item()==0
            batch={}
            for name,r,j,arm,rgb,state,paths in records:
                x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                       states=torch.from_numpy(state[None]),task_descriptions=[r['text']],extra_view_images=None)
                obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
                images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
                _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
                def generate(h,level,slot,tail_seed):
                    net.config.__dict__.update(action_horizon=h,action_chunk=h)
                    z=torch.randn((1,50,32),generator=torch.Generator().manual_seed(143))
                    if h==100:
                        tail=torch.randn((1,50,32),generator=torch.Generator().manual_seed(tail_seed))
                        z=torch.cat((z,tail),dim=1)
                    goal=np.zeros((1,h,14),np.float32)
                    bits=torch.zeros(goal.shape,dtype=torch.bool)
                    bits[0,slot,arm]=True
                    goal[0,slot,arm]=paths[level][j,arm]
                    target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                    a=render(net,s,pad,kv,z,target,bits)
                    assert a.shape==(1,h,32)
                    y=net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:,:14].copy()
                    assert y.shape==(h,14) and np.isfinite(y).all()
                    return y
                # Only near targets are time-aligned. Shift by +50 as a wiring probe only.
                x50=generate(50,0,j,0)
                x100=generate(100,0,j,144)
                tuned=generate(100,1,j,144)
                tail=generate(100,0,j,145)
                far0=generate(100,0,j+50,144)
                far1=generate(100,1,j+50,144)
                def mae(x):
                    return float(np.rad2deg(np.abs(x[:50,arm]).mean()))
                def gain(a,b,at):
                    return ref.projection(b[at,arm]-a[at,arm],paths[1][j,arm]-paths[0][j,arm])
                batch[name]=dict(slot=j+1,mean_abs_prefix_change_deg=mae(x100[:50]-x50),
                    mean_abs_tail_noise_effect_deg=mae(tail-x100),near_gain=gain(x100,tuned,j),
                    shifted_test_slot=j+51,shifted_test_gain=gain(far0,far1,j+50))
            out[mode]=batch
    return out


if __name__=='__main__':
    print('REPORT172',json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
