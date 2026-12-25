"""CPU goal density probe with real observations and weights. Run from project's worker environment.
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
    meta=ref.read(review/'dense158/manifest159.json')
    selected=['340-carry','281-carry','53-place','201-carry','144-carry']
    out={}
    with torch.inference_mode():
        load_policy_prompts(net,resolve_policy(checkpoint)[1])
        assert net.gar_mask_proj.weight.count_nonzero().item()
        for name in selected:
            rows={float(r['branch']):r for r in meta if r.get('group')==name}
            if not rows:continue
            r=rows[0]
            paths=[review/'dense158'/rows[i]['key'] for i in (0,1)]
            obs_rgb=[np.load(f/'rgb.npy',mmap_mode='r')for f in paths]
            q=[np.load(f/'q.npy',mmap_mode='r')for f in paths]
            start=r['anchor']
            end=r['goals'][0]
            assert start>=50 and all(y['goals'][0]==end for y in rows.values())
            arm=slice(r['col'],r['col']+6)
            d=(q[1][end,arm]-q[0][end,arm]).astype(float)
            assert np.linalg.norm(d)>1e-6
            out[name]=[]
            for t in [start-50]:
                j=end-t-1
                assert np.array_equal(q[0][t],q[1][t])
                rgb=obs_rgb[0][t].copy()
                same_rgb=np.array_equal(rgb,obs_rgb[1][t])
                state=q[0][t].copy()
                x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                       states=torch.from_numpy(state[None]),task_descriptions=[r['text']],extra_view_images=None)
                obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
                images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
                _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
                z=torch.cat([torch.randn((1,50,32),generator=torch.Generator().manual_seed(v))for v in (143,144)],1)
                for mode,n in [('single',1),('double',2),('real4',4),('real8',8),('line4',4)]:
                    ids=sorted(set(map(int,np.linspace(start,end,n+1).round()[1:])))
                    pred=[]
                    for k in (0,1):
                        goal=np.zeros((1,100,14),np.float32)
                        bits=torch.zeros(goal.shape,dtype=torch.bool)
                        for p in ids:
                            bits[0,p-t-1,arm]=True
                            alpha=(p-start)/(end-start)
                            v=(1-alpha)*q[k][start,arm]+alpha*q[k][end,arm] if mode=='line4' else q[k][p,arm]
                            goal[0,p-t-1,arm]=v
                        target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                        a=render(net,s,pad,kv,z,target,bits)
                        y=net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:,:14].copy()
                        assert y.shape==(100,14) and np.isfinite(y).all()
                        pred.append(y)
                    gain=ref.projection(pred[1][j,arm]-pred[0][j,arm],d)
                    out[name].append(dict(frame=t,mode=mode,slots=[i-t for i in ids],absolute_target=end,slot=j+1,stored_rgb_equal=bool(same_rgb),
                        gap_deg=float(np.rad2deg(abs(d).max())),gain=gain,rmse=float(np.rad2deg(np.mean([(pred[k][j,arm]-q[k][end,arm])**2 for k in (0,1)])**.5)),
                        early_max_deg=float(np.rad2deg(abs(pred[1][:50,arm]-pred[0][:50,arm]).max()))))
    return out


if __name__=='__main__':
    print('REPORT172',json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3])/'checkpoints/global_step_100000'),allow_nan=False))
