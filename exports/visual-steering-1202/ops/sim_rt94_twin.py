"""CPU control versus complete, head-only and wrist-only synthetic views on the same drawer calls."""
import json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from size_runtime import setting
from sim_closed86 import task_model,reference_data,noise,error
from sim_live79 import ROOT
from size_prompts import resolve_policy,load_policy_prompts
from sim_cpu79 import save

@torch.inference_mode()
def run(dest,rank,parts,lighting=False):
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    repo=Path(setting('--pi05-rlinf-repo'))
    sys.path.insert(0,str(repo))
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    base,prompts=resolve_policy(task_model())
    cfg=OmegaConf.load(repo/'examples/embodiment/config/model/pi0_5.yaml')
    cfg.model_path=str(base)
    cfg.action_dim=14
    cfg.num_action_chunks=cfg.openpi.action_chunk=50
    cfg.num_steps=cfg.openpi.num_steps=10
    cfg.openpi.config_name='pi05_sidney_robotwin'
    cfg.openpi.num_images_in_input=3
    cfg.openpi.noise_level=.3
    cfg.openpi.train_expert_only=True
    data=reference_data()
    frames={}
    jobs=[]
    for (seed,j),item in data.items():
        if not j:continue
        if seed not in frames:
            with np.load(ROOT/f'bake86/{seed}.npz')as f:frames[seed]=f['predicted']
        jobs.append((seed,j,item,frames[seed][j]))
    assert len(jobs)==74
    print('loading',len(jobs))
    net=load_policy_prompts(get_model(cfg),prompts).eval().requires_grad_(False)
    print('task prompt loaded',prompts.name)
    for k in range(rank*16,len(jobs),16*parts):
        start=time.perf_counter()
        group=jobs[k:k+16]
        n=len(group)
        group=group+[group[-1]]*(16-n)
        states=np.stack([r['state']for _,_,r,_ in group])
        prompts=[r['label']for _,_,r,_ in group]
        z=np.stack([np.random.default_rng(noise(seed,j*50)).standard_normal((50,32),dtype=np.float32)for seed,j,_,_ in group])
        native=np.stack([r['rgb']for _,_,r,_ in group])
        full=np.stack([x for _,_,_,x in group])
        def predict(images):
            inputs=dict(main_images=torch.from_numpy(images[:,0].copy()),wrist_images=torch.from_numpy(images[:,1:].copy()),
                        states=torch.from_numpy(states.copy()),task_descriptions=list(prompts),extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
            out=net.sample_actions(obs,noise=torch.from_numpy(z.copy()),mode='eval',compute_values=False)
            a=net.output_transform({'actions':out['actions'],'state':obs.state})['actions'].float().cpu().numpy()
            assert a.shape==(16,50,14) and np.isfinite(a).all()
            return a
        mixed=full.copy()
        mixed[:,1:]=native[:,1:]
        other=full.copy()
        other[:,0]=native[:,0]
        rows=[dict(seed=seed,step=j*50)for seed,j,_,_ in group[:n]]
        ref=predict(native)
        for i,r in enumerate(rows):r['control']=error(ref[i],group[i][2]['action'])
        trials=[('full',full),('head',mixed),('wrists',other)]
        if lighting:
            from PIL import Image
            def half(x):
                assert x.shape==(16,3,240,320,3)
                def coarse(rgb):
                    thumb=Image.fromarray(rgb).resize((160,120),Image.Resampling.BOX)
                    return np.asarray(thumb.resize((320,240),Image.Resampling.BILINEAR))
                return np.stack([coarse(v)for v in x.reshape(-1,240,320,3)]).reshape(x.shape)
            low=half(native)
            hybrid=(low.astype(np.int16)+full-half(full)).clip(0,255).astype(np.uint8)
            trials=[('low',low),('mixed',hybrid)]
        for label,pic in trials:
            act=predict(pic)
            for i,r in enumerate(rows):r[label]=error(act[i],ref[i])
            pattern='hybrid' if lighting else 'pair'
            save(dest/f'{pattern}-{k}.json',rows)
            print(k,label,round(time.perf_counter()-start,2),round(float(np.mean([r[label]['degrees']for r in rows])),3))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]==['hybrid'])
