"""Paired H50/M10 on CPU using the frozen policy and fixed noise per timestep."""
import os,sys,json,time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
def load(p):return json.loads(p.read_bytes())
@torch.inference_mode()
def main(root,mode):
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    repo=Path(load(formal/'plan.json')['training_source'])
    sys.path.insert(0,str(repo))
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    out=root/'accel78'
    folder=root/'accel61/policy3/0/case/worker'
    spec=OmegaConf.load(formal/'config/formal.yaml').actor.model
    from PIL import Image
    native,wrists,states,prompts,alt,prior,noise=[],[],[],[],[],[],[]
    cases=[(50,2),(100,0),(200,3),(300,1),(600,3)]
    if mode=='holdout':
        cases += [(tick,i) for tick in (150,350,450) for i in range(4)]
    for tick,i in cases:
        row=i+4
        z=np.random.default_rng([20261130,tick,0]).standard_normal((8,50,32),dtype=np.float32)
        with np.load(folder/f'input{tick}.npz')as obs,np.load(folder/f'input{tick-50}.npz')as before:
            native.append(obs['main'][row])
            prior.append(before['main'][row])
            wrists.append(obs['wrists'][row])
            states.append(obs['state'][row])
            prompts.append(obs['labels'][row].item())
            alt.append(np.load(folder/f'candidate{tick}.npy')[i])
            noise.append(z[i])
    head,wrists,states,alt,prior,noise=map(np.stack,[native,wrists,states,alt,prior,noise])
    print(head.shape,wrists.shape,alt.shape,head.dtype,states.shape,flush=True)
    assert head.shape==alt.shape
    print('loading',torch.__version__,flush=True)
    net=get_model(spec).eval().requires_grad_(False)
    def predict(head,wrists):
        inputs=dict(main_images=torch.from_numpy(head.copy()),wrist_images=torch.from_numpy(wrists.copy()),
            states=torch.from_numpy(states.copy()),task_descriptions=list(prompts),extra_view_images=None)
        obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
        out=net.sample_actions(obs,noise=torch.from_numpy(noise.copy()),mode='eval',compute_values=False)
        a=net.output_transform({'actions':out['actions'],'state':obs.state})['actions']
        v=a.detach().cpu().float().numpy()
        assert v.shape==(len(cases),50,14)and np.isfinite(v).all()
        return v
    print('loaded',flush=True)
    ref=predict(head,wrists)
    def coarse(inp,factor):
        arr=inp.transpose(0,2,3,1)if inp.shape[1]==3 else inp
        h,w=arr.shape[1:3]
        out=np.stack([np.asarray(Image.fromarray(img).resize((w//factor,h//factor),Image.Resampling.BOX).resize((w,h),Image.Resampling.BILINEAR)) for img in arr])
        return out.transpose(0,3,1,2)if inp.shape[1]==3 else out
    trials=dict(repeat=head,archive=alt,prior=prior)
    for f in [2,4,8]:
        low=coarse(head,f)
        trials['native_'+str(f)]=low
        trials['mixed_'+str(f)]=np.clip(alt.astype(np.float32)+low-coarse(alt,f),0,255).astype(np.uint8)
    if mode=='holdout':
        # A sparse color read has no access to the full-resolution filtered neighborhood.
        def nearest(source):
            return np.stack([np.asarray(Image.fromarray(row[::2,::2]).resize((640,480),Image.Resampling.BILINEAR)) for row in source])
        trials={k:trials[k] for k in ('archive','native_2','mixed_2')}
        trials['point_2']=nearest(head)
    records={'cases':cases,'shape':head.shape,'results':{}}
    for name,x in trials.items():
        y=predict(x,wrists)
        diff=y-ref
        e=np.degrees(np.sqrt(np.mean(diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,(1,2))))
        records['results'][name]=dict(deg=e.tolist(),mae=abs(x.astype(float)-head).mean((1,2,3)).tolist())
        print(name,e.tolist(),flush=True)
        (out/f'dojo-{mode}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'coarse')
