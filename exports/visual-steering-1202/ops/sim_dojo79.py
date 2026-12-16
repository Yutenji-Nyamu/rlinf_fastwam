"""All 52 Dojo observations. Separate sampling, camera coverage and image-size effects at frozen FP32."""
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
    out=root
    root=out.parents[1]
    out.mkdir()
    folder=root/'accel61/policy3/0/case/worker'
    spec=OmegaConf.load(formal/'config/formal.yaml').actor.model
    from PIL import Image
    native,wrists,states,prompts,alt,prior,noise=[],[],[],[],[],[],[]
    cases=[(tick,i)for tick in range(50,651,50)for i in range(4)]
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
        t=time.monotonic()
        inputs=dict(main_images=torch.from_numpy(head.copy()),wrist_images=torch.from_numpy(wrists.copy()),
            states=torch.from_numpy(states.copy()),task_descriptions=list(prompts),extra_view_images=None)
        obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
        out=net.sample_actions(obs,noise=torch.from_numpy(noise.copy()),mode='eval',compute_values=False)
        a=net.output_transform({'actions':out['actions'],'state':obs.state})['actions']
        v=a.detach().cpu().float().numpy()
        assert v.shape==(len(cases),50,14)and np.isfinite(v).all()
        print('seconds',time.monotonic()-t,flush=True)
        return v
    print('loaded',flush=True)
    def small(x,point=False):
        if point:return np.ascontiguousarray(x[...,::2,::2,:])
        return np.stack([np.asarray(Image.fromarray(f).resize((320,240),Image.Resampling.BOX))
                 for f in x.reshape(-1,480,640,3)]).reshape(*x.shape[:-3],240,320,3)
    def up(x):
        return np.stack([np.asarray(Image.fromarray(f).resize((640,480),Image.Resampling.BILINEAR))
                 for f in x.reshape(-1,240,320,3)]).reshape(*x.shape[:-3],480,640,3)
    ref=predict(head,wrists)
    small_h,small_w=small(head),small(wrists)
    h,w=up(small_h),up(small_w)
    results={'cases':cases,'results':{}}
    experiments=[('repeat',head,wrists),('head',h,wrists),('wrists',head,w),('all',h,w),
        ('direct',small_h,small_w),('sparse',small(head,True),small(wrists,True)),
        ('hybrid',np.clip(alt.astype(np.float32)+h-up(small(alt)),0,255).astype('uint8'),wrists),
        ('synthetic',alt,wrists)]
    for key,u,v in experiments:
        d=predict(u,v)-ref
        e=np.degrees(np.sqrt(np.mean(d[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,(1,2))))
        results['results'][key]=dict(deg=e.tolist(),grip=np.max(abs(d[:,:,[6,13]]),(1,2)).tolist())
        print(key, float(np.median(e)),float(e.max()),int((e>10).sum()),flush=True)
        (out/'results.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':main(Path(sys.argv[1]),'all')
