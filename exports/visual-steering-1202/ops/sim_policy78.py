"""Paired H50/M10 on CPU using the frozen policy and fixed noise per timestep."""
import os,sys,json,time
from pathlib import Path
import numpy as np
from size_runtime import EVALUATION,setting
import torch
from omegaconf import OmegaConf
def load(p):return json.loads(p.read_bytes())
@torch.inference_mode()
def main(root,mode):
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    repo=Path(setting('--pi05-rlinf-repo'))
    sys.path.insert(0,str(repo))
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    out=root/'accel78'
    f=root/'accel67/all-eyes'
    def drawer():
        source=EVALUATION/'cabinet-base-cabinet-train-origin192-v1/formal/A/seed-53'
        init=load(source/'initial.json')
        spec=OmegaConf.load(repo/'examples/embodiment/config/model/pi0_5.yaml')
        spec.model_path=init['checkpoint']
        spec.action_dim=14;spec.num_action_chunks=50;spec.num_steps=10
        spec.openpi.config_name='pi05_sidney_robotwin'
        spec.openpi.num_images_in_input=3
        spec.openpi.action_chunk=50
        spec.openpi.num_steps=10
        spec.openpi.noise_level=.3
        spec.openpi.train_expert_only=True
        chunks=[json.loads(l)for l in (source/'chunks.jsonl').read_bytes().splitlines()][1:6]
        states=[]
        for t in chunks:
            with np.load(source/f"input-{t['start']:04d}.npz")as x:states.append(x['state'])
        prompts=[init['goal']]*len(chunks)
        noise=np.stack([np.random.default_rng(t['noise_seed']).standard_normal((50,32),dtype=np.float32)for t in chunks])
        assert [t['start']for t in chunks]==[50,100,150,200,250]
        return spec,prompts,np.stack(states),noise
    spec,prompts,states,noise=drawer()
    print('loading',torch.__version__,flush=True)
    net=get_model(spec).eval().requires_grad_(False)
    def predict(head,wrists):
        inputs=dict(main_images=torch.from_numpy(head.copy()),wrist_images=torch.from_numpy(wrists.copy()),
            states=torch.from_numpy(states.copy()),task_descriptions=list(prompts),extra_view_images=None)
        obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
        out=net.sample_actions(obs,noise=torch.from_numpy(noise.copy()),mode='eval',compute_values=False)
        a=net.output_transform({'actions':out['actions'],'state':obs.state})['actions']
        v=a.detach().cpu().float().numpy()
        assert v.shape==(5,50,14)and np.isfinite(v).all()
        return v
    print('loaded',flush=True)
    d=dict(np.load(f/'compact.npz'))
    head=d['head_native'][1:];wrists=np.stack([d[k+'_native'][1:]for k in ('left','right')],axis=1)
    start=time.monotonic()
    ref=predict(head,wrists)
    print('native',time.monotonic()-start,flush=True)
    trials=dict(repeat=(head,wrists),service=(d['head_service'][1:],wrists),old=(d['head_raw'][1:],wrists))
    if mode!='base':
        variants=dict(np.load(out/(mode+'.npz' if mode in ('material','object') else 'composed.npz')))
        for key,x in variants.items():
            if key.startswith('head_'):trials[key]=(x,wrists)
        for key,x in variants.items():
            if key.startswith('arms_'):
                if mode=='material':
                    for i in range(2):
                        part=wrists.copy();part[:,i]=x[:,i]
                        trials['single_'+str(i)]=(head,part)
                trials[key]=(head,x)
                trials['all_'+key[5:]]=(variants['head_shadow'],x)
    if mode=='object':
        for key in ['repeat','service','old']:
            del trials[key]
    record={}
    for name,(h,w)in trials.items():
        t=time.monotonic()
        a=predict(h,w)
        diff=a-ref
        rms=np.degrees(np.sqrt(np.mean(diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,(1,2))))
        record[name]=dict(deg=rms.tolist(),overall=float(np.sqrt(np.mean(rms**2))),
                          jaws=float(abs(diff[:,:,[6,13]]).mean()),seconds=time.monotonic()-t)
        print(name,record[name],flush=True)
        (out/f'drawer-{mode}.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
