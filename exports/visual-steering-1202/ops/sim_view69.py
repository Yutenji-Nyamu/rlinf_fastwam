"""Localize policy sensitivity using paired, saved Dojo observations. No physics or training."""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model


@torch.inference_mode()
def main(formal,root,folder):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)

    def predict(head, wrists, state, prompts, key, paired=True):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        if len(prompts)==8 and paired:z[4:]=z[:4]
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()



    from pathlib import Path
    a=root.parent/'accel60'
    p=root.parent/'accel65'
    def get(src,idx,extra=""):
        w=src/str(idx)/'case/worker'
        meta=json.loads((w/('measurement'+extra+'.json')).read_bytes())
        with np.load(w/('observations'+extra+'.npz'))as f:
            return dict(ids=meta['ids'],text=meta['prompts'],h=f['0_main_images'],w=f['0_wrist_images'],s=f['0_states'])
    def deg(x):
        return np.degrees(np.sqrt(np.mean(x[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,axis=(1,2)))).tolist()
    def mae(x,y):
        return np.mean(abs(x.astype('f')-y),axis=(-3,-2,-1)).tolist()
    def call(x,offset=0,key=None):
        part=slice(offset,offset+8)
        return predict(x['h'][part],x['w'][part],x['s'][part],x['text'][part],x['ids'][offset] if key is None else key,False)
    def check(x,y,b):
        assert x['ids']==y['ids'] and x['text']==y['text']
        part=slice(b,b+8)
        return dict(head=mae(x['h'][part],y['h'][part]),wrist=mae(x['w'][part],y['w'][part]),
                    state=float(np.max(abs(x['s'][part]-y['s'][part]))))
    # Compare input branches at fixed denoising states; measure commanded angles before and after wrapping.
    def describe(x,y):
        diff=x-y
        joints=diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
        return dict(rms=deg(diff),wrapped=deg((diff+np.pi)%(2*np.pi)-np.pi),
                    perjoint=np.degrees(np.sqrt((joints*joints).mean(axis=(0,1)))).tolist(),
                    gripper=np.abs(diff[:,:,[6,13]]).mean(axis=(0,1)).tolist(),
                    start=np.degrees(np.sqrt((joints[:,:5]**2).mean())).item(),
                    end=np.degrees(np.sqrt((joints[:,-5:]**2).mean())).item(),
                    ref_range=[float(y.min()),float(y.max())],test_range=[float(x.min()),float(x.max())])
    old=root.parent/'accel67'
    for tick in (600,550):
        d=dict(np.load(folder/f'input{tick}.npz'))
        native=d['main'][7]
        synth=np.load(p/f'filtered-uv-{tick}.npy')
        def act(im):
            return predict(np.repeat(im[None],8,axis=0),np.repeat(d['wrists'][7:8],8,axis=0),
                           np.repeat(d['state'][7:8],8,axis=0),[d['labels'][7].item()]*8,tick,False)
        ref=act(native)
        parts=np.load(old/f'parts{tick}.npz')
        variants=dict(full=synth)
        import cv2
        # Separate low-frequency lighting from high-frequency edges at fixed states.
        delta=synth.astype('f')-native
        for w in [2,12,48]:
            lo=cv2.GaussianBlur(delta,(0,0),w)
            variants['low'+str(w)]=np.clip(np.rint(native+lo),0,255).astype('uint8')
            variants['high'+str(w)]=np.clip(np.rint(synth-lo),0,255).astype('uint8')
        for limit in (4,16,48,96):
            variants['small'+str(limit)]=np.where((np.abs(delta).max(2)<=limit)[...,None],synth,native)
        # Remove visible wrist and old footprint using ground-truth controls only.
        x={name:describe(act(im),ref) for name,im in variants.items()}
        ref2=act(native)
        x['repeat']=describe(ref2,ref)
        (root/f'policy{tick}.json').write_text(json.dumps(x))
    for key in ('DE','DG'):
        report=[]
        for i in range(7 if key=='DE' else 6):
            x=get(old/key,i); y=get(a/key/'repeat',i%(2 if key=='DE' else 4))
            for b in range(0,len(x['ids']),8):
                drift=check(x,y,b)
                ref=call(y,b)
                report.append(dict(i=i,b=b,drift=drift,views=describe(call(dict(x,s=y['s']),b),ref),
                                   only_state=describe(call(dict(y,s=x['s']),b),ref)))
        (root/f'{key}-fixed.json').write_text(json.dumps(report))
if __name__=='__main__':
    d=Path(sys.argv[2])
    main(Path(sys.argv[1]),d,d.parent/'accel61/policy3/0/case/worker')
