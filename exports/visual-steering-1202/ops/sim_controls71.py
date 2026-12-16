"""Perturb only native head input, using the exact saved wrist, state and Gaussian sample."""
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

    p=root.parent/'accel65'
    def deg(x):
        return np.degrees(np.sqrt(np.mean(x[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,axis=(1,2)))).tolist()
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

        # Edge-replicated translations avoid contamination by wraparound borders.
        y,x=np.indices(native.shape[:2])
        f=native.astype(np.float32)
        imgs={'native':native,'full':synth}
        for offset in (-1,1):
            imgs['dx'+str(offset)]=native[y,np.clip(x+offset,0,f.shape[1]-1)]
            imgs['dy'+str(offset)]=native[np.clip(y+offset,0,f.shape[0]-1),x]
        for bias in [-4,-1,1,4]:
            imgs['bias'+str(bias)]=np.uint8(np.clip(f+bias,0,255))
        delta=synth.astype(np.float32)-f
        for i,name in enumerate(('r','g','b')):
            im=native.copy()
            im[:,:,i]=synth[:,:,i]
            imgs[name]=im
        imgs['luminance']=np.uint8(np.clip(np.rint(f+(delta @ np.array([.299,.587,.114]))[:,:,None]),0,255))
        imgs['chroma']=np.uint8(np.clip(np.rint(synth-(delta @ np.array([.299,.587,.114]))[:,:,None]),0,255))
        report={}
        for name,im in imgs.items():
            report[name]=dict(mae=float(abs(im.astype('f')-f).mean()),**describe(act(np.ascontiguousarray(im)),ref))
        (root/f'controls-{tick}.json').write_text(json.dumps(report))
        print(tick, {k:round(float(np.median(v['rms'])),3)for k,v in report.items()},flush=True)

if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
