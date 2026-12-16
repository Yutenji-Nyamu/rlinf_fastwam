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

        import cv2
        z=dict(np.load(old/f'zone{tick}.npz'))
        f=native.astype('f')
        delta=synth.astype('f')-f
        l=(delta @ np.array([.299,.587,.114],dtype='f'))[...,None]
        def clip(x):return np.rint(x).clip(0,255).astype('uint8')
        report={}
        def test(name,im):
            info=describe(act(im),ref)
            report[name]=dict(rms=info['rms'],wrapped=info['wrapped'],perjoint=info['perjoint'],
                  mae=float(abs(im.astype('f')-f).mean()),changed=int(np.count_nonzero(np.any(im!=native,axis=-1))))
        test('repeat',native)
        test('full',synth)
        test('light',clip(f+l))
        masks={k:z[k] for k in ('robot0','robot1','dustbin','bottles','foreground','edge')}
        masks['arms']=z['robot0']|z['robot1']
        for width in (2,6,15):
            kernel=np.ones((width*2+1,)*2,np.uint8)
            fg=z['foreground'].astype('uint8')
            masks[f'edge{width}']=cv2.morphologyEx(fg,cv2.MORPH_GRADIENT,kernel)>0
        for name,m in masks.items():
            v=l*m[...,None]
            test('only_'+name,clip(f+v))
            test('except_'+name,clip(f+l-v))
            test('fix_light_'+name,clip(f+delta-v))
        for sigma in (1,3,8,20,50):
            smooth=cv2.GaussianBlur(l[:,:,0],(0,0),sigma)[...,None]
            test(f'broad{sigma}',clip(f+smooth))
            test(f'detail{sigma}',clip(f+l-smooth))
            test(f'fix_broad{sigma}',clip(f+delta-smooth))
            test(f'fix_detail{sigma}',clip(f+delta-l+smooth))
        (root/f'probe-{tick}.json').write_text(json.dumps(report))
        print(tick, {k:round(float(np.median(v['rms'])),3)for k,v in report.items()},flush=True)

    # Isolate noise sensitivity from variation across 8 synchronized copies.
    report=[]
    for i in range(6):
        w=old/'DG'/str(i)/'case/worker'
        meta=json.loads((w/'measurement.json').read_bytes())
        data=dict(np.load(w/'observations.npz'))
        for j in (0,8):
            ids=meta['ids'][j:j+8]
            assert len(set(ids))==1
            h,wrist,state,pose=[data['0_'+k][j:j+8]for k in ('main_images','wrist_images','states','poses')]
            def run(q):
                return predict(np.repeat(h[q:q+1],8,0),np.repeat(wrist[q:q+1],8,0),np.repeat(state[:1],8,0),
                        [meta['prompts'][j]]*8,int(ids[0]),False)
            base=run(0)
            report.append(dict(process=i,layout=int(ids[0]),pose_mm=float(np.ptp(pose[...,:3],axis=0).max()*1000),
                   state=float(np.ptp(state,axis=0).max()),head_mae=float(abs(h[1:].astype('f')-h[0]).mean()),
                   wrist_mae=float(abs(wrist[1:].astype('f')-wrist[0]).mean()),
                   rms=[deg(run(q)-base)for q in range(8)]))
            (root/'copies.json').write_text(json.dumps(report))

if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
