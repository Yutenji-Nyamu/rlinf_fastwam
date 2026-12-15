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

    def predict(head, wrists, state, prompts, key):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        if len(prompts)==8:z[4:]=z[:4]
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()


    from PIL import Image
    import io,zipfile
    y,x=np.mgrid[:480,:640]
    bin_mask=(x<120)&(y>=210)&(y<360)
    pink=(x<214)&(y>=17)&(y<205)
    table=(x>=120)&(x<460)&(y>=205)&(y<410)
    right=x>=460
    bottom=(x<460)&(y>=410)
    initial=np.load(folder/'input0.npz')['main'][4:]
    # Other initial layouts give an independent estimate of the static background.
    static=np.median(initial,axis=0)
    rows=[]
    with zipfile.ZipFile(root/'table.zip','w') as display:
        for tick in [50,100,150,200]:
            data=dict(np.load(folder/f'input{tick}.npz'))
            actual=data["main"]
            mixed=np.load(folder/f'candidate{tick}.npy')
            anchor=np.load(folder/f'anchor{tick}.npy')
            orig=np.load(folder/f'act{tick}.npy')
            def run(im):
                head=actual.copy()
                head[4:]=im
                return predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
            def deg(act):
                err=(act-anchor)[4:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
                return np.degrees(np.sqrt(np.mean(err**2,axis=(1,2)))).tolist()
            raw=run(mixed)
            result={'step':tick, 'original':deg(raw),'replay_max':float(abs(raw-orig).max()),
                    'native_pair':deg(np.concatenate([anchor[:4],anchor[:4]])),'oracle':{}}
            from scipy.ndimage import uniform_filter,maximum_filter,gaussian_filter
            first=initial.astype('f')
            now=mixed.astype('f')
            diff=abs(first-now).mean(-1)
            stable=uniform_filter(diff,(1,11,11))<19
            original=first.max(-1)-first.min(-1)
            keep=stable&table&(original>64)
            preserved=np.where(keep[...,None],initial,mixed)
            # Smooth out the imprint of the initial object's shadow on the wooden surface.
            wood=(first[...,0]>first[...,1]*1.08)&(first[...,1]>first[...,2]*1.07)&(first[...,0]<220)
            on_table=(now[...,0]>now[...,1]*1.08)&(now[...,1]>now[...,2]*1.07)&(now[...,0]<220)
            void=maximum_filter((~wood & (diff>32)).astype('f'),(1,37,37))>0
            zone=void&wood&on_table&table
            bg=uniform_filter(now,(1,47,47,1))
            clean=np.where(zone[...,None],np.maximum(now,bg),now).astype('uint8')
            fused=np.where(keep[...,None],initial,clean)
            for name,im in [('keep',preserved),('clean',clean),('both',fused)]:
                result[name]=deg(run(im))
            for tag,mask in [('left',table&(x<315)),('right',table&(x>=315))]:
                result['oracle'][tag]=deg(run(np.where(mask[...,None],actual[4:],mixed)))
            rows.append(result)
            for tag,image in [('head',actual[6]),('rt',mixed[2]),('both',fused[2])]:
                buf=io.BytesIO()
                Image.fromarray(image).save(buf,'JPEG',quality=96)
                display.writestr(f'{tick}-{tag}.jpg',buf.getvalue())
            (root/'table.json').write_text(json.dumps(rows,indent=2))
            print(tick,result['both'],flush=True)

if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root/'policy3/0/case/worker')
