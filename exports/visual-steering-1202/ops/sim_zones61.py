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
    with zipfile.ZipFile(root/'zones.zip','w') as display:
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
            for tag,mask in [('bin',bin_mask),('upper_left',pink),('table',table),('right',right),('bottom',bottom),
                             ('everything_but_upper_left',~pink)]:
                patch=mixed.copy()
                patch[:,mask]=actual[4:,mask]
                result['oracle'][tag]=deg(run(patch))
            # Candidate can read initial RGB only. Clean leaked colour in the empty part of the bin.
            dark=(static.max(-1)<36)&bin_mask
            patch=mixed.copy()
            sel=(patch.min(-1)<126)&dark
            static_rgb=np.broadcast_to(static,patch.shape)
            patch[sel]=static_rgb[sel]
            result['bin_plate']=deg(run(patch))
            # Limit the excess pink highlight to the saturation actually seen at reset.
            toned=patch.copy()
            for i in range(4):
                pix=toned[i].astype(float)
                pred=(pix[:,:,0]>1.8*pix[:,:,1]+20)&(pix[:,:,2]>1.7*pix[:,:,1]+12)&pink
                base=initial[i].astype(float)
                known=(base[:,:,0]>1.8*base[:,:,1]+20)&(base[:,:,2]>1.7*base[:,:,1]+12)
                if known.sum()>100 and pred.sum()>100:
                    cap=np.percentile(base[known],90,axis=0)
                    toned[i,pred]=np.minimum(pix[pred],cap)
            result['bin_tone']=deg(run(toned))
            rows.append(result)
            for tag,image in [('head',actual[6]),('rt',mixed[2]),('toned',toned[2]),('first',initial[2])]:
                buf=io.BytesIO()
                Image.fromarray(image).save(buf,'JPEG',quality=96)
                display.writestr(f'{tick}-{tag}.jpg',buf.getvalue())
            (root/'zones.json').write_text(json.dumps(rows,indent=2))
            print(tick, result['original'],flush=True)

if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root/'policy3/0/case/worker')
