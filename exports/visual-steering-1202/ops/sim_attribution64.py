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


    from sim_ground64 import Table,cv2
    cv2.setNumThreads(1)
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    x=np.load(folder/'input0.npz')
    models=[Table(folder,i,x['main'][i],x['view'][i-4],x[f'physics{i}'],plate)for i in range(4,8)]
    rows=[]
    # Region substitutions are counterfactual attribution only. Never fed to a live rollout.
    for tick in [50,200,300,350,550,600]:
        data=dict(np.load(folder/f'input{tick}.npz'))
        actual=data["main"]
        mixed=np.load(root/'table'/f'views{tick}.npz')['shadow']
        anchor=np.load(folder/f'anchor{tick}.npy')
        masks=[]
        for j,obj in enumerate(models):
            pp=data['physics'+str(j+4)]
            parts=obj.masks(pp)
            bottles=np.maximum.reduce([m for m,h in zip(parts,obj.prim) if '/bottle/' in h])
            arms=np.maximum.reduce([m for m,h in zip(parts,obj.prim) if '/robot' in h])
            bottles=cv2.dilate(bottles,np.ones((15,15),'uint8'))>0
            arms=cv2.dilate(arms,np.ones((13,13),'uint8'))>0
            y,u=np.ogrid[:480,:640]
            bin_edge=(u<154)&(y>100)&(y<390)
            masks.append(np.stack([bottles,arms,bin_edge,(obj.board>0)&~(bottles|arms),bottles|arms]))
        def score(im):
            head=actual.copy()
            head[4:]=im
            act=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
            err=(act-anchor)[4:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
            return np.degrees(np.sqrt(np.mean(err**2,axis=(1,2)))).tolist()
        row=dict(step=tick,shadow=score(mixed))
        for name,mask in zip(['bottles','robot','bin_edge','desk','all_links'],np.stack(masks,axis=1)):
            row[name]=score(np.where(mask[...,None],actual[4:],mixed))
        rows.append(row)
        print(json.dumps(row),flush=True)
    (root/'table/attribution.json').write_text(json.dumps(rows))
if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
