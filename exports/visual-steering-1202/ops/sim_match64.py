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
    for tick in range(50,700,50):
        if not (folder/f'act{tick}.npy').exists():break
        if (folder/f'input{tick}.npz').exists():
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
            replay=run(mixed)
            row=dict(step=tick,replay_max=float(abs(replay-orig).max()),original=deg(replay))
            with np.load(root/'table'/f'views{tick}.npz') as views:
                for k in ['shadow','stable','board']:row[k]=deg(run(views[k]))
            edge=np.stack([obj.variants(mixed[j],data[f'physics{j+4}'])['edge'] for j,obj in enumerate(models)])
            row['edge']=deg(run(edge))
            if tick in (50,200,350,650):
                for j,im in enumerate(edge):
                    cv2.imwrite(str(root/'table'/f'edge{tick}-{j}.jpg'),im[:,:,::-1],[1,95])
            rows.append(row)
            print(json.dumps(row),flush=True)
    out={k:float(np.mean([r[k] for r in rows])) for k in ['shadow','stable','board','edge','original']}
    (root/'table/actions.json').write_text(json.dumps(rows))
    winner=min(['shadow','stable','board','edge'],key=out.get)
    (root/'pick.tmp').write_text(json.dumps(dict(means=out,choice=winner)))
    (root/'pick.tmp').replace(root/'choice.json')
if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
