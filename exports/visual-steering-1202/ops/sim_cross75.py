"""Causal comparison for the same saved Dojo state. Only head type changes within each pair."""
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

    records={t:dict(np.load(folder/f'input{t}.npz')) for t in (550,600)}
    assert np.array_equal(records[550]['physics7'][:5],records[600]['physics7'][:5])
    result={}
    for h in (550,600):
        variants=dict(native=records[h]['main'][7],old=np.load(p/f'filtered-uv-{h}.npy'),
                      stable=np.load(root/f'plate-{h}.npy'))
        for w in (550,600):
            for r in (550,600):
                name=f'head{h}-wrist{w}-state{r}'
                def run(im):
                    return predict(np.repeat(im[None],8,axis=0),np.repeat(records[w]['wrists'][7:8],8,axis=0),
                           np.repeat(records[r]['state'][7:8],8,axis=0),[records[r]['labels'][7].item()]*8,600,False)
                ref=run(variants['native'])
                result[name]={}
                for key,im in variants.items():
                    delta=run(im)-ref
                    angles=deg(delta)
                    result[name][key]=dict(median=float(np.median(angles)),over10=sum(x>10 for x in angles),
                                            max=max(angles),degrees=angles)
                (root/'cross.json').write_text(json.dumps(result,indent=2))
                print(name,{k:v['median']for k,v in result[name].items()},flush=True)

if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
