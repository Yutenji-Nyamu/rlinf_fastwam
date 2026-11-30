"""Compare predictions on saved fresh/reused scenes, following the formal policy A/B interface."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model

from compare import load


@torch.inference_mode()
def compare_actions(formal, fresh, reuse):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)
    lhs, rhs = load(fresh), load(reuse)
    assert lhs.keys() == rhs.keys() and len(lhs) == 4
    rows = []
    for layout in sorted(lhs):
        with np.load(lhs[layout][1]) as a, np.load(rhs[layout][1]) as b:
            prompts = a["task_descriptions"].tolist()
            assert prompts == b["task_descriptions"].tolist()
            for frame, suffix in enumerate(("", "_after")):
                noise = np.random.default_rng([20261130, layout, frame]).standard_normal((len(prompts),50,32),dtype=np.float32)
                noise = torch.from_numpy(noise).cuda()
                def predict(data, state):
                    inp = dict(main_images=torch.from_numpy(data["head"+suffix]), wrist_images=torch.from_numpy(data["wrists"+suffix]),
                               states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
                    obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(inp),transpose=False)))
                    pred = model.sample_actions(obs,noise=noise,mode="eval",compute_values=False)
                    return model.output_transform({"actions":pred["actions"],"state":obs.state})["actions"].detach().float().cpu().numpy()
                base = predict(a, a["state"+suffix])
                actual = predict(b, b["state"+suffix])
                isolated = actual if np.array_equal(a["state"+suffix],b["state"+suffix]) else predict(b,a["state"+suffix])
                for name, prediction in (("all_inputs",actual),("same_state",isolated)):
                    delta = prediction-base
                    arm = delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
                    rows.append(dict(layout=layout, after_actions=50*frame, comparison=name,
                                     arm_rms_degrees=float(np.rad2deg(np.sqrt(np.mean(arm**2)))),
                                     jaw_mae=float(np.abs(delta[:,:,[6,13]]).mean())))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("formal","fresh","reuse","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(compare_actions(args.formal,args.fresh,args.reuse)))
