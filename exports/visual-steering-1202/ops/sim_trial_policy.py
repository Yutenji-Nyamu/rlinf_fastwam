"""Use Dojo's formal FP32 policy on frozen inputs. Does not update or write weights."""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model


@torch.inference_mode()
def main(formal, route, folder, mode):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)

    def predict(head, wrists, state, prompts, key):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()

    if mode == "tape":
        # Observations only. Historical reset probes used unrelated tiled actions.
        rows = []
        for layout in (102,106):
            with np.load(folder/f"layout-{layout}.npz",allow_pickle=False) as data:
                prompts = data["task_descriptions"].tolist()
                rows.append(predict(data["head"], data["wrists"], data["state"], prompts, layout))
        actions = np.concatenate(rows)
        assert actions.shape == (16,50,14) and np.isfinite(actions).all()
        np.save(route/"actions.npy",actions)
        return

    def load(case):
        info = json.loads((case/"worker/measurement.json").read_bytes())
        with np.load(case/"worker/observations.npz", allow_pickle=False) as obs:
            return info, {k:v for k,v in obs.items() if k.startswith("0_")}

    ref, x = load(route/"ref")
    groups = [(slice(0,8),102), (slice(8,16),106)] if ref["route"]=="DG" else [(slice(None),0)]
    def predict_fixed(data):
        return np.concatenate([predict(data["0_main_images"][s], data["0_wrist_images"][s],
            x["0_states"][s], ref["prompts"][s], key) for s,key in groups])
    anchor = predict_fixed(x)
    out = {}
    for case in sorted(route.iterdir()):
        if case.name=="ref" or not (case/"worker/measurement.json").is_file():
            continue
        meta, other = load(case)
        assert meta["ids"]==ref["ids"] and meta["prompts"]==ref["prompts"]
        delta = predict_fixed(other)-anchor
        arm = delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
        out[case.name] = dict(arm_rms_degrees=float(np.rad2deg(np.sqrt(np.mean(arm**2)))),
                              jaw_mae=float(np.mean(np.abs(delta[:,:,[6,13]]))))
    (route/"fixed-state-policy.json").write_text(json.dumps(out))


if __name__=="__main__":
    main(*(Path(s) for s in sys.argv[1:4]),sys.argv[4])
