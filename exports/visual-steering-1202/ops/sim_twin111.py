"""Paired, CPU policy stress test on 16 archived frames, 3 views on archived drawer observations. No simulation reset."""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
def hybrid(raw, synthetic):
    # Low-frequency native colour and depth ordering, high frequencies from the renderer
    # only where the downsampled image agrees. No filtering by seed or model output.
    def lo(x):
        return np.asarray(Image.fromarray(x).resize((160,120),Image.Resampling.BOX))
    def up(x):
        return np.asarray(Image.fromarray(x).resize((320,240),Image.Resampling.BILINEAR)).astype('f')
    small=lo(raw)
    coarse=up(small)
    rendered=up(lo(synthetic))
    drift=((coarse-rendered)**2).mean(-1,keepdims=True)
    detail=(synthetic-rendered)*(64./(64.+drift))
    return small,np.rint(np.clip(coarse+detail,0,255)).astype('uint8')


from sim_closed86 import error, reference_data, task_model
from sim_loop86 import noise
from sim_live79 import ROOT, setting


def model():
    from omegaconf import OmegaConf
    from size_prompts import load_policy_prompts, resolve_policy
    root = Path(setting('--pi05-rlinf-repo'))
    sys.path.insert(0, str(root))
    from rlinf.models.embodiment.openpi import get_model
    base, prompt = resolve_policy(task_model())
    cfg = OmegaConf.load(root / "examples/embodiment/config/model/pi0_5.yaml")
    cfg.model_path = str(base)
    cfg.num_action_chunks = 50
    cfg.action_dim = 14
    cfg.num_steps = 10
    cfg.openpi.config_name = "pi05_sidney_robotwin"
    cfg.openpi.num_images_in_input = 3
    cfg.openpi.action_chunk = 50
    cfg.openpi.num_steps = 10
    cfg.openpi.noise_level = 0.3
    cfg.openpi.train_expert_only = True
    torch.manual_seed(0)
    return load_policy_prompts(get_model(cfg), prompt).eval().requires_grad_(False)


@torch.inference_mode()
def main(box):
    assert not torch.cuda.is_available()
    start = time.perf_counter()
    samples = []
    for (seed, j), rec in reference_data().items():
        if j == 0:
            views = np.load(ROOT/'twin104'/f'{seed}-arms.npy')
            continue
        assert rec['rgb'].shape == views[j-1].shape == (3,240,320,3)
        samples.append((seed, j*50, rec, views[j-1]))
    assert len(samples)==74
    samples.sort(key=lambda x: (x[0] not in (929,658), x[0], x[1]))
    m = model()
    from openpi.models.model import Observation
    print("ready", len(samples), next(m.parameters()).dtype, time.perf_counter()-start, flush=True)
    rows = []
    def predict(view):
        x = dict(main_images=torch.from_numpy(view[:,:1].copy()[:,0]), wrist_images=torch.from_numpy(view[:,1:].copy()),
            states=torch.from_numpy(state.copy()), task_descriptions=labels, extra_view_images=None)
        obs = Observation.from_dict(m.precision_processor(m.input_transform(m.obs_processor(x), transpose=False)))
        out = m.sample_actions(obs, noise=z.clone(), mode='eval', compute_values=False)
        result = m.output_transform(dict(actions=out["actions"], state=obs.state))["actions"]
        result = result.float().numpy()
        assert result.shape == (len(b),50,14) and np.isfinite(result).all()
        return result

    for i in (0,):
        b = samples[i:i+16]
        n = len(b)
        b.extend([b[-1]]*(16-n))
        raw = np.stack([r["rgb"] for k,t,r,a in b])
        alt = np.stack([a for k,t,r,a in b])
        state = np.stack([r['state'] for k,t,r,a in b])
        labels = [r['label'] for k,t,r,a in b]
        z = torch.stack([torch.randn((50,32), generator=torch.Generator().manual_seed(noise(k,t))) for k,t,r,a in b])
        trial = [dict(seed=k,step=t) for k,t,r,a in b[:n]]
        baseline = predict(raw)
        print("base", i, time.perf_counter()-start, flush=True)
        pairs = [[hybrid(x,y)for x,y in zip(v,w)] for v,w in zip(raw,alt)]
        small = np.array([[x for x,y in p]for p in pairs])
        fused = np.array([[y for x,y in p]for p in pairs])
        for name,mixed in [('all',alt),('native_half',small),('hybrid',fused)]:
            change = predict(mixed)
            for r,x,y in zip(trial,change,baseline):
                r[name] = error(x,y)
            print(name, i, round(time.perf_counter()-start,1),flush=True)
            tmp = box/'partial.tmp'
            tmp.write_text(json.dumps(rows+trial))
            tmp.replace(box/'distribution.json')
        rows.extend(trial)
    print("complete", len(rows), flush=True)

if __name__ == '__main__':
    main(Path(sys.argv[1]))
