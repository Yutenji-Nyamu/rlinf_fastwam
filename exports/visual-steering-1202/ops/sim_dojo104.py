"""RoboDojo FP32 replay. Separate prefilter geometry from added SpatialRT structure.

S prepare -> precompute all views from the same 180 archived inputs on CPU.
S policy -> fixed B=8 paired inference. Only the explicitly assigned test GPU.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from sim_cpu79 import save
from sim_regions82 import paths
from sim_views79 import half, read, error

KEYS = ('ref', 'small', 'repeat', 'detail', 'smooth', 'round_once', 'round_detail', 'interpolated')

def symmetric(x):
    # Average in two dimensions before rounding once. No per-axis +0.5 ties.
    a = x.astype(np.int16)
    total = a[::2,::2]+a[1::2,::2]+a[::2,1::2]+a[1::2,1::2]
    return np.rint(total * np.float32(.25)).astype(np.uint8)


def generate(head, synth):
    from openpi import transforms
    resize = transforms.ResizeImages(224, 224)

    def model(x):
        return resize({'image': {'main': x}})['image']['main']

    def up(x):
        return x.repeat(2, 0).repeat(2, 1)

    # Feed the same 320x240 anchor as the existing test. Reconstruct its
    # sampling footprint with nearest copies and optionally restore only
    # the part of the synthetic signal absent from each 2x2 average.
    low = half(head, False)
    base = up(low)
    detail = synth.astype(np.int16) - up(half(synth, False))
    hybrid = np.clip(base.astype(np.int16) + detail, 0, 255).astype(np.uint8)
    smooth = np.asarray(Image.fromarray(low).resize((640,480), Image.Resampling.BILINEAR))
    rounded = symmetric(head)
    hi = synth.astype(np.int16) - up(symmetric(synth))
    blended = np.clip(up(rounded).astype(np.int16) + hi, 0, 255).astype(np.uint8)
    local = np.asarray(Image.fromarray(rounded).resize((640,480),Image.Resampling.BILINEAR))
    guess = local.astype(np.int16)-up(symmetric(local))
    interpolated = np.clip(up(rounded).astype(np.int16)+guess,0,255).astype(np.uint8)
    return dict(interpolated=model(interpolated),ref=model(head), small=model(low), repeat=model(base), detail=model(hybrid),
                smooth=model(smooth),round_once=model(rounded),round_detail=model(blended))


def prepare(s, out):
    out.mkdir()
    proc = []
    tick = time.perf_counter()
    seq = list(paths(s))
    assert len(seq) == 180
    prev = None
    for n,(run,t,i,layout) in enumerate(seq):
        p = s/'accel65'/run/'case/worker'
        if prev != (run,t):
            with np.load(p/f'input{t}.npz') as f:
                h,w,q,text = [f[k] for k in ('main','wrists','state','labels')]
            c = np.load(p/f'candidate{t}.npy')
            z = np.random.default_rng([20261130,t,0]).standard_normal((8,50,32),dtype=np.float32)
            prev = (run,t)
        assert h[i].shape == c[i-4].shape == (480,640,3)
        imgs = generate(h[i], c[i-4])
        rec = dict(run=run,step=t,row=i,layout=layout,mae={},bias={},exact_pixels={})
        for k,x in imgs.items():
            assert x.shape == (224,224,3)
            diff = x.astype(np.int16) - imgs['ref']
            rec['mae'][k] = round(float(np.abs(diff).mean()),6)
            rec['bias'][k] = round(float(diff.mean()),6)
            rec['exact_pixels'][k] = round(float((diff==0).all(-1).mean()),6)
        proc.append(rec)
        np.savez(out/f'pair-{n:03}.npz',**imgs, wrist=w[i], state=q[i], text=text[i],
                 z=z[i-4], original=h[i])
    for k in KEYS:
        print(k, [round(np.mean([r[f][k]for r in proc]),5)
                  for f in ('mae','bias','exact_pixels')], flush=True)
    print('prepared',len(proc),round(time.perf_counter()-tick,2),flush=True)
    save(out/'inputs.json',proc)


def policy(s, out):
    import torch
    from omegaconf import OmegaConf
    assert torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0
    torch.set_num_threads(3)
    started = time.perf_counter()
    formal = Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0, read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation

    meta = read(out/'inputs.json')
    model = get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model)
    net = model.to('cuda').eval().requires_grad_(False)
    print('device', torch.cuda.get_device_name(),next(net.parameters()).dtype,
          'load', round(time.perf_counter()-started,2),flush=True)
    stats = []
    for i in range(0, len(meta), 8):
        batch = meta[i:i+8]
        pairs = []
        for j in range(i,i+len(batch)):
            with np.load(out/f'pair-{j:03}.npz') as f:
                pairs.append(dict(f))
        pairs.extend([pairs[-1]]*(8-len(batch)))
        a = {k:np.stack([p[k] for p in pairs]) for k in pairs[0]}
        def input_obs(key):
            x = dict(main_images=torch.from_numpy(a[key].copy()),
                     wrist_images=torch.from_numpy(a['wrist'].copy()),
                     states=torch.from_numpy(a['state'].copy()),
                     task_descriptions=a['text'].tolist(),extra_view_images=None)
            return Observation.from_dict(net.precision_processor(
                net.input_transform(net.obs_processor(x),transpose=False)))

        def predict(obs):
            data = net.sample_actions(obs,noise=torch.from_numpy(a['z'].copy()).to('cuda'),
                                      mode='eval',compute_values=False)
            acts = net.output_transform(dict(actions=data['actions'],state=obs.state))['actions']
            y = acts.float().cpu().numpy()
            assert y.shape == (8,50,14) and np.isfinite(y).all()
            return y

        native = input_obs('original')
        test = input_obs('ref')
        assert len(test.images) == 3
        assert all(torch.equal(test.images[k], native.images[k]) for k in native.images)
        base = predict(native)
        rows = [dict(index=i+j) for j in range(len(batch))]
        for key in ('small','detail','round_once','round_detail','interpolated'):
            obs = input_obs(key)
            diff = [k for k in native.images if not torch.equal(native.images[k],obs.images[k])]
            assert diff == ['base_0_rgb'], diff
            d = error(predict(obs)-base)
            for j,r in enumerate(rows):
                r[key]=dict(rms=round(d['rms'][j],6),grip=round(d['grip'][j],6))
        stats.extend(rows)
        save(out/'policy_rows.json', stats)
        print('pairs',len(stats),'time',round(time.perf_counter()-started,2),flush=True)
    save(out/'policy_done.json',dict(n=len(stats),wall=time.perf_counter()-started,
         dtype=str(next(net.parameters()).dtype),mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == '__main__':
    import torch
    root = Path(sys.argv[1])
    dst = root/'accel79/dojo104c'
    if sys.argv[2] == 'prepare':
        assert not torch.cuda.is_available()
        prepare(root, dst)
    elif sys.argv[2] == 'policy':
        with torch.inference_mode():
            policy(root, dst)
    else:
        raise ValueError(sys.argv[2])
