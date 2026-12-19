"""Ablate the head vs. wrist contribution to previously observed 3-camera outliers."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from sim_views79 import read, half, error


@torch.inference_mode()
def measure(root):
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    rows = []
    for f in sorted((root/'accel79/b8_79').glob('row-*.json')):
        r = read(f)
        for i in r['active']:
            rows.append((f.stem, r, i))
    selected = [(tag,r,i) for tag,r,i in rows if r['direct']['rms'][i]>10]
    assert len(rows)==638 and len(selected)==8, (len(rows),len(selected))
    by_case, buf = [], []
    for tag,r,i in selected:
        t=r['step']
        p = root/r['source']/'case/worker'
        with np.load(p/f'input{t}.npz') as data:
            z=np.random.default_rng([20261130,t,0]).standard_normal((8,50,32),dtype=np.float32)
            buf.append([data[k][i] for k in ('main','wrists','state','labels')]+[z[i%4]])
        by_case.append(dict(source=tag,layout=r['ids'][i],step=t,row=i,prior=r['direct']['rms'][i]))
    head, wrists, state, labels, noise = [np.stack(x) for x in zip(*buf)]
    assert wrists.shape==(8,2,480,640,3)
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0,read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    net=get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model).to('cpu').eval().requires_grad_(False)
    def predict(h,w):
        batch=dict(main_images=torch.from_numpy(h.copy()),wrist_images=torch.from_numpy(w.copy()),
                   states=torch.from_numpy(state.copy()),task_descriptions=labels.tolist(),extra_view_images=None)
        obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(batch),transpose=False)))
        sample=net.sample_actions(obs,noise=torch.from_numpy(noise.copy()),mode='eval',compute_values=False)
        a=net.output_transform({'actions':sample['actions'],'state':obs.state})['actions'].float().numpy()
        assert np.isfinite(a).all() and a.shape==(8,50,14)
        return a
    base=predict(head,wrists)
    h,w=half(head,False),half(wrists,False)
    summary = {}
    for key,x,y in [('all',h,w),('head',h,wrists),('wrists',head,w)]:
        result=error(predict(x,y)-base)
        for j,case in enumerate(by_case):
            case[key]={k:round(float(v[j]),6) for k,v in result.items()}
        summary[key]=dict(mean=float(np.mean(result['rms'])),maximum=max(result['rms']),
                          over10=sum(v>10 for v in result['rms']))
    return dict(rows=len(rows),selected=len(selected),by_case=by_case,summary=summary)


if __name__=='__main__':
    print('A115='+json.dumps(measure(Path(sys.argv[1]))),flush=True)
