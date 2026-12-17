"""Dojo native head 320 -> OpenPI vs. 320 -> 640 -> OpenPI. Offline CPU pairs, B8."""
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from sim_regions82 import paths
from sim_views79 import error, half, read
from sim_cpu79 import save


@torch.inference_mode()
def compare(root, rank):
    assert not torch.cuda.is_available()
    assert os.sched_getaffinity(0) <= set(range(32, 64))
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    formal = Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0, read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation

    entries = list(paths(root))
    assert len(entries) == 180
    out = root/'accel79/rt96'
    group = [(j, entries[j:j+8]) for j in range(0, 180, 8)]
    group.sort(key=lambda pair: not any((layout,t) in {(2,250),(0,550),(5,200),(3,600),(6,300)}
                                         for _,t,_,layout in pair[1]))
    net = get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model).eval().requires_grad_(False)
    print("loaded", rank, sorted(os.sched_getaffinity(0)), flush=True)
    for j, calls in group[rank::4]:
        start = time.perf_counter()
        rows = []
        arrays = []
        for run,t,i,layout in calls:
            p = root/'accel65'/run/'case/worker'
            with np.load(p/f'input{t}.npz') as f:
                row = [f[k][i] for k in ('main','wrists','state','labels')]
            z = np.random.default_rng([20261130,t,0]).standard_normal((8,50,32), dtype=np.float32)[i-4]
            arrays.append(row+[z])
            rows.append(dict(run=run,step=t,layout=layout))
        heads, wrists, state, texts, z = map(np.stack, zip(*(arrays + arrays[-1:]*(8-len(arrays)))))
        assert heads.shape == (8,480,640,3) and wrists.shape == (8,2,480,640,3)

        def preprocess(h):
            inputs = dict(main_images=torch.from_numpy(h.copy()), wrist_images=torch.from_numpy(wrists.copy()),
                          states=torch.from_numpy(state.copy()), task_descriptions=texts.tolist(), extra_view_images=None)
            return Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs), transpose=False)))

        def predict(obs):
            result = net.sample_actions(obs, noise=torch.from_numpy(z.copy()), mode='eval', compute_values=False)
            act = net.output_transform(dict(actions=result['actions'],state=obs.state))['actions'].float().cpu().numpy()
            assert act.shape == (8,50,14) and np.isfinite(act).all()
            return act

        native = preprocess(heads)
        ref = predict(native)
        measures = {}
        for label, h in [('direct', half(heads,False)), ('restored', half(heads,True))]:
            obs = preprocess(h)
            changed = [k for k in obs.images if not torch.equal(native.images[k],obs.images[k])]
            assert len(changed) == 1 and len(obs.images) == 3
            k = changed[0]
            x, y = native.images[k].float(), obs.images[k].float()
            assert sorted(y.shape) == [3,8,224,224]
            mae = (x-y).abs().flatten(1).mean(1).tolist()
            delta = error(predict(obs)-ref)
            for i,r in enumerate(rows):
                r[label] = round(delta['rms'][i],6)
                r[label+'_grip'] = round(delta['grip'][i],6)
                r[label+'_input'] = round(mae[i],7)
            measures[label] = round(time.perf_counter()-start,1)
            print(j,label,measures[label],k,list(x.shape),round(float(x.min()),3),round(float(x.max()),3),flush=True)
            save(out/f'row-{j:03d}.json',rows)

if __name__ == '__main__':
    compare(Path(sys.argv[1]), int(sys.argv[2]))
