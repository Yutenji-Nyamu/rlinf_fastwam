"""Compare full RT replacement and RT high-frequency injection to the same paired native and static controls. No simulator."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sim_dojo104 import read, save, error

def policy(s, out):
    import torch
    from omegaconf import OmegaConf
    assert not torch.cuda.is_available()
    torch.set_num_threads(8)
    started = time.perf_counter()
    formal = Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0, read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation

    meta = read(out/'inputs.json')
    model = get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model)
    net = model.to('cpu').eval().requires_grad_(False)
    print('device', 'cpu',next(net.parameters()).dtype,
          'load', round(time.perf_counter()-started,2),flush=True)
    stats = []
    for indices in [[4,5,6,7,46,47,48,49],[87,88,89,90,127,128,129,176]]:
        batch = [meta[j] for j in indices]
        pairs = []
        for j in indices:
            with np.load(out/f'pair-{j:03}.npz') as f:
                pair = dict(f)
                pair['static'] = np.load(out/f'static-{j:03}.npy')
                x=pair['original']
                row=meta[j]
                p=s.parents[1]/'accel65'/row["run"]/'case/worker'
                pair['synthetic']=np.load(p/f"candidate{row['step']}.npy",mmap_mode="r")[row["row"]-4].copy()
                assert pair['synthetic'].shape==x.shape
                pairs.append(pair)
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
            data = net.sample_actions(obs,noise=torch.from_numpy(a['z'].copy()).to('cpu'),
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
        rows = [dict(index=j,layout=meta[j]['layout'],step=meta[j]['step']) for j in indices]
        for key in ('synthetic','round_detail','round_once'):
            obs = input_obs(key)
            diff = [k for k in native.images if not torch.equal(native.images[k],obs.images[k])]
            assert diff == ['base_0_rgb'], diff
            d = error(predict(obs)-base)
            for j,r in enumerate(rows):
                r[key]=dict(rms=round(d['rms'][j],6),grip=round(d['grip'][j],6))
            print(key,round(time.perf_counter()-started,1),flush=True)
        stats.extend(rows)
        save(s/'policy_rows.json', stats)
        print('pairs',len(stats),'time',round(time.perf_counter()-started,2),flush=True)
    save(s/'policy_done.json',dict(n=len(stats),wall=time.perf_counter()-started,
         dtype=str(next(net.parameters()).dtype)))


if __name__ == '__main__':
    s = Path(sys.argv[1])
    with torch.inference_mode():
        policy(s,s.parent/'dojo104c')
