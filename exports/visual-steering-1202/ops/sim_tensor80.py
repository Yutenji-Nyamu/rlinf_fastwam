"""Check every OpenPI input tensor before moving the existing resize across the IPC boundary."""
from sim_views79 import active_work, read
from sim_ipc80 import small
import sys, os, json, time
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
import torch


def exact(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum(exact(a[k],b[k])for k in a)
    if a is None:
        assert b is None
        return 0
    assert torch.is_tensor(a) and a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a,b)
    return a.numel()


@torch.inference_mode()
def main(d,limit):
    s=d.parents[1]
    d.mkdir()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    assert not torch.cuda.is_available()
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0,read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    net=get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model).eval().requires_grad_(False)
    pairs=list(active_work(s))
    print('batches',len(pairs),'active',sum(len(y[-1])for y in pairs),flush=True)
    rows=[]
    for n,(p,ids,t,active) in enumerate(pairs[:limit]):
        start=time.monotonic()
        with np.load(p/f'input{t}.npz')as data:
            head,wrists,states,labels=(data[k]for k in ('main','wrists','state','labels'))
        assert head.shape==(8,480,640,3)
        z=np.random.default_rng([20261130,t,0]).standard_normal((8,50,32),dtype=np.float32)
        z[4:]=z[:4]
        def transform(h,w):
            batch=dict(main_images=torch.from_numpy(h.copy()),wrist_images=torch.from_numpy(w.copy()),
                states=torch.from_numpy(states.copy()),task_descriptions=labels.tolist(),extra_view_images=None)
            return net.precision_processor(net.input_transform(net.obs_processor(batch),transpose=False))
        def predict(obs):
            view=Observation.from_dict(obs)
            sample=net.sample_actions(view,noise=torch.from_numpy(z.copy()),mode='eval',compute_values=False)
            return net.output_transform({'actions':sample['actions'],'state':view.state})['actions'].float()
        orig=transform(head,wrists)
        packed=transform(small(head),small(wrists))
        count=exact(orig,packed)
        actions=exact(predict(orig),predict(packed))if n in (0,3)else 0
        rows.append(dict(n=n,frame=t,active=len(active),tensors=count,actions=actions,seconds=time.monotonic()-start))
        print(n,count,actions,flush=True)
    (d/'result.json').write_text(json.dumps(rows))


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
