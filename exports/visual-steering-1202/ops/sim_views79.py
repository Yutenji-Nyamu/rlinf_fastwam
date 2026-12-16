"""Compare direct, restored and native inputs in the original eight-way noise groups."""
import json,sys,time,os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf


def read(p):
    return json.loads(p.read_bytes())


def active_work(s):
    # First run covers the development trajectories. Six other runs never selected by outcome.
    folders=sorted(f.parent for f in s.glob('accel6*/*/*/case/worker/input600.npz') if (f.parent/'anchor600.npy').exists())
    for t in [600,50,250,350,500,100,150,200,300,400,450,550,650]:
        for folder in folders:
            ids=read(folder/'reset-audit.json')['layout_ids']
            counts=read(folder/'progress.json')['counts']
            path=folder/f'input{t}.npz'
            if not path.exists() or not (folder/f'anchor{t}.npy').exists():continue
            active=[i for i,v in enumerate(counts)if t<int(v)]
            if active:
                yield folder,ids,t,active


def half(x,restore):
    size=x.shape
    images=[]
    for raw in x.reshape(-1,480,640,3):
        small=Image.fromarray(raw).resize((320,240),Image.Resampling.BOX)
        if restore:small=small.resize((640,480),Image.Resampling.BILINEAR)
        images.append(np.asarray(small))
    return np.stack(images).reshape(*size[:-3],*images[0].shape)


def error(diff):
    angles=diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
    return dict(rms=np.degrees(np.sqrt((angles*angles).mean((1,2)))).tolist(),
                grip=abs(diff[:,:,[6,13]]).max((1,2)).tolist())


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
    for n,(p,ids,t,active) in enumerate(pairs[:limit]):
        start=time.monotonic()
        with np.load(p/f'input{t}.npz')as data:
            head,wrists,states,labels=(data[k]for k in ('main','wrists','state','labels'))
        assert head.shape==(8,480,640,3)
        z=np.random.default_rng([20261130,t,0]).standard_normal((8,50,32),dtype=np.float32)
        z[4:]=z[:4]
        def predict(h,w):
            batch=dict(main_images=torch.from_numpy(h.copy()),wrist_images=torch.from_numpy(w.copy()),
                states=torch.from_numpy(states.copy()),task_descriptions=labels.tolist(),extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(batch),transpose=False)))
            sample=net.sample_actions(obs,noise=torch.from_numpy(z.copy()),mode='eval',compute_values=False)
            action=net.output_transform({'actions':sample['actions'],'state':obs.state})['actions'].float().numpy()
            assert np.isfinite(action).all() and action.shape==(8,50,14)
            return action
        baseline=predict(head,wrists)
        direct=predict(half(head,False),half(wrists,False))
        doubled=predict(half(head,True),half(wrists,True))
        row=dict(source='/'.join(p.relative_to(s).parts[:3]),ids=ids,step=t,active=active,
            direct=error(direct-baseline),resized=error(doubled-baseline),
            cpu_gpu=error(baseline-np.load(p/f'anchor{t}.npy')),seconds=time.monotonic()-start)
        path=d/f'row-{n:03d}.json'
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
        print(n,row['source'],t,len(active),round(row['seconds'],1),flush=True)
    (d/'complete.json').write_text(json.dumps(dict(records=min(limit,len(pairs)))))


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
