"""One-factor contribution tests on real, recent SpatialRT rollouts.

The three regions are disjoint on the projected full geometry. These interventions use the
current native camera as a diagnostic. None is a rendering implementation or a policy input path.
"""
from pathlib import Path
import json,os,sys,time
import numpy as np
from functools import lru_cache
import cv2,torch
from omegaconf import OmegaConf
from sim_views79 import error,read
from sim_panels81 import RUNS
from sim_cpu79 import save


@lru_cache(16)
def mesh(folder):
    names=read(folder/'links.json')['links']
    assert '/dustbin' in names[0] and all('/bottle/'in p for p in names[1:5])
    assert all('/robot'in p for p in names[5:]),names[5:]
    with np.load(folder/'meshes.npz')as f:
        return dict(f)


def projection(path,t,i,g):
    with np.load(path/f'input{t}.npz')as x:
        pose=x[f'physics{i}']
        view=x['view'][i-4]
        label=x['labels'][i]
        state=x['state'][i]
        native=x['main'][i]
        wrists=x['wrists'][i]
    tags=g(mesh(path/f'layout{i}'),pose,view,480,640)
    # Include a two-pixel edge band. Label arms in preference to occluded items.
    kernel=np.ones((5,5),np.uint8)
    arm=cv2.dilate((tags>=5).astype('uint8'),kernel)>0
    bottles=(cv2.dilate(((tags>=1)&(tags<5)).astype('uint8'),kernel)>0)&~arm
    context=~(arm|bottles)
    masks=np.stack([bottles,arm,context])
    assert (masks.sum(0)==1).all()
    synthetic=np.load(path/f'candidate{t}.npy',mmap_mode='r')[i-4].copy()
    noise=np.random.default_rng([20261130,t,0]).standard_normal((8,50,32),dtype=np.float32)[i-4]
    return (native,wrists,state,label,synthetic,noise,masks,
            np.load(path/f'anchor{t}.npy')[i],np.load(path/f'act{t}.npy')[i])


def diagnostics(a,b):
    both=error(a-b)
    for axis,index in [('left',6),('right',13)]:
        both[axis]=np.stack([a[:,[0,24,49],index],b[:,[0,24,49],index]],2).tolist()
    # Count how long a large joint discrepancy persists. Check both gripper channels separately.
    angle=np.degrees(a-b)[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
    both['steps_gt5']=(abs(angle).max(2)>5.).sum(1).tolist()
    return [{k:v[i]for k,v in both.items()}for i in range(len(a))]


def paths(s):
    for key in RUNS:
        p=s/'accel65'/key/'case/worker'
        ids=read(p/'reset-audit.json')['layout_ids']
        ends=read(p/'progress.json')['counts']
        for t in range(50,700,50):
            if not (p/f'anchor{t}.npy').exists():continue
            for i in range(4,8):
                if t<int(ends[i]):yield (key,t,i,int(ids[i]))


@torch.inference_mode()
def main(out,limit,renderer=None,device="cpu"):
    s=out.parents[1]
    out.mkdir()
    sys.path.insert(0,str(s/'accel72/src'))
    from sim_dojo75 import gbuffer
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    assert (device=='cuda')==torch.cuda.is_available()
    entries=list(paths(s))
    assert len(entries)==180
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0,read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    def batch(j):
        keys=entries[j:j+8]
        rows=[projection(s/'accel65'/key/'case/worker',t,i,gbuffer)for key,t,i,k in keys]
        return keys,list(map(np.stack,zip(*(rows+[rows[-1]]*(8-len(rows))))))
    first=batch(0)
    print('Geometry processed',first[0],flush=True)
    net=get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model).to(device).eval().requires_grad_(False)
    for j in range(0,min(len(entries),limit),8):
        mark=time.perf_counter()
        keys,(heads,wrist,state,text,synthetic,z,masks,gpu_a,gpu_b)=first if j==0 else batch(j)
        def predict(h):
            x=dict(main_images=torch.from_numpy(h.copy()),wrist_images=torch.from_numpy(wrist.copy()),
                states=torch.from_numpy(state.copy()),task_descriptions=text.tolist(),extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
            sample=net.sample_actions(obs,noise=torch.from_numpy(z.copy()).to(device),mode='eval',compute_values=False)
            actions=net.output_transform({'actions':sample['actions'],'state':obs.state})['actions'].float().cpu().numpy()
            assert np.isfinite(actions).all()and actions.shape==(8,50,14)
            return actions
        ref=predict(heads)
        candidate=predict(synthetic)
        rows=[dict(source=k[0],step=k[1],row=k[2],layout=k[3],fraction=masks[i].mean((1,2)).tolist())for i,k in enumerate(keys)]
        def record(name,a,b=ref):
            for r,d in zip(rows,diagnostics(a,b)):r[name]=d
        record('native_cpu_gpu'if device=='cpu' else 'native_gpu_control',gpu_a)
        record('synthetic_cpu_gpu'if device=='cpu' else 'synth_gpu_control',gpu_b,candidate)
        record('full',candidate)
        if renderer is None:
            for i,label in enumerate(('bottle','arm','context')):
                mask=masks[:,i,:,:,None]
                record(label,predict(np.where(mask,synthetic,heads)))
                record('fix_'+label,predict(np.where(mask,heads,synthetic)))
        else:
            variants=[renderer(out,k,synthetic[i])for i,k in enumerate(keys)]
            for name in variants[0][0]:
                inputs=[v[0][name]for v in variants]
                record(name,predict(np.stack(inputs+[inputs[-1]]*(8-len(keys)))))
            for i,(k,r,(rgb,timing))in enumerate(zip(keys,rows,variants)):
                r['render']=timing
                views=dict(raw=synthetic[i],**rgb)
                for name,value in views.items():
                    err=np.abs(heads[i].astype('f')-value).mean(-1)
                    r.setdefault('mae',{})[name]=[float(err.mean())]+[float(err[m].mean())if m.any()else None for m in masks[i]]
                if (k[1],k[3])in {(250,2),(550,5),(150,7),(300,1),(600,3),(300,6)}:
                    from PIL import Image
                    Image.fromarray(np.concatenate([heads[i],*views.values()],axis=1)).save(
                        out/f"{k[0].replace('/','-')}-{k[2]}-{k[1]}-comparison.png")
        save(out/f'part-{j:03d}.json',rows)
        print(j+len(keys),round(time.perf_counter()-mark,1),{k:round(float(np.mean([r[k]['rms']for r in rows])),3)for k in (('full','fix_arm','fix_bottle','fix_context') if renderer is None else ['full',*variants[0][0]])},flush=True)
    save(out/'complete.json',dict(n=min(len(entries),limit)))


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
