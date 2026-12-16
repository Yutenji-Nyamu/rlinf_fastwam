"""Compare same-state native repeats with real camera substitutions at a fixed eight-sample width."""
import json,sys,time,os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf


def read(p):
    return json.loads(p.read_bytes())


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
def main(d):
    s=d.parents[1]
    d.mkdir()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    assert not torch.cuda.is_available()
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    sys.path.insert(0,read(formal/'plan.json')['training_source'])
    from rlinf.models.embodiment.openpi import get_model
    from openpi.models.model import Observation
    net=get_model(OmegaConf.load(formal/'config/formal.yaml').actor.model).eval().requires_grad_(False)
    cases=[s/'accel65'/p/'case/worker' for p in ('live65/0','live65/1','recheck65/1')]
    sources=[]
    for path in cases:
        with np.load(path/'input50.npz')as data:
            row=dict(data)
        row['syn']=np.load(path/'candidate50.npy')
        row['act0']=np.load(path/'act0.npy')
        row['ids']=np.asarray(read(path/'reset-audit.json')['layout_ids'])
        sources.append(row)
    a,b,c=sources
    assert np.array_equal(a['main'][4:],a['syn'])
    for item in (b,c):
        for k in ('ids','act0','labels','state','view'):
            assert np.array_equal(a[k][-4:],item[k][-4:]),k
        for i in range(4,8):
            for k in ('physics','world'):
                assert np.array_equal(a[k+str(i)],item[k+str(i)])
    summaries=[]
    for j in range(4,8):
        start=time.monotonic()
        # The same noise is used in each pair. Each row has eight independent draws.
        z=np.random.default_rng([20261130,50,j]).standard_normal((8,50,32),dtype=np.float32)
        def rep(im):return np.repeat(np.asarray(im)[None],8,axis=0)
        head,wrists,states,labels=[rep(a[k][j])for k in ('main','wrists','state','labels')]
        def predict(h,w):
            batch=dict(main_images=torch.from_numpy(h.copy()),wrist_images=torch.from_numpy(w.copy()),
                states=torch.from_numpy(states.copy()),task_descriptions=labels.tolist(),extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(batch),transpose=False)))
            sample=net.sample_actions(obs,noise=torch.from_numpy(z.copy()),mode='eval',compute_values=False)
            action=net.output_transform({'actions':sample['actions'],'state':obs.state})['actions'].float().numpy()
            assert np.isfinite(action).all() and action.shape==(8,50,14)
            return action
        refs=predict(head,wrists)
        small_h=half(head,False)
        small_w=half(wrists,False)
        # Some processors stack all cameras under one shape. Use uniform reduction on all three.
        outcomes={}
        def record(name,act,reference=refs):
            outcomes[name]=error(act-reference)
        record('half',predict(small_h,small_w))
        record('restored',predict(half(head,True),half(wrists,True)))
        for repname,r in zip(('B','C'),(b,c)):
            h2,w2=rep(r['main'][j]),rep(r['wrists'][j])
            new=rep(r['syn'][j-4])
            nh=predict(h2,wrists)
            na=predict(h2,w2)
            ss=predict(new,wrists)
            sa=predict(new,w2)
            record(repname+'_head',nh)
            record(repname+'_three',na)
            record(repname+'_syn',ss)
            record(repname+'_self',sa,na)
            record(repname+'_head_swap',ss,nh)
            record(repname+'_syn_three',sa)
        summaries.append(dict(layout=int(a['ids'][j]),outcomes=outcomes,seconds=time.monotonic()-start))
        (d/'compare.json').write_text(json.dumps(summaries))
        print(j,round(summaries[-1]['seconds'],1),{k:round(float(np.mean(v['rms'])),3)for k,v in outcomes.items()},flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
