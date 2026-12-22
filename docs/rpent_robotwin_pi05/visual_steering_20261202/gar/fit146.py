"""48k, CPU diagnostic on the four exact training examples vs held evaluation requests."""
import io
from pathlib import Path
import sys,os,json
import torch
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from openpi.models.model import Observation
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts, resolve_policy
from visible140 import install,render
import gar_policy119 as old

def readroot(dataset,episode):
    file=dataset/f'data/chunk-000/episode_{episode:06d}.parquet'
    batch=pq.read_table(file)
    cmd=np.asarray(batch['action'].to_pylist(),dtype=np.float32)
    state=np.asarray(batch['observation.state'][0].as_py(),dtype=np.float32)
    def image(name):
        obj=batch['observation.images.cam_'+name][0].as_py()['bytes']
        return np.array(Image.open(io.BytesIO(obj)).convert('RGB'))
    head=image('high')
    wrists=np.stack([image(n+'_wrist')for n in ('left','right')])
    tasks={row['task_index']:row['task'] for row in map(json.loads,(dataset/'meta/tasks.jsonl').read_bytes().splitlines())}
    instruction=tasks[batch['task_index'][0].as_py()]
    hint=np.zeros((1,50,14),dtype=np.float32)
    mask=np.zeros_like(hint,dtype=bool)
    mask[0,11,6]=True
    mask[0,[23,39],:6]=True
    hint[mask]=cmd[:50][None][mask]
    assert hint[0,11,6]==1
    return (head,wrists,state,instruction,hint,mask,cmd[:50])

def evaluated(root,seed,t):
    spec=next(s for s in json.loads((root/'candidates-all.json').read_bytes())if s['step']==48000 and s['mode']=='reactive')
    folder=root/'rollouts'/spec['label']/'formal/A'/f'seed-{seed}'
    c=next(x for x in map(json.loads,(folder/'chunks.jsonl').read_bytes().splitlines())if x['start']==t)
    raw,mask,_=old.unpack([dict(task='put_object_cabinet',gar=c['gar'])])
    with np.load(folder/f'input-{t:04d}.npz')as f:
        return (f['model_head'],f['wrists'],f['state'],c['instruction'],raw,mask,None)

def predict(net,norm,record):
    head,wrists,state,text,y,bits,cmd=record
    inputs=dict(main_images=torch.from_numpy(head)[None],wrist_images=torch.from_numpy(wrists)[None],
                states=torch.from_numpy(state)[None],task_descriptions=[text],extra_view_images=None)
    obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
    images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
    _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
    poses=torch.as_tensor(norm({'actions':y})['actions'],dtype=torch.float32)
    def run(mask,seed):
        z=torch.randn((1,50,32),dtype=torch.float32,generator=torch.Generator().manual_seed(seed))
        x=render(net,s,pad,kv,z,poses,torch.as_tensor(mask))
        u=net.output_transform({'actions':x,'state':obs.state})['actions'][0].cpu().numpy()
        return [round(float(u[j-1,6]*100),3)for j in (1,12,24,40)]
    return dict(initial=round(float(np.ravel(state)[6])*100,3),raw=[run(np.zeros_like(bits),rng)for rng in (143,146,1207)],
                hint=[run(bits,rng)for rng in (143,146,1207)])

def main(folder,model,dst):
    assert not torch.cuda.is_available() and model.name=='global_step_48000'
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    os.environ['GAR_BUDGET']='4'
    norm=old.configure(model)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(model)[1])
    net.to('cpu').requires_grad_(False).eval()
    results={}
    data=folder.parent/'recovery142/teachers'
    with torch.inference_mode():
        for i in (0,1,8,12):
            a=readroot(data,i)
            results['teacher-'+str(i)]=predict(net,norm,a)
            print('trained',i,results['teacher-'+str(i)],flush=True)
        for seed,t in [(1681,100),(1242,400),(1490,250),(1895,100)]:
            b=evaluated(folder,seed,t)
            results['eval-'+str(seed)]=predict(net,norm,b)
            print('evaluated',seed,results['eval-'+str(seed)],flush=True)
    dst.write_text(json.dumps(results,indent=1))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
