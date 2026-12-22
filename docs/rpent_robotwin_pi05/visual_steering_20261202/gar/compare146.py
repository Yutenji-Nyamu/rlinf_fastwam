"""CPU-only paired 48k probes. Compare outputs across masks, never mix these with rollout scores."""
from pathlib import Path
import numpy as np
import json,os,sys,torch
from openpi.models.model import Observation
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts, resolve_policy
from visible140 import install,render
import gar_policy119 as old

def check(net,norm,folder,t,seed,slot):
    r=next(json.loads(row) for row in (folder/'chunks.jsonl').read_bytes().splitlines() if json.loads(row)['start']==t)
    with np.load(folder/f'input-{t:04d}.npz',allow_pickle=False)as f:
        a=lambda k:torch.from_numpy(f[k])[None]
        inputs=dict(main_images=a('model_head'),wrist_images=a('wrists'),states=a('state'),
                    task_descriptions=[r['instruction']],extra_view_images=None)
        recorded=float(f['actions'][slot-1,6])
    request=dict(task='put_object_cabinet',gar=r['gar'])
    raw,known,_=old.unpack([request])
    assert raw[0,slot-1,6]==1.0 and known[0,slot-1,6]
    obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
    images,masks,tokens,tm,state=net._preprocess_observation(obs,train=False)
    _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
    rows=[]
    for rng in (143,146,1207):
        z=torch.randn((1,50,32),dtype=torch.float32,generator=torch.Generator().manual_seed(rng))
        row={'rng':rng}
        for method,k in [('no',0),('same',slot),('jaw',slot),('early',1),('late',24),('hold',12)]:
            m=np.zeros_like(known)
            y=np.zeros_like(raw)
            if method=='same':
                m[:]=known
                y[:]=raw
            elif method=='hold':
                m[0,[0,11,23],6]=True
                y[m]=1
            elif k:
                m[0,k-1,6]=True
                y[m]=1
            goals=torch.as_tensor(norm({'actions':y})['actions'],dtype=torch.float32)
            actions=render(net,state,pad,kv,z.clone(),goals,torch.as_tensor(m))
            pred=net.output_transform({'actions':actions,'state':obs.state})['actions'][0,:50,6].cpu().numpy()
            assert np.isfinite(pred).all()
            row[method]=[round(float(pred[i-1])*100,3)for i in (1,12,24)]
        rows.append(row)
    return dict(seed=seed,t=t,slot=slot,recorded=recorded,rows=rows)

def main():
    root,cp,dst=map(Path,sys.argv[1:])
    assert not torch.cuda.is_available() and cp.name=='global_step_48000'
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(146)
    os.environ['GAR_BUDGET']='4'
    norm=old.configure(cp)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').requires_grad_(False).eval()
    spec=next(x for x in json.loads((root/'candidates-all.json').read_bytes())if x['step']==48000 and x['mode']=='reactive')
    folder=root/'rollouts'/spec['label']/'formal/A'
    data=[]
    with torch.inference_mode():
        for seed,t,slot in [(1681,100,12),(1242,400,12),(1490,250,12),(1895,100,12),(572,241,1)]:
            sample=check(net,norm,folder/f'seed-{seed}',t,seed,slot)
            data.append(sample)
            print('probe',seed,sample['rows'][0],flush=True)
    dst.write_text(json.dumps(data,indent=1))

if __name__=='__main__':
    main()
