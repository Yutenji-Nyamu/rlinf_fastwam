"""Same-image, same-noise one-step probes. Use a single cue only after testing the combined plan."""
from pathlib import Path
import sys,json,os
import numpy as np,torch
from openpi.models.model import Observation
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts,resolve_policy
from visible140 import install,render
from verify148 import reduced
from react_eval142 import plan_of
import gar_policy119 as old

def cases(root,m):
    labels={r['mode']:root/'rollouts'/r['label']/'formal/A' for r in json.loads((root/'candidates-all.json').read_bytes()) if r['step']==48000}
    fresh={r['seed']:r for r in json.loads((m/'tickets148.json').read_bytes())}
    for seed in (1681,1692,1519,1891,572,1323,1490,1895,1242,871):
        folder=labels['reactive']/f'seed-{seed}'
        auto=labels['guided-k0']/folder.name
        if seed in (1242,871):
            ticket=fresh[seed]
            t=ticket['t'];d=ticket['decision']
            obs=auto/f'input-{t:04d}.npz' if seed!=871 else m/'fresh-48-871-141.npz'
            if seed==871 and not obs.exists():continue
            assert ticket['snapshot']['on_table']or seed==871
        else:
            row=next(r for r in map(json.loads,(folder/'reaction.jsonl').read_bytes().splitlines())
                     if r['outcome'] in ('regenerated','reobserved'))
            d=row['decision'];t=row['start']
            obs=folder/f'input-{t:04d}.npz'
            with np.load(folder/'executed142.npz')as a,np.load(auto/'executed142.npz')as b:
                assert np.array_equal(a['issued14'][:t],b['issued14'][:t])
        assert t==d['cut']
        yield seed,t,auto,obs,d
def main():
    root,cp,dst=map(Path,sys.argv[1:])
    here=dst.parent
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
    with torch.inference_mode():
        for seed,t,auto,path,d in cases(root,here):
            f=here/f'pred148-{seed}.npz'
            if f.is_file():continue
            text=json.loads((auto/'chunks.jsonl').read_bytes().splitlines()[0])['instruction']
            with np.load(path,allow_pickle=False)as z:
                a=lambda k:torch.from_numpy(z[k])[None]
                inputs=dict(main_images=a('model_head'),wrist_images=a('wrists'),states=a('state'),
                            task_descriptions=[text],extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
            images,masks,tokens,tm,state=net._preprocess_observation(obs,train=False)
            _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
            route=d['route']
            choices=[[],d['goals'],*reduced(route,d['goals'])]
            outputs=[]
            for goals in choices:
                req=dict(task='put_object_cabinet',gar=plan_of(route if goals else 'proposal',goals))
                raw,known,_=old.unpack([req])
                c=torch.as_tensor(norm({'actions':raw})['actions'],dtype=torch.float32)
                trials=[]
                for rng in (143,146,1207):
                    noise=torch.randn((1,50,32),dtype=torch.float32,generator=torch.Generator().manual_seed(rng))
                    result=render(net,state,pad,kv,noise,c,torch.as_tensor(known))
                    pred=net.output_transform({'actions':result,'state':obs.state})['actions'][0,:50,:14].cpu().numpy()
                    assert np.isfinite(pred).all() and pred.shape==(50,14)
                    trials.append(pred)
                outputs.append(trials)
            np.savez(f,actions=np.array(outputs),t=t,decision=json.dumps(d))
            print('PRED148',seed,t,route,len(choices),np.round(np.array(outputs)[:,:,11,6].mean(axis=1),4),flush=True)
if __name__=='__main__':main()
