"""Use the CPU sampler from raw137, compute 2 conditional proposals under identical noise."""
from raw137 import (Path, json, np, torch, OmegaConf, policy, gar, Observation, get_model,
                    load_policy_prompts, resolve_policy, sample, sys)


def run(net,normalizer,folder,seed,delta):
    f=folder/f'seed-{seed}'
    r=json.loads((f/'chunks.jsonl').read_bytes().splitlines()[0])
    raw,mask,_=policy.unpack([dict(task='put_object_cabinet',gar=r['gar'])]*2)
    raw[1,[30,48],5]+=np.deg2rad(delta)
    goals=torch.tensor(normalizer({'actions':raw})['actions'],dtype=torch.float32)
    with np.load(f/'input-0000.npz') as z:
        def repeat(k):
            return torch.tensor(z[k]).unsqueeze(0).repeat(2,*([1]*z[k].ndim))
        inp=dict(main_images=repeat('model_head'),wrist_images=repeat('wrists'),states=repeat('state'),
                 task_descriptions=[r['instruction']]*2,extra_view_images=None)
    obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inp),transpose=False)))
    noise=torch.randn((1,50,net.config.action_dim),generator=torch.Generator().manual_seed(r['noise_seed'])).repeat(2,1,1)
    _,a,_=sample(net,obs,noise,goals,torch.tensor(mask))
    assert np.max(abs(a[mask]-raw[mask]))<1e-5
    return dict(seed=seed,delta=delta,cmd=a.tolist())

def probe(g):
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(137)
    s=g/'guided-selection'
    slot=next(z for z in json.loads((s/'candidates.json').read_bytes()) if (z['step'],z['budget'])==(44000,4))
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    ck=Path(slot['checkpoint'])
    norm=policy.configure(ck)
    net=get_model(cfg)
    gar.install(net)
    load_policy_prompts(net,resolve_policy(ck)[1])
    net.to("cpu").requires_grad_(False).eval()
    with torch.inference_mode():
        for row in json.loads(Path(sys.argv[2]).read_bytes())["rows"]:
            if row['seed'] not in (553,514,679,859,889,1519,281,1258):
                continue
            offset=round(row['wrist'][2]-row['wrist'][0])
            print('P140 '+json.dumps(run(net,norm,s/'rollouts'/slot['label']/'formal/A',row['seed'],offset)),flush=True)


if __name__=='__main__':
    probe(Path(sys.argv[1]))
