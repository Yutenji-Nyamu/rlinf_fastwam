"""At a fixed observation and noise, change timing separately from the wrist constraint."""
from raw137 import (Path, json, np, torch, OmegaConf, policy, gar, Observation, get_model,
                    load_policy_prompts, resolve_policy, sample, sys)


def run(net,normalizer,folder,seed):
    f=folder/f'seed-{seed}'
    r=json.loads((f/'chunks.jsonl').read_bytes().splitlines()[0])
    raw,mask,_=policy.unpack([dict(task='put_object_cabinet',gar=r['gar'])]*5)
    for goal in r['gar']['goals']:
        old=goal['slot']-1
        new={'approach':28,'pick':45,'close_start':48}[goal['role']]-1
        sl=slice(goal['offset'],goal['offset']+len(goal['values']))
        for j in (2,4):
            raw[j,new,sl]=raw[j,old,sl]
            mask[j,new,sl]=True
            mask[j,old,sl]=False
    mask[0]=False
    mask[3:,:,5]=False
    goals=torch.tensor(normalizer({'actions':raw})['actions'],dtype=torch.float32)
    with np.load(f/'input-0000.npz') as z:
        def repeat(k):
            return torch.tensor(z[k]).unsqueeze(0).repeat(5,*([1]*z[k].ndim))
        inp=dict(main_images=repeat('model_head'),wrist_images=repeat('wrists'),states=repeat('state'),
                 task_descriptions=[r['instruction']]*5,extra_view_images=None)
    obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inp),transpose=False)))
    noise=torch.randn((1,50,net.config.action_dim),generator=torch.Generator().manual_seed(r['noise_seed'])).repeat(5,1,1)
    _,a,_=sample(net,obs,noise,goals,torch.tensor(mask))
    assert np.max(abs(a[mask]-raw[mask]))<1e-5
    arm=np.degrees(a[:,:,:6])
    row={'seed':seed}
    for i,m in enumerate(['free','fixed','retimed','free_wrist','retimed_free_wrist']):
        t=44 if i in (2,4) else 48
        row[m]=dict(max_step_deg=round(float(abs(np.diff(arm[i],axis=0)).max()),3),
                    wrist=arm[i,t-1:t+2,5].round(2).tolist(),
                    jaw_at_pick=round(float(a[i,t,6]),3))
    return row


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
        for seed in (553,514,1519,889,859,679,1176,1008,281,1258):
            print('METRIC137 '+json.dumps(run(net,norm,s/'rollouts'/slot['label']/'formal/A',seed)),flush=True)


if __name__=='__main__':
    probe(Path(sys.argv[1]))
