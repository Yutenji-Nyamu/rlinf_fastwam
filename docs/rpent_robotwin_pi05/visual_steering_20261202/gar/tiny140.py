"""Isolated in-memory smoke for the 50k teacher. No saved model or optimizer."""
import tempfile,hashlib
from pilot140 import *
from bank140 import store_row,read_row,student_sft
from gar_ae124 import EXPERT

def smoke(g):
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(140)
    cfg=OmegaConf.load(B/'training/config/sidney_sft_base.yaml').actor.model
    cp=Path(read(g/'raw-selection/selected.json')['checkpoint'])
    assert cp.name=='global_step_50000' and not read(cp/'size_policy.json')['gar_guided']
    net=get_model(cfg)
    load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').eval().requires_grad_(False)
    obs,x=inputs(g,net,cfg,1,torch.device('cpu'))
    z=torch.randn_like(x)
    eps=torch.randn_like(x)
    t=torch.tensor([0.5])
    valid=torch.ones(1,50,dtype=torch.bool)
    prep=net._preprocess_observation
    net._preprocess_observation=lambda obs,train:prep(obs,train=False)
    w=resolve_policy(cp)[1]
    with w.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(4<<20),b''): h.update(buf)
        sha=h.hexdigest()
    with torch.no_grad():
        object.__setattr__(net.config,'num_steps',10)
        teacher=net.sample_actions(obs,noise=z.clone(),mode='eval',compute_values=False)['actions']
        object.__setattr__(net.config,'num_steps',1)
        def error():return float(masked(net.sample_actions(obs,noise=z.clone(),mode='eval',compute_values=False)['actions'],teacher,valid))
        base=error()
    key=('drawer50',0,0,140)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'target.pt'
        store_row(path,key,sha,z[0],teacher[0])
        zz,goal=read_row(path,key,sha)
        assert torch.equal(zz,z[0]) and torch.equal(goal[:,:14],teacher[0,:,:14].float())
    for name,p in net.named_parameters():p.requires_grad_(name.startswith(EXPERT))
    params=[p for p in net.parameters() if p.requires_grad]
    count=sum(p.numel() for p in params)
    assert count==693422112
    opt=torch.optim.AdamW(params,lr=1.e-6,weight_decay=0,foreach=False)
    measurements=[]
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        l,kd,fm=student_sft(net,obs,x,valid,zz[None],goal[None],eps,t)
        l.backward()
        inactive=[(k,p.numel()) for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
        print("INACTIVE140",inactive[:5],len(inactive),flush=True)
        assert all(name.endswith("lm_head.weight") or name.endswith('embed_tokens.weight') for name,_ in inactive)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():after=error()
        measurements.append(dict(kd=float(kd),fm=float(fm),norm=float(norm),endpoint_after=after))
        print('UPDATE140',i,measurements[-1],flush=True)
    print('RESULT140',json.dumps(dict(batch=1,cpu=True,episode=0,start=0,seed=140,
        teacher_sha256=sha,params=count,inactive=inactive,initial=base,lr=1.e-6,updates=measurements)),flush=True)

if __name__=='__main__':smoke(Path(sys.argv[1]))
