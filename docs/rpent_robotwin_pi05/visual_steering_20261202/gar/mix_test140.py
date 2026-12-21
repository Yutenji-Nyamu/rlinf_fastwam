"""Compare the mean of two complementary selectors with the paired baseline."""
from pilot140 import *
from bank140 import student_sft
from mix140 import terms,split

def check(g):
    torch.set_num_threads(2)
    torch.manual_seed(140)
    assert not torch.cuda.is_available()
    cfg=OmegaConf.load(B/'training/config/sidney_sft_base.yaml').actor.model
    cp=Path(read(g/'raw-selection/selected.json')['checkpoint'])
    assert cp.name=='global_step_50000'
    net=get_model(cfg)
    load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').requires_grad_(False).eval()
    obs,x=inputs(g,net,cfg,2,torch.device('cpu'))
    prep=net._preprocess_observation
    net._preprocess_observation=lambda obs,train:prep(obs,train=False)
    z=torch.randn_like(x)
    eps=torch.randn_like(x)
    t=torch.tensor([.32,.61])
    valid=torch.arange(50)[None,:]<torch.tensor([[50],[14]])
    with torch.no_grad():
        object.__setattr__(net.config,'num_steps',10)
        teacher=net.sample_actions(obs,noise=z.clone(),mode='eval',compute_values=False)['actions']
        teacher[:,:,14:]=0.
    w=net.action_out_proj.weight
    w.requires_grad_(True)
    common=(net,obs,x,valid,z,teacher,eps,t)
    d=split(2,1,500,140,'cpu')
    assert torch.equal(d,split(2,1,500,140,'cpu'))
    def f(fn):
        before=time.perf_counter()
        total,kd,fm=fn()
        grad,=torch.autograd.grad(total,w)
        return [float(total.detach()),float(kd),float(fm)],grad,time.perf_counter()-before
    ref,ga,ta=f(lambda:student_sft(*common))
    a,gb,tb=f(lambda:terms(*common,d))
    b,gc,tc=f(lambda:terms(*common,~d))
    measure=dict(reference=ref,first=a,second=b,paired_s=ta,mixed_s=[tb,tc],
       selector=d.tolist(),max_loss_error=float(np.max(abs(np.mean([a,b],axis=0)-ref))),
       max_gradient_error=float(((gb+gc)/2-ga).abs().max()),ref_peak=float(ga.abs().max()))
    print('MIX140',json.dumps(measure))
if __name__=='__main__':check(Path(sys.argv[1]))
