"""One real 50k expert, first demonstration, 45th left-arm target. No model export."""
from pilot140 import *
from visible140 import install,render,score

def run(g):
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    torch.manual_seed(140)
    dev=torch.device('cpu')
    cfg=OmegaConf.load(B/'training/config/sidney_sft_base.yaml').actor.model
    cp=Path(read(g/'raw-selection/selected.json')['checkpoint'])
    assert cp.name=='global_step_50000'
    model=get_model(cfg)
    load_policy_prompts(model,resolve_policy(cp)[1])
    model.to(dev).requires_grad_(False).eval()
    obs,x=inputs(g,model,cfg,1,dev)
    z=torch.randn_like(x)
    with torch.no_grad():
        images,masks,tok,tm,state=model._preprocess_observation(obs,train=False)
        _,pad,kv=model._build_prefix_cache(images,masks,tok,tm)
        base=predict_once(model,state,pad,kv,z)
    install(model)
    bits=torch.zeros_like(x[...,:14],dtype=torch.bool)
    clean=x[...,:14].clone()
    mask=model.gar_mask_proj.weight
    valid=torch.ones_like(z[...,0],dtype=torch.bool)
    def pred(noise): return render(model,state,pad,kv,noise,clean,bits)
    with torch.no_grad():
        assert torch.equal(pred(z),base)
    bits[0,44,:6]=True
    with torch.no_grad():
        ref=pred(z)
        zz=z.clone()
        zz[0,44,:6]+=3.
        assert torch.equal(pred(zz),ref)
        err=lambda y:float((y[0,44,:6]-clean[0,44,:6]).square().mean())
        before=err(ref)
        assert before>0
    opt=torch.optim.AdamW([mask],lr=1e-4,weight_decay=0)
    y=pred(z)
    selected=(y[0,44,:6]-clean[0,44,:6]).square().mean()
    grad=torch.autograd.grad(selected,mask)[0].float().norm()
    assert grad.isfinite() and grad>0
    full=score(model,state,pad,kv,z,clean,bits,x,valid)
    full.backward()
    assert mask.grad.isfinite().all()
    opt.step()
    with torch.no_grad():
        after=pred(z)
        delta_known=err(after)
        delta_full=float(masked(after,x,valid))
        bits.zero_()
        assert torch.equal(pred(z),base)
    print('VISIBLE140',json.dumps(dict(episode=0,step=45,mask_parameters=mask.numel(),valid=700,
          known=6,zero_unmodified=True,hidden_noise_invariant=True,target_only_grad=float(grad),
          known_before=before,known_after=delta_known,full_before=float(full.detach()),full_after=delta_full)))
if __name__=='__main__':run(Path(sys.argv[1]))
