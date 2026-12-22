"""Real 48k CPU A/B through cached_forward: leave K/V real, substitute the unused visual carrier."""
from pathlib import Path
from unittest.mock import patch
from types import MethodType
import json,hashlib,sys
src=(Path(__file__).resolve().parent/'probe150.py').read_text()
setup=src.split('    todo=')[0]
frame=src[src.index('            folder=data'):src.index('            _,pad,kv=')]
def compare(net,obs,y,m,norm,images,masks,tokens,tm,state):
    from gar_cache124 import cached_forward
    import bridge116
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    tower=net.paligemma_with_expert
    with torch.no_grad():
        embeds,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
        print('cache',type(kv),len(kv),kv[0][0].shape,flush=True)
        bank=torch.stack([torch.stack((kv[i][0],kv[i][1]),1) for i in range(18)],1)
        true=[tower.embed_image(x).detach().clone() for x in images]
        print('features',bank.shape,bank.dtype,true[0].shape,true[0].dtype,flush=True)
    net.embed_suffix=MethodType(bridge116._embed_suffix,net)
    for name,p in net.named_parameters():
        p.requires_grad_(name.startswith(('paligemma_with_expert.gemma_expert.','action_in_proj.','action_out_proj.','time_mlp_in.','time_mlp_out.','gar_mask_proj.')))
    actions=np.load(here/'retimeinput151.npz')['0'][:50,:14]
    targets=torch.as_tensor(norm({'actions':actions[None].copy()})['actions'],dtype=torch.float32)
    if targets.shape[-1]==14:targets=torch.nn.functional.pad(targets,(0,18))
    assert targets.shape==(1,50,32)
    bits=torch.as_tensor(m)
    noise=torch.randn_like(targets)
    noise[...,:14]=torch.where(bits,targets[...,:14],noise[...,:14])
    def attempt(skip):
        torch.manual_seed(151)
        net.zero_grad(set_to_none=True)
        count=[];ncall=[]
        def embed(image):
            idx=len(count);count.append(idx)
            return true[idx].new_zeros(()).expand_as(true[idx])if skip else true[idx]
        def forward(*args,**kwargs):
            ncall.append(1)
            return cached_forward(tower,bank,range(12),True,*args,**kwargs)
        with patch.object(tower,'embed_image',embed),patch.object(tower,'forward',forward):
            errors=bridge116._call(net,targets,bits,PI0Pytorch.forward,obs,targets,
                        noise=noise,time=torch.ones(1))
            loss=errors[...,:14].mean()
            loss.backward()
        print(skip,count,ncall,loss.item(),flush=True)
        assert len(count)==3 and ncall and torch.isfinite(loss)
        grad={};num=0;absent={}
        for k,p in net.named_parameters():
            if p.requires_grad:
                if p.grad is None:
                    absent[k]=p.numel()
                    continue
                assert torch.isfinite(p.grad).all(),k
                grad[k]=hashlib.sha256(p.grad.contiguous().view(torch.uint8).numpy()).hexdigest()
                num+=p.numel()
        return errors.detach().clone(),grad,num,absent
    a,ga,c,xa=attempt(False);b,gb,d,xb=attempt(True)
    result=dict(sample=0,weight=48000,cpu=True,batch=1,frames=len(true),n_gradients=len(ga),numel=c,unused=xa,
                loss=float(a[...,:14].mean()),errors_equal=torch.equal(a,b),gradients_equal=ga==gb,
                gradient_summary=hashlib.sha256(json.dumps(ga,sort_keys=True).encode()).hexdigest())
    print(result,flush=True)
    assert ga==gb and torch.equal(a,b) and xa==xb and c==d and c+sum(xa.values())>=693436448
    (here/'cpu151.json').write_text(json.dumps(result,indent=1))
trial="""
    for mode,k,t in [('guided-k4',0,0)]:
        with torch.no_grad():
"""+frame+"""
        compare(net,obs,y,m,norm,images,masks,tokens,tm,state)
probe(False)
"""
exec(compile(setup+trial,'cpu-warm-cache','exec'))
