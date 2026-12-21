"""Check the training forward against the actual single-step renderer using a nonzero mask projection."""
from pathlib import Path
import json
from unittest.mock import patch
import torch
from torch.utils._pytree import tree_map
from train142 import prepare,HERE,READ
from train142_data import loader,metadata,RAW
from train142_worker import bridge116,forward,ckpt
from visible140 import render
from dist140 import masked
from rlinf.models.embodiment.openpi import get_model
from rlinf.utils.pytree import register_pytree_dataclasses


@torch.no_grad()
def verify():
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(142)
    _,cfg=prepare('check')
    cfg.data.num_workers=0
    obs,act,counts,keys=next(iter(loader(cfg,2,1)[0]))
    a=torch.as_tensor(act,dtype=torch.float32)
    gt,m,valid,hint=metadata(cfg).prepare(a,keys,0,1)
    index=torch.tensor([next(i for i,k in enumerate(keys)if int(k>=RAW)==r and m[i].any())for r in range(2)])
    register_pytree_dataclasses(obs)
    obs=tree_map(lambda x:torch.as_tensor(x)[index] if x is not None else None,obs)
    n=torch.as_tensor(counts)[index]
    a,gt,m,valid,hint=[t[index] for t in (a,gt,m,valid,hint)]
    assert torch.equal(gt[...,:14][m],hint[m])
    spec=next(p for p in READ(HERE.parent/'guided-selection/candidates.json') if p['step']==44000)
    model=get_model(cfg.actor.model)
    bridge116.install(model)
    model.load_state_dict(ckpt.load_weights(Path(spec['checkpoint'])/ckpt.WEIGHTS),strict=True)
    model.to('cpu').requires_grad_(False).eval()
    assert model.gar_mask_proj.weight.count_nonzero()
    z=torch.randn_like(a)
    y=torch.where(m,hint,z[...,:14])
    y=torch.cat([y,z[...,14:]],-1)
    embeddings=[]
    velocity=[]
    native=model.embed_suffix
    def spy(*args,**kwargs):
        out=native(*args,**kwargs)
        embeddings.append(out[0].detach().clone())
        return out
    def capture(module,args,out):
        velocity.append(out.detach().float().clone())
    with patch.object(model,'sample_noise',return_value=z),patch.object(model,'embed_suffix',spy),\
             model.action_out_proj.register_forward_hook(capture):
        loss=forward(model,(obs,a.view(torch.int32),n,m))
        images,masks,tokens,tm,state=model._preprocess_observation(obs,train=False)
        _,pad,kv=model._build_prefix_cache(images,masks,tokens,tm)
        pred=render(model,state,pad,kv,z,hint,m)
    assert len(embeddings)==len(velocity)==2
    v_train=velocity[0][:,-50:]
    v_eval=velocity[1][:,-50:]
    assert torch.equal(embeddings[0],embeddings[1])
    assert torch.equal(pred,y-v_eval)
    supervised=masked(y-v_train,gt,valid)
    assert torch.allclose(loss,supervised,atol=1e-7,rtol=1e-6)
    print('PARITY142',json.dumps(dict(source='historical guided 44k',normal_and_recovery=True,
          known=int(m.sum()),supervised=int(valid.sum())*14,embeddings_equal=True,
          native_velocity_loss=float(loss),full_output_loss=float(supervised),
          train_infer_max_abs=float((v_train-v_eval).abs().max()),
          train_infer_mean_abs=float((v_train-v_eval).abs().mean()))),flush=True)


if __name__=='__main__':
    verify()
