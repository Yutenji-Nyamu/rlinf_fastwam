"""Fixed-width, single-call GAR inference for 142. No output constraints or controller takeover."""
import inspect
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/'native141'
sys.path.insert(0,str(NATIVE))


def once(net,obs,z,goals,bits):
    import torch
    from visible140 import render
    if z.shape[1:]!=(50,32) or z.dtype!=torch.float32:
        raise ValueError('Use FP32 noise with H50')
    images,masks,tokens,tm,state=net._preprocess_observation(obs,train=False)
    _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
    return render(net,state,pad,kv,z,goals,bits)


def run_fixed(service,rows,predict_group,normalizer):
    import numpy as np
    import torch
    from cabinet_policy73 import padded
    from gar_policy119 import unpack
    from size_policy_service import batched_pi05
    key=batched_pi05.REQUEST_KEY
    reqs=[row[key] for row in rows]
    raw,known,receipts=unpack(reqs)
    model=service.model
    device=model.action_in_proj.weight.device
    scaled=normalizer({'actions':raw})['actions']
    values,mask=padded({'goals':torch.as_tensor(scaled,dtype=torch.float32,device=device)},
                       torch.as_tensor(known,device=device))
    def sampler(observation,noise=None,mode='eval',compute_values=False,return_dvac_telemetry=False):
        if mode!='eval' or compute_values or return_dvac_telemetry or noise.shape!=(16,50,32):
            raise ValueError('GAR 142 only supports B16 H50 evaluation')
        x=once(model,observation,noise,values['goals'],mask)
        # The service returns only decoded controls; no RL chains are requested.
        return dict(actions=x,prev_logprobs=None,prev_values=None,chains=None,denoise_inds=None)
    predict=model.predict_action_batch
    def checked(*args,**kwargs):
        seen=[]
        with model.action_in_proj.register_forward_pre_hook(lambda _,x:seen.append(x[0].shape)), \
                patch.object(service,'original_sampler',sampler):
            actions,extra=predict(*args,**kwargs)
        if seen!=[(16,50,32)]:
            raise RuntimeError(f'Expected one call, got {seen}')
        errors=np.abs(actions.detach().float().cpu().numpy()-raw)
        for i,receipt in enumerate(receipts):
            peak=float(errors[i][known[i]].max(initial=0))
            if not np.isfinite(peak):raise ValueError('Non-finite model prediction')
            receipt.update(steps=1,known_max_abs=peak)
        return actions,extra
    items=[{**row,key:dict(req,gar_audit=a)} for row,req,a in zip(rows,reqs,receipts,strict=True)]
    with patch.object(model,'predict_action_batch',checked):
        replies=predict_group(items)
    for req,receipt,reply in zip(reqs,receipts,replies,strict=True):
        reply.update(request=req,gar_audit=receipt)
    return replies


def adapt(cache):
    """Keep exact-key reuse only. Nonzero guide error is a measurement in 142."""
    code=inspect.getsource(cache.infer)
    for old,new in [('not 0<=err<=1e-6','not (np.isfinite(err) and err>=0)'),
                    ('audit.update(steps=10,','audit.update(steps=1,')]:
        if code.count(old)!=1:raise ValueError(old)
        code=code.replace(old,new)
    # Route the two extra conditions separately. They still have a real cap of 4.
    for a,b in [("groups.setdefault(req['gar']['budget'],", "groups.setdefault(req['gar'].get('channel',req['gar']['budget']),"),
                ("k = requests[0]['gar']['budget']", "k = requests[0]['gar'].get('channel',requests[0]['gar']['budget'])"),
                ("os.environ['GAR_BUDGET'] = str(k)", "os.environ['GAR_BUDGET'] = str(requests[0]['gar']['budget'])")]:
        if code.count(a)!=1:raise ValueError(a)
        code=code.replace(a,b)
    exec(compile(code,'eval142-cache','exec'),vars(cache))


if __name__=='__main__':
    import resident141 as resident
    resident.HERE=Path(__file__).resolve()
    if sys.argv[1]=='runtime':
        resident.runtime(*sys.argv[2:])
    elif sys.argv[1]=='serve':
        ops,control=sys.argv[2:4]
        del sys.argv[1:4]
        if os.environ.get('GAR_BUDGET') in ('5','6'):
            os.environ['GAR_BUDGET']='4'
        sys.path.insert(0,ops)
        import gar_policy119 as policy
        sys.path.insert(0,str(policy.GAR))
        import bridge116,visible140
        adapt(resident)
        with patch.object(policy,'run_fixed',run_fixed),patch.object(bridge116,'install',visible140.install):
            resident.serve(Path(ops),Path(control))
    else:raise ValueError('Expected runtime or serve')
