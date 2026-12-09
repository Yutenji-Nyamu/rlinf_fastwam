"""Compare native RoPE and attention on the actual first clean B32 observation."""
from contextlib import contextmanager
import json
from unittest.mock import patch

import torch


def delta(x,y):
    diff=(x.detach().float()-y.detach().float()).abs()
    reference = x.detach().float()
    return dict(exact=torch.equal(x,y), max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                relative_l2=float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(reference).clamp_min(1e-12)))


@contextmanager
def inspect_attention(worker, output, enabled):
    if not enabled or worker._rank != 0:
        yield
        return
    from openpi.models_pytorch.gemma_pytorch import modeling_gemma as gemma
    tower=worker.model.module.paligemma_with_expert
    module=tower.paligemma.language_model.layers[0].self_attn
    rotary=tower.paligemma.model.language_model.rotary_emb
    native=gemma.eager_attention_forward
    apply=gemma.apply_rotary_pos_emb
    cos0=sin0=None
    compares=[]
    sample={}
    def angles(m,args,res):
        nonlocal cos0,sin0
        cos,sin=res
        if cos0 is None:
            cos0,sin0=cos[:1].detach().clone(),sin[:1].detach().clone()
        compares.append(bool(torch.equal(cos0,cos[:1]) and torch.equal(sin0,sin[:1])))
        sample["last"]=(cos[:1].detach(),sin[:1].detach())
    def rotate(q,k,c,s,*args,**kwargs):
        if "pre" not in sample:
            sample["pre"]=(q[:1].detach().clone(),k[:1].detach().clone())
        return apply(q,k,c,s,*args,**kwargs)
    def attend(m,q,k,v,mask,scaling,*args,**kwargs):
        if m is module and "qkv" not in sample:
            sample["qkv"]=[x[:1].detach().clone() for x in (q,k,v)]
            sample["mask"]=mask[:1].detach().clone()
            sample["scale"]=scaling
        return native(m,q,k,v,mask,scaling,*args,**kwargs)
    hook=rotary.register_forward_hook(angles)
    try:
        with patch.object(gemma,"eager_attention_forward",attend), patch.object(gemma,"apply_rotary_pos_emb",rotate):
            yield
    finally:
        hook.remove()
    if not compares or "pre" not in sample or "qkv" not in sample:
        raise RuntimeError("Missing joint transformer inputs in the attention comparison")
    def evaluate(inputs,fn):
        with torch.enable_grad():
            xs=[x.detach().requires_grad_(True) for x in inputs]
            ys=fn(*xs)
            if isinstance(ys,torch.Tensor):
                ys=(ys,)
            cot=[torch.linspace(-1.,1.,z.shape[-1],device=z.device,dtype=z.dtype).expand_as(z) for z in ys]
            gs=torch.autograd.grad(ys,xs,cot)
        return [x.detach() for x in (*ys,*gs)]
    native_rot=evaluate(sample["pre"],lambda q,k:apply(q,k,*sample["last"],unsqueeze_dim=1))
    shared_rot=evaluate(sample["pre"],lambda q,k:apply(q,k,cos0,sin0,unsqueeze_dim=1))
    qkv=sample["qkv"]; mask=sample["mask"]; scale=sample["scale"]
    ref=evaluate(qkv,lambda q,k,v:native(module,q,k,v,mask,scale)[0])
    out=evaluate(qkv,lambda q,k,v:torch.nn.functional.scaled_dot_product_attention(
        q,k,v,attn_mask=mask,dropout_p=0.0,scale=scale,enable_gqa=q.shape[1]!=k.shape[1]).transpose(1,2).contiguous())
    valid=(mask[0,0]>=0).any(-1)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with torch.enable_grad():
        choice=torch.ops.aten._fused_sdp_choice.default(
            *(x.detach().requires_grad_(True) for x in qkv), mask, 0., False,
            scale=scale,enable_gqa=True)
    selected=next((name for name in ("MATH","FLASH_ATTENTION","EFFICIENT_ATTENTION","CUDNN_ATTENTION")
                   if getattr(SDPBackend,name,None)==choice or
                   (hasattr(SDPBackend,name) and int(getattr(SDPBackend,name))==choice)),str(choice))
    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
        q,k,v=qkv
        math_out=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                    dropout_p=0.0,scale=scale,enable_gqa=True).transpose(1,2)
        scores=torch.matmul(q.float(),gemma.repeat_kv(k,module.num_key_value_groups).float().transpose(-2,-1))*scale
        score_bf16=torch.matmul(q,gemma.repeat_kv(k,module.num_key_value_groups).transpose(-2,-1))*scale
        manual=(torch.softmax(scores+mask,dim=-1) @ gemma.repeat_kv(v,module.num_key_value_groups).float()).transpose(1,2)
    report=dict(positions_checked=len(compares),all_angles_identical=all(compares),
                q_shape=list(qkv[0].shape),k_shape=list(qkv[1].shape),dtype=str(qkv[0].dtype),
                mask_dtype=str(mask.dtype),mask_range=[float(mask.min()),float(mask.max())],scaling=float(scale),
                selected_sdpa_backend=selected,
                native_output_max=float(ref[0][:,valid].abs().max()),native_score_vs_fp32=delta(scores,score_bf16),
                math_vs_manual_fp32=delta(manual[:,valid],math_out[:,valid]),
                native_vs_sdpa_math=delta(ref[0][:,valid],math_out[:,valid]),
                default_vs_sdpa_math=delta(math_out[:,valid],out[0][:,valid]),
                valid_queries=int(valid.sum()),rotary={n:delta(a,b) for n,a,b in zip(("q","k","dq","dk"),native_rot,shared_rot)},
                attention={n:delta(a,b) for n,a,b in zip(("output","dq","dk","dv"),ref,out)},
                attention_valid_output=delta(ref[0][:,valid],out[0][:,valid]))
    output.write_text(json.dumps(report,indent=2))
