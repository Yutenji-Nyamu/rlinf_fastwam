"""Opt-in exact-shape slot-2 candidates for the installed BF16 Gemma model."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import inspect
import textwrap
from unittest.mock import patch

import torch
import torch.utils.checkpoint as cp
import triton
import triton.language as tl

HITS = Counter()


@triton.jit
def _cast_scale(g, out, n, scale: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    grad = tl.load(g+i, i<n, 0).to(tl.bfloat16).to(tl.float32)
    tl.store(out+i, grad*scale, i<n)


def scale_backward(ctx, grad):
    if not grad.is_contiguous():
        return grad.to(torch.bfloat16)*ctx.scale, None, None
    HITS["scale_backward"] += 1
    out = torch.empty_like(grad, dtype=torch.bfloat16)
    _cast_scale[(triton.cdiv(grad.numel(), 1024),)](grad,out,grad.numel(),ctx.scale,1024)
    return out, None, None


@triton.jit
def _soft_backward(grad, prob, dest, width:tl.constexpr, block:tl.constexpr):
    i = tl.arange(0, block)
    off = tl.program_id(0)*width+i
    p = tl.load(prob+off, i<width, 0).to(tl.float32)
    g = tl.load(grad+off, i<width, 0).to(tl.float32)
    gp = g*p
    total = tl.sum(gp, axis=0)
    tl.store(dest+off, gp-p*total, i<width)


class Probability(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        p = torch.softmax(scores, dim=-1, dtype=torch.float32)
        ctx.save_for_backward(p)
        ctx.input_dtype = scores.dtype
        return p.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        p, = ctx.saved_tensors
        n = p.size(-1)
        out = torch.empty_like(p, dtype=ctx.input_dtype)
        HITS["soft_backward"] += 1
        _soft_backward[(p.numel()//n,)](grad.contiguous(),p,out,n,triton.next_power_of_2(n),
                                        enable_fp_fusion=False)
        return out


@triton.jit
def _norm_tail(x, r, w, dest, n, width:tl.constexpr, block:tl.constexpr):
    i = tl.program_id(0)*block+tl.arange(0,block)
    a = tl.load(x+i,i<n,0).to(tl.float32)
    inv = tl.load(r+i//width,i<n,0).to(tl.float32)
    weight = tl.load(w+i%width).to(tl.float32)
    tl.store(dest+i,(a*inv)*(1.+weight),i<n)


class NormTail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, inv, weight):
        ctx.save_for_backward(x, inv, weight)
        out = torch.empty_like(x)
        _norm_tail[(triton.cdiv(x.numel(),1024),)](x,inv,weight,out,x.numel(),x.size(-1),1024,
                                                enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, inv, weight = ctx.saved_tensors
        upstream = grad.float() * (1. + weight.float())
        return (upstream*inv).to(x.dtype), (upstream*x.float()).sum(-1,keepdim=True), None


@lru_cache(maxsize=4)
def gelu_values(device):
    bits=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16)
    return torch.nn.functional.gelu(bits.view(torch.bfloat16),approximate='tanh')


@triton.jit
def _gate_forward(x, u, lut, a, y, n, block:tl.constexpr):
    i=tl.program_id(0)*block+tl.arange(0,block)
    key=tl.load(x+i,i<n,0).to(tl.uint16,bitcast=True).to(tl.int32)
    act=tl.load(lut+key)
    up=tl.load(u+i,i<n,0)
    tl.store(a+i,act,i<n)
    tl.store(y+i,act.to(tl.float32)*up.to(tl.float32),i<n)


class ForwardGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u):
        a=torch.empty_like(x)
        y=torch.empty_like(x)
        _gate_forward[(triton.cdiv(x.numel(),1024),)](x,u,gelu_values(x.device),a,y,x.numel(),1024)
        ctx.save_for_backward(x,u,a)
        HITS['gate_forward']+=1
        return y

    @staticmethod
    def backward(ctx,grad):
        x,u,a=ctx.saved_tensors
        return torch.ops.aten.gelu_backward.default(grad*u,x,approximate='tanh'), grad*a


class JointProjection(torch.autograd.Function):
    """Project each tower directly into its sequence slice using strided batched GEMM."""
    @staticmethod
    def forward(ctx, left, right, wl, wr, bl, br, width):
        b, n, _ = left.shape
        total = n+right.size(1)
        if (wl.ndim!=2 or wr.ndim!=2 or wl.size(1)!=left.size(-1) or
                wr.size(1)!=right.size(-1) or wl.size(0)!=wr.size(0)):
            raise ValueError(f"Expected unsharded projection matrices, got {wl.shape}, {wr.shape}")
        out = left.new_empty(b,total,wl.size(0))
        for x, weight, bias, dest in ((left,wl,bl,out[:,:n]),(right,wr,br,out[:,n:])):
            transposed = weight.t().expand(b,-1,-1)
            if bias is None:
                torch.bmm(x,transposed,out=dest)
            else:
                torch.baddbmm(bias,x,transposed,out=dest)
        ctx.save_for_backward(wl,wr,left if ctx.needs_input_grad[2] else None,
                              right if ctx.needs_input_grad[3] else None)
        ctx.n = n
        return out.view(b,total,-1,width).transpose(1,2)

    @staticmethod
    def backward(ctx, grad):
        wl,wr,xl,xr = ctx.saved_tensors
        grad=grad.transpose(1,2).flatten(2)
        left,right=grad[:,:ctx.n],grad[:,ctx.n:]
        def dw(dy,x):
            return None if x is None else dy.flatten(0,1).T @ x.flatten(0,1)
        return (left @ wl, right @ wr, dw(left,xl), dw(right,xr),
                left.sum((0,1)) if ctx.needs_input_grad[4] else None,
                right.sum((0,1)) if ctx.needs_input_grad[5] else None, None)


def project_pair(xs, layers, name):
    projections=[getattr(layer.self_attn,name) for layer in layers]
    HITS["joint_projection"] += 1
    for i,m in enumerate(projections):
        HITS[f"{name}_tower{i}_bias{int(m.bias is not None)}_grad{int(m.weight.requires_grad)}"] += 1
    return JointProjection.apply(*xs,*(m.weight for m in projections),
                                 *(m.bias for m in projections),layers[0].self_attn.head_dim)


@lru_cache(maxsize=1)
def paired_forward(original):
    # Preserve the installed expert's surrounding normalization, RoPE, attention
    # and checkpoint boundaries, replacing only the two projections plus cat.
    src=textwrap.dedent(inspect.getsource(original))
    i=src.index("query_states = []", src.index("def compute_layer_complete"))
    j=src.index("value_states = torch.cat(value_states, dim=2)",i)+len("value_states = torch.cat(value_states, dim=2)")
    indent=" "*(i-src.rfind("\n",0,i)-1)
    old=src[i:j]
    assert all(old.count(name)==1 for name in ("q_proj(", "k_proj(", "v_proj(", "torch.cat(query_states", "gates.append(gate)"))
    replacement="""hidden = []
pair = []
gates = []
for i, value in enumerate(inputs_embeds):
    layer = models[i].layers[layer_idx]
    normed, gate = layer.input_layernorm(value, cond=adarms_cond[i])
    hidden.append(normed)
    pair.append(layer)
    gates.append(gate)
query_states = project_pair(hidden,pair,"q_proj")
key_states = project_pair(hidden,pair,"k_proj")
value_states = project_pair(hidden,pair,"v_proj")"""
    code=src[:i]+replacement.replace("\n","\n"+indent)+src[j:]
    scope=dict(original.__globals__,project_pair=project_pair)
    exec(compile(code,original.__code__.co_filename,"exec"),scope)
    return scope[original.__name__]


@contextmanager
def exchange_activation(layers, save_mlp_layers=()):
    from size_activation_policy import SIX_JOINT_LAYERS
    if list(layers)!=list(SIX_JOINT_LAYERS) or save_mlp_layers:
        raise ValueError("Layer exchange only measured for the six-layer baseline")
    orig=cp.checkpoint
    calls=Counter()
    def policy(ctx, op, *args, **kw):
        if op==torch.ops.aten.mm.default and tuple(args[1].shape)==(16384,2048):
            HITS['down_replayed' if ctx.is_recompute else 'down_saved'] += 1
            return cp.CheckpointPolicy.MUST_SAVE
        return cp.CheckpointPolicy.PREFER_RECOMPUTE
    def apply(fn,*args,**kwargs):
        if fn.__name__=="compute_layer_complete" and fn.__module__.endswith("gemma_pytorch"):
            i=args[0];calls[i]+=1
            if i in layers and i!=17:
                return fn(*args)
            if i in (0,3,6,9,12,15):
                kwargs["context_fn"]=lambda: cp.create_selective_checkpoint_contexts(policy)
        return orig(fn,*args,**kwargs)
    with patch.object(cp,'checkpoint',apply):
        yield calls


@contextmanager
def modules(options):
    from transformers.models.gemma import modeling_gemma as g
    from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
    from size_slot2_attention_trial import ScaleMask
    with ExitStack() as st:
        if 'cast' in options:
            st.enter_context(patch.object(ScaleMask,'backward',staticmethod(scale_backward)))
        if 'norm' in options:
            base=g.GemmaRMSNorm.forward
            def forward(self,x,cond=None):
                if self.dense is not None or self.dim!=2048 or x.dtype!=torch.bfloat16 or not x.is_contiguous() or self.weight.requires_grad:
                    return base(self,x,cond)
                HITS["vlm_rms"]+=1
                inv=torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)
                return NormTail.apply(x,inv,self.weight),None
            st.enter_context(patch.object(g.GemmaRMSNorm,'forward',forward))
        if 'pair' in options:
            st.enter_context(patch.object(PaliGemmaWithExpertModel,'forward',paired_forward(PaliGemmaWithExpertModel.forward)))
        if 'gatef' in options:
            base_mlp=g.GemmaMLP.forward
            def mlp(m,x):
                if m.gate_proj.out_features!=16384 or m.config.hidden_act!='gelu_pytorch_tanh':
                    return base_mlp(m,x)
                gate=m.gate_proj(x)
                up=m.up_proj(x)
                if gate.dtype!=torch.bfloat16 or not (gate.is_contiguous() and up.is_contiguous()):
                    return m.down_proj(m.act_fn(gate)*up)
                return m.down_proj(ForwardGate.apply(gate,up))
            st.enter_context(patch.object(g.GemmaMLP,'forward',mlp))
        if 'exchange' in options:
            st.enter_context(patch('size_worker.retain_joint_layers',exchange_activation))
        yield
