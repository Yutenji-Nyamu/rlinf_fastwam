"""Optional extensions to the verified 2042-column double-slot recipe."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import lru_cache, partial
from unittest.mock import patch

import torch
from size_slot2_dual_output import _kernel, both
from size_slot2_ordered_softmax import grad_row, qualify
from size_slot2_hotspots import HITS, scale_backward

BASE = "fuse-score+cast+norm+ordered+fork+dual"
_kept_layer = ContextVar("drawer_kept_activation", default=False)


@contextmanager
def _retained():
    token = _kept_layer.set(True)
    try:
        yield
    finally:
        _kept_layer.reset(token)


SAVES = {"gpu6","gpu12","ram6","ram12"}


def validate(mode, options, extras):
    assert "+".join([mode,*options]) == BASE
    assert not extras - SAVES - {"fwd","bwd","recast"}
    assert len(extras & SAVES) <= 1


@lru_cache(None)
def host_buffers(count, device):
    from size_slot2_prefetch_trial import StagedOutputs
    return StagedOutputs(False, HITS, count=count, timed=False)


@contextmanager
def retain_outputs(extras):
    if not (extras & SAVES) and "recast" not in extras:
        yield
        return
    from size_slot2_memory_trial import WIDE, retain
    import size_host_activation as cpu
    name = next(iter(extras & SAVES), "")
    host = name.startswith("ram")
    chosen = WIDE if name.endswith("6") else tuple(i for i in range(18) if i%3 != 2)
    if not name:
        chosen=()
    with ExitStack() as stack:
        if host:
            pool = host_buffers(len(chosen), torch.cuda.current_device())
            assert not pool.stack
            stack.enter_context(patch.object(cpu, "contexts", pool.contexts))
        handler = partial(retain, host=host, chosen=chosen, hits=HITS, retained_scope=_retained)
        stack.enter_context(patch("size_worker.retain_joint_layers",handler))
        yield
        if host:
            assert not pool.stack and len(pool.pool) == len(chosen)
            HITS["pinned_bytes"] = sum(buf.nbytes for buf,_ in pool.pool)


class Weights(torch.autograd.Function):
    """Keep the same FP32 reduction, mask and explicit BF16 rounding points."""
    @staticmethod
    def forward(ctx, scores, mask, scale, merge_forward, merge_backward):
        b,h,n,m=scores.shape
        assert (h,n,m)==(8,2042,2042) and scale==0.0625
        assert scores.dtype==torch.bfloat16 and scores.is_contiguous()
        assert mask.shape==(b,1,n,n) and mask.dtype==torch.float32 and not mask.requires_grad
        if merge_forward:
            p=torch.empty_like(scores,dtype=torch.float32)
            y=torch.empty_like(scores)
            rows=b*h*n
            _kernel(n,True)(grid=((rows+3)//4,1,1),block=(128,1,1),
                            args=[scores,mask.contiguous(),p,y,rows])
            HITS["merged_forward"]+=1
        else:
            from size_slot2_attention_trial import ScaleMask
            p,y=both(ScaleMask.forward(ctx,scores,mask,scale))
        ctx.scale,ctx.merge_backward=scale,merge_backward
        ctx.mark_non_differentiable(p)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(p)
        return y,p

    @staticmethod
    def backward(ctx, grad, unused):
        p,=ctx.saved_tensors
        out=grad_row(grad,p,qualify(),ctx.merge_backward)
        if ctx.merge_backward:
            HITS["merged_backward"]+=1
        else:
            out=scale_backward(ctx,out)[0]
        return out,None,None,None,None


class Rebuild(torch.autograd.Function):
    """Save the same FP32 storage as Weights, then recast only for dV."""
    @staticmethod
    def forward(ctx, y, p, v):
        ctx.save_for_backward(p,v)
        return y @ v

    @staticmethod
    def backward(ctx, grad):
        p,v=ctx.saved_tensors
        HITS["rebuild"]+=1
        dy=grad @ v.transpose(-2,-1)
        dv=p.to(torch.bfloat16).transpose(-2,-1) @ grad
        return dy,None,dv


def run_scores(scores, mask, scale, v, extras):
    y,p=Weights.apply(scores,mask,scale,"fwd" in extras,"bwd" in extras)
    # Other layers already regenerate y while replaying their checkpoint.
    if "recast" in extras and _kept_layer.get():
        return Rebuild.apply(y,p,v)
    return y @ v
