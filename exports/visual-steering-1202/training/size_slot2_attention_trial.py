"""Two opt-in joint-attention ablations for the 2,042-position sorting model."""
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _scale_mask(scores, mask, result, n_elements, seq: tl.constexpr,
                heads: tl.constexpr, scale: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n_elements
    x = tl.load(scores+i, valid, 0)
    row = i // (seq*seq*heads)
    pos = i % (seq*seq)
    add = tl.load(mask+row*seq*seq+pos, valid, 0)
    scaled = (x.to(tl.float32)*scale).to(tl.bfloat16)
    tl.store(result+i, scaled.to(tl.float32)+add, valid)


class ScaleMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask, scale):
        b, h, n, m = scores.shape
        assert n == m and scores.is_contiguous() and scores.dtype == torch.bfloat16
        assert mask.shape == (b, 1, n, m) and not mask.requires_grad
        dtype = torch.promote_types(scores.dtype, mask.dtype)
        result = torch.empty_like(scores, dtype=dtype)
        ctx.scale = scale
        _scale_mask[(triton.cdiv(scores.numel(), 1024),)](
            scores, mask.contiguous(), result, scores.numel(), n, h, scale, BLOCK=1024)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad.to(torch.bfloat16)*ctx.scale, None, None


class PrefixScores(torch.autograd.Function):
    """Skip an aligned masked rectangle in QK only, keeping native reduction shapes."""
    @staticmethod
    def forward(ctx, q, k_transposed):
        ctx.save_for_backward(q,k_transposed)
        split_q, split_k = 1408,1536
        out=q.new_empty((*q.shape[:-1],k_transposed.shape[-1]))
        torch.matmul(q[:,:,:split_q],k_transposed[:,:,:,:split_k],out=out[:,:,:split_q,:split_k])
        out[:,:,:split_q,split_k:].zero_()
        torch.matmul(q[:,:,split_q:],k_transposed,out=out[:,:,split_q:])
        return out

    @staticmethod
    def backward(ctx, grad):
        q,kt=ctx.saved_tensors
        return grad @ kt.transpose(-1,-2), q.transpose(-1,-2) @ grad


@contextmanager
def attention_mode(mode):
    from transformers.models.gemma import modeling_gemma as g
    mode, sep, extras = mode.partition("/")
    mode, *options = mode.split("+")
    extensions = set(extras.split(",")) if sep else set()
    if extensions:
        from cabinet_fastpath import validate, retain_outputs, run_scores
        validate(mode, options, extensions)
    triple = "slot3" in options
    if triple:
        options.remove("slot3")
    single = "slot1" in options
    if single:
        if triple or mode != "fuse-score":raise ValueError(mode)
        options.remove("slot1")
    width = 1530 if single else 2554 if triple else 2042
    if options:
        from size_slot2_hotspots import modules, Probability
        if mode != "fuse-score" or set(options) - {"cast","soft","exchange","norm","pair","gatef","ordered","fork","dual"}:
            raise ValueError(options)
        if ("fork" in options and "norm" not in options) or ("dual" in options and "ordered" not in options):
            raise ValueError("fork needs norm, dual needs ordered")
    ordered = nullcontext()
    if "ordered" in options:
        if triple:
            from size_slot3_kernels import backward_for, qualify
        else:
            from size_slot2_ordered_softmax import backward_for, qualify
        from size_slot2_hotspots import HITS
        options.remove("ordered")
        options.append("soft")
        ordered = patch.object(Probability, "backward", staticmethod(backward_for(qualify(width) if single else qualify(), HITS)))
    native = g.eager_attention_forward
    calls = []
    def run(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if (query.size(-2) != width or key.size(-2) != width or query.dtype != torch.bfloat16
                or dropout != 0 or attention_mask is None or attention_mask.requires_grad):
            return native(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        calls.append(1)
        if mode == "skip-block":
            # Valid prefix queries see prefix keys only. Fully padded queries get
            # uniform weights across all keys under OpenPI's finite additive mask.
            n = 1480
            left = native(module, query[:,:,:n], key[:,:,:n], value[:,:,:n],
                          attention_mask[:,:,:n,:n], scaling)[0]
            used = (attention_mask[:,:,:n,:n] == 0).any(-1).transpose(1, 2).unsqueeze(-1)
            v = g.repeat_kv(value, module.num_key_value_groups)
            uniform = torch.full((query.size(0),query.size(1),1,key.size(-2)),1/key.size(-2),
                                 device=query.device,dtype=query.dtype)
            left = torch.where(used,left,(uniform @ v).transpose(1,2))
            right = native(module, query[:,:,n:], key, value, attention_mask[:,:,n:], scaling)[0]
            return torch.cat((left,right),dim=1), None
        k = g.repeat_kv(key, module.num_key_value_groups)
        v = g.repeat_kv(value, module.num_key_value_groups)
        if extensions.intersection(("fwd", "bwd", "recast")):
            result = run_scores(query @ k.transpose(2,3), attention_mask, scaling, v, extensions)
            return result.transpose(1,2).contiguous(), None
        if mode=="skip-products":
            scores = PrefixScores.apply(query,k.transpose(2,3))*scaling + attention_mask
        else:
            assert mode=="fuse-score"
            scores = ScaleMask.apply(query @ k.transpose(2,3), attention_mask, scaling)
        if "soft" in options:
            probs = Probability.apply(scores)
        else:
            probs = torch.softmax(scores,dim=-1,dtype=torch.float32).to(query.dtype)
        return (probs @ v).transpose(1,2).contiguous(), None
    with ExitStack() as stack, ordered, (modules(options) if options else nullcontext()), patch.object(g, "eager_attention_forward", new=run):
        if extensions:
            stack.enter_context(retain_outputs(extensions))
        if "fork" in options or "dual" in options:
            from size_slot2_dual_output import norm_branch, probability, verify
            if triple:
                from size_slot3_kernels import probability, verify
            from size_slot2_hotspots import HITS, NormTail
            if "fork" in options:
                stack.enter_context(patch.object(NormTail, "backward", staticmethod(norm_branch(NormTail.backward, HITS))))
            if "dual" in options:
                # Cached once per worker. Check both precision paths before using the kernel.
                if (verify(width) if single else verify()) != (0, 0):
                    raise RuntimeError("Unexpected softmax reduction on this GPU")
                stack.enter_context(patch.object(Probability, "forward", staticmethod(probability(HITS))))
        yield calls


def instrument(worker,p,measure):
    """Measure per-step allocator counters for trial-only workers."""
    import json
    from pathlib import Path
    mode = worker.cfg.actor.get("size_slot2_trial")
    if mode == "drawer-speed":
        from cabinet_speed_trials import grid
        return grid(worker,p,measure)
    if mode in ("hotspot-suite","hotspot-qkv"):
        from size_slot2_hotspot_suite import compare_updates
        return compare_updates(worker, p, measure)
    if mode == "two-projections":
        from omegaconf import OmegaConf
        p = OmegaConf.create(OmegaConf.to_container(p, resolve=True))
        p.profile = True
    rows=[]
    original = worker.run_training
    def update():
        before = torch.cuda.memory_stats()
        result = original()
        now = torch.cuda.memory_stats()
        rows.append({k:now.get(k,0)-before.get(k,0) for k in
                     ("num_alloc_retries","num_sync_all_streams","num_device_alloc","num_device_free")})
        return result
    ctx = attention_mode(mode) if mode in ("skip-block","fuse-score") else nullcontext()
    with ctx as calls, patch.object(worker,"run_training",new=update):
        try:
            result = measure(worker,p)
            if calls is not None and not calls:
                raise RuntimeError("No joint-attention calls reached the ablation")
            if mode == "followup" or Path(p.output).name == "native-repeat":
                from size_slot2_host_trial import run_host_test
                run_host_test(worker, p, measure)
            return result
        finally:
            (Path(p.output)/f"allocator-{worker._rank}.json").write_text(json.dumps(rows))
            if calls is not None:
                (Path(p.output)/f"attention-calls-{worker._rank}.json").write_text(json.dumps(len(calls)))
