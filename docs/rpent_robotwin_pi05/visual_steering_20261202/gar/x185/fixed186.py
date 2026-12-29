"""Keep cuRobo's solver and timestep. Reuse verified fixed MPPI tensors only.
Works in a private evaluation worker. No on-disk library edits.
"""
import os
from collections import Counter
stats=Counter()

def enable():
    from curobo.opt.particle.parallel_mppi import ParallelMPPI as P
    import torch
    prev=P.reset_seed
    if getattr(prev,'fixed186',False): return
    def reset(obj):
        stats['resets']+=1
        if not obj.sample_params.fixed_samples:
            stats['dynamic']+=1
            return prev(obj)
        key=(id(obj.sample_params),obj.random_mean,obj.n_problems,
             obj.action_horizon,obj.d_action,obj.n_iters,obj.seed,
             obj.sampled_particles_per_problem,obj.sample_per_problem)
        entry=getattr(obj,'_constant186',None)
        if entry is None or entry[0]!=key:
            prev(obj)
            obj._constant186=(key,obj._sample_set.clone(),0)
            return
        _,buf,verified=entry
        if verified<1:
            prev(obj)
            if verified==0:
                ok=torch.equal(buf,obj._sample_set)
                stats['checked' if ok else 'bypassed']+=1
                obj._constant186=(key,buf,1 if ok else -1)
            return
        if obj.random_mean:
            h=obj.mean_lib.halton_generator
            if h._sample_buffer is None or obj.mean_lib.fixed_samples:
                stats['no_buffer']+=1
                return prev(obj)
            # reset_seed reconstructs a scrambled=False Halton buffer, then
            # seeds its private draw-index generator. Rewind that same stream.
            h._int_gen.manual_seed(h._seed)
            h._index_buffer=None
        obj._sample_set.copy_(buf)
        obj._sample_iter[:]=0
        obj._sample_iter_n=0
        stats['hits']+=1
        return super(P,obj).reset_seed()
    reset.fixed186=True
    P.reset_seed=reset
