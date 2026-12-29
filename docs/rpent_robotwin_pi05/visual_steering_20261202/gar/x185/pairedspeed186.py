"""Same states, original single-solve timing. Local patch only in this test process."""
from pathlib import Path
from unittest.mock import patch
import inspect, time, json, os, sys
import numpy as np
import eeprobe186 as ee


def compare(task, step, count, root, label):
    import torch
    from curobo.opt.particle.parallel_mppi import ParallelMPPI
    from curobo.wrap.reacher.trajopt import TrajOptSolver
    from curobo.opt.opt_base import Optimizer
    import gc
    orig=ParallelMPPI.reset_seed
    cache={}
    def reset(self):
        # Reuse just the fixed sample tensor computed by the original reset.
        key=(id(self),self.n_problems,self.action_horizon,self.d_action,self.n_iters,
             self.seed,self.sampled_particles_per_problem,self.sample_per_problem,
             self.sample_params.fixed_samples)
        if not self.sample_params.fixed_samples or key not in cache:
            orig(self)
            if self.sample_params.fixed_samples:
                cache[key]=self._sample_set.clone()
            return
        self._sample_set.copy_(cache[key])
        super(ParallelMPPI,self).reset_seed()
    sync=[x for x in gc.get_objects() if issubclass(type(x),(TrajOptSolver,Optimizer))
          and getattr(x,'sync_cuda_time',False)]
    rows=[]
    def wrap(fn,side):
        def paired(*args,**kwargs):
            def run(fast):
                for obj in sync:obj.sync_cuda_time=not fast
                torch.cuda.synchronize()
                at=time.perf_counter()
                try:
                    with patch.object(ParallelMPPI,'reset_seed',reset if fast else orig):
                        y=fn(*args,**kwargs)
                    torch.cuda.synchronize()
                    sec=time.perf_counter()-at
                    return {k:np.asarray(v).copy() for k,v in y.items()},sec
                finally:
                    for obj in sync:obj.sync_cuda_time=True
            def same(lhs,rhs):
                return lhs.keys()==rhs.keys() and all(np.array_equal(lhs[k],rhs[k]) for k in lhs)
            if len(rows)//2%2:
                b,tb=run(True)
                a,ta=run(False)
            else:
                a,ta=run(False)
                b,tb=run(True)
            row=dict(side=side,step=4+len(rows)//2,same=same(a,b),base=ta,fast=tb,
                     samples=len(cache),timers=len(sync))
            if not row['same']:
                c,_=run(False)
                row.update(repeat=same(a,c),candidate_repeat=same(b,c),
                           shapes=[list(v.shape) for v in (a.get('position',np.array([])),b.get('position',np.array([])))])
            rows.append(row)
            with (root/(label+'.jsonl')).open('a') as f:
                print(json.dumps(row),file=f)
            return {k:v.item() if v.ndim==0 else v for k,v in a.items()}
        return paired
    for side in ('left','right'):
        name=side+'_plan_path'
        setattr(task.robot,name,wrap(getattr(task.robot,name),side))
    for i in range(3,count+3):
        step(i)
        if task.eval_success:break
    ok=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    rec=dict(n=len(rows),matches=sum(r['same'] for r in rows),base=sum(r['base'] for r in rows),
             fast=sum(r['fast'] for r in rows),original_success=ok,
             original_settled=bool(task.check_success()),miss=[r for r in rows if not r['same']],
             samples=len(cache),timers=len(sync))
    (root/(label+'.json')).write_text(json.dumps(rec))
    print(rec,flush=True)


if __name__=='__main__':
    template=inspect.getsource(ee.run)
    scope=dict(vars(ee),compare=compare)
    exec(compile(template[:template.index('    cp=cProfile.Profile()')]+'    compare(task,step,n,root,label)\n','<speed>','exec'),scope)
    scope['run']()
    os._exit(0)
